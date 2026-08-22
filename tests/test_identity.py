import base64
import datetime
import http.client
import importlib
import json
import os
import re
import sqlite3
import stat
import tempfile
import threading
import unittest
from unittest import mock
from pathlib import Path

from chengcheng.identity import (
    AlreadyInitializedError,
    AuthenticationError,
    AuthorizationError,
    IdentityStore,
    LockedError,
    MAX_AVATAR_IMAGE_BYTES,
    AGENT_MEMORY_BLOCK_LIMITS,
    SCHEMA_VERSION,
    SCRYPT_LEGACY_N,
    SCRYPT_MAXMEM_BYTES,
    ValidationError,
)


POST_V7_TABLES = (
    "child_usage_daily",
    "weekly_letters",
    "safety_access_audit",
    "safety_event_details",
    "safety_assessments",
    "safety_events",
    "safety_cases",
    "memory_jobs",
    "agent_memory_current",
    "agent_memory_block_revisions",
    "agent_memory_blocks",
    "agent_memory_items",
    "agent_memory_agents",
)


def drop_post_v7_tables(conn):
    for table in POST_V7_TABLES:
        conn.execute(f"DROP TABLE IF EXISTS {table}")
    child_columns = {
        row[1] for row in conn.execute("PRAGMA table_info(child_profiles)").fetchall()
    }
    if "age" in child_columns:
        conn.execute("ALTER TABLE child_profiles DROP COLUMN age")
    conn.execute(
        "DELETE FROM schema_migrations WHERE version IN (8, 9, 10, 11, 12, 13, 14)"
    )


MESSAGE_TIME_TAG_RE = re.compile(r"^\[\d{2}-\d{2} \d{2}:\d{2}\] ")


class SuccessfulFakeResponse:
    """Minimal successful response contract used by the retry-aware LLM client."""

    status_code = 200


def strip_message_time_tags(messages):
    normalized = []
    for message in messages:
        copy = dict(message)
        content = copy.get("content")
        if isinstance(content, str):
            copy["content"] = MESSAGE_TIME_TAG_RE.sub("", content, count=1)
        normalized.append(copy)
    return normalized


def assert_timestamped_messages(test_case, expected, actual):
    """Assert persisted user/assistant text carries a time tag, then compare payloads."""

    test_case.assertEqual(len(expected), len(actual))
    for expected_message, actual_message in zip(expected, actual):
        content = expected_message.get("content")
        if (
            expected_message.get("role") in ("user", "assistant")
            and isinstance(content, str)
            and content
        ):
            test_case.assertRegex(actual_message.get("content", ""), MESSAGE_TIME_TAG_RE)
    test_case.assertEqual(expected, strip_message_time_tags(actual))


class IdentityStoreTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tempdir.name) / "identity.db"
        self.store = IdentityStore(
            self.db_path,
            session_ttl_seconds=120,
            max_failed_attempts=2,
            lockout_seconds=60,
            scrypt_n=2**10,
        )

    def tearDown(self):
        self.tempdir.cleanup()

    def _parent(self):
        _, token = self.store.setup_household("parent-pass-123")
        return token, self.store.authenticate(token)

    def test_migration_is_idempotent_and_database_is_private(self):
        self.assertEqual(SCHEMA_VERSION, self.store.schema_version())
        second = IdentityStore(self.db_path, scrypt_n=2**10)
        self.assertEqual(SCHEMA_VERSION, second.schema_version())
        self.assertEqual(0o600, stat.S_IMODE(self.db_path.stat().st_mode))

        with self.store._connect() as conn:
            versions = [
                tuple(row)
                for row in conn.execute("SELECT version FROM schema_migrations").fetchall()
            ]
            sidecars = [Path(f"{self.db_path}{suffix}") for suffix in ("-wal", "-shm")]
            self.assertTrue(all(path.exists() for path in sidecars))
            self.assertTrue(
                all(stat.S_IMODE(path.stat().st_mode) == 0o600 for path in sidecars)
            )
        self.assertEqual([(version,) for version in range(1, SCHEMA_VERSION + 1)], versions)

    def test_parent_setup_is_single_use_and_secrets_are_not_stored_raw(self):
        token, parent = self._parent()
        with self.assertRaises(AlreadyInitializedError):
            self.store.setup_household("another-parent-pass")

        child = self.store.create_child(
            parent, display_name="小橙", access_code="012345", avatar="🍊"
        )
        child_token = self.store.login_child(child["child_id"], "012345")

        raw_database = self.db_path.read_bytes()
        self.assertNotIn(b"parent-pass-123", raw_database)
        self.assertNotIn(b"012345", raw_database)
        self.assertNotIn(token.encode(), raw_database)
        self.assertNotIn(child_token.encode(), raw_database)

    def test_default_scrypt_strength_has_an_explicit_openssl_memory_budget(self):
        default_db = Path(self.tempdir.name) / "default-scrypt.db"
        store = IdentityStore(default_db)
        self.assertEqual(2**17, store.scrypt_n)
        self.assertEqual(256 * 1024 * 1024, SCRYPT_MAXMEM_BYTES)

        _, parent_token = store.setup_household("default-scrypt-parent")
        parent = store.authenticate(parent_token)
        child = store.create_child(
            parent,
            display_name="默认强度",
            access_code="123456",
        )
        child_token = store.login_child(child["child_id"], "123456")
        self.assertEqual(child["child_id"], store.authenticate(child_token).child_id)

    def test_legacy_scrypt_credentials_upgrade_after_successful_login(self):
        legacy_db = Path(self.tempdir.name) / "legacy-scrypt.db"
        legacy = IdentityStore(legacy_db, scrypt_n=SCRYPT_LEGACY_N)
        _, parent_token = legacy.setup_household("legacy-parent-pass")
        parent = legacy.authenticate(parent_token)
        child = legacy.create_child(
            parent,
            display_name="旧密码档案",
            access_code="654321",
        )
        with legacy._connect() as conn:
            parent_before = conn.execute(
                "SELECT parent_password_hash, parent_password_salt FROM households"
            ).fetchone()
            child_before = conn.execute(
                "SELECT access_code_hash, access_code_salt FROM child_profiles WHERE id = ?",
                (child["child_id"],),
            ).fetchone()

        upgraded = IdentityStore(legacy_db)
        with self.assertRaises(AuthenticationError):
            upgraded.login_parent("wrong-legacy-pass")
        upgraded.login_parent("legacy-parent-pass")
        upgraded.login_child(child["child_id"], "654321")

        with upgraded._connect() as conn:
            parent_after = conn.execute(
                "SELECT parent_password_hash, parent_password_salt, failed_attempts FROM households"
            ).fetchone()
            child_after = conn.execute(
                "SELECT access_code_hash, access_code_salt, failed_attempts FROM child_profiles WHERE id = ?",
                (child["child_id"],),
            ).fetchone()
        self.assertNotEqual(bytes(parent_before[0]), bytes(parent_after[0]))
        self.assertNotEqual(bytes(parent_before[1]), bytes(parent_after[1]))
        self.assertEqual(0, parent_after[2])
        self.assertNotEqual(bytes(child_before[0]), bytes(child_after[0]))
        self.assertNotEqual(bytes(child_before[1]), bytes(child_after[1]))
        self.assertEqual(0, child_after[2])

        # Once upgraded, both accounts continue to authenticate at the current strength.
        upgraded.login_parent("legacy-parent-pass")
        upgraded.login_child(child["child_id"], "654321")

    def test_version_one_database_migrates_without_losing_identity_rows(self):
        _, parent = self._parent()
        child = self.store.create_child(
            parent, display_name="保留档案", access_code="123456"
        )
        with sqlite3.connect(self.db_path) as conn:
            drop_post_v7_tables(conn)
            conn.execute("DROP TABLE memory_embeddings")
            conn.execute("DROP INDEX idx_long_term_memory_child_status")
            conn.execute("DROP TABLE long_term_memories")
            conn.execute("DROP INDEX idx_hot_context_child_message")
            conn.execute("DROP TABLE hot_context_messages")
            conn.execute("DELETE FROM schema_migrations WHERE version IN (2, 3, 4, 5, 6, 7)")

        migrated = IdentityStore(self.db_path, scrypt_n=2**10)
        self.assertEqual(SCHEMA_VERSION, migrated.schema_version())
        self.assertEqual(
            child["child_id"], migrated.list_children(parent.household_id)[0]["child_id"]
        )
        self.assertEqual([], migrated.load_hot_context(child["child_id"]))

    def test_version_two_database_migrates_without_losing_hot_context(self):
        _, parent = self._parent()
        child = self.store.create_child(
            parent, display_name="保留热上下文", access_code="123456"
        )
        self.store.append_hot_context_turn(
            child["child_id"], "重启前问题", "重启前回答"
        )
        with sqlite3.connect(self.db_path) as conn:
            drop_post_v7_tables(conn)
            conn.execute("DROP TABLE memory_embeddings")
            conn.execute("DROP INDEX idx_long_term_memory_child_status")
            conn.execute("DROP TABLE long_term_memories")
            conn.execute("DELETE FROM schema_migrations WHERE version IN (3, 4, 5, 6, 7)")

        migrated = IdentityStore(self.db_path, scrypt_n=2**10)
        self.assertEqual(SCHEMA_VERSION, migrated.schema_version())
        assert_timestamped_messages(
            self,
            [
                {"role": "user", "content": "重启前问题"},
                {"role": "assistant", "content": "重启前回答"},
            ],
            migrated.load_hot_context(child["child_id"]),
        )
        self.assertEqual([], migrated.recall_memories(child["child_id"]))

    def test_version_six_database_migrates_hot_context_with_ids_and_turns(self):
        _, parent = self._parent()
        child = self.store.create_child(
            parent, display_name="迁移工具轨迹", access_code="123456"
        )
        self.store.append_hot_context_turn(
            child["child_id"], "旧问题", "旧回答"
        )
        with sqlite3.connect(self.db_path) as conn:
            drop_post_v7_tables(conn)
            expected_rows = conn.execute(
                """
                SELECT id, child_id, role, content, created_at
                FROM hot_context_messages
                ORDER BY id
                """
            ).fetchall()
            conn.execute("DROP INDEX idx_hot_context_child_turn")
            conn.execute("DROP INDEX idx_hot_context_child_message")
            conn.execute(
                "ALTER TABLE hot_context_messages RENAME TO hot_context_messages_v7"
            )
            conn.execute(
                """
                CREATE TABLE hot_context_messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    child_id TEXT NOT NULL REFERENCES child_profiles(id) ON DELETE CASCADE,
                    role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
                    content TEXT NOT NULL,
                    created_at INTEGER NOT NULL
                )
                """
            )
            conn.executemany(
                """
                INSERT INTO hot_context_messages(id, child_id, role, content, created_at)
                VALUES(?, ?, ?, ?, ?)
                """,
                expected_rows,
            )
            conn.execute("DROP TABLE hot_context_messages_v7")
            conn.execute(
                """
                CREATE INDEX idx_hot_context_child_message
                    ON hot_context_messages(child_id, id)
                """
            )
            conn.execute("DELETE FROM schema_migrations WHERE version = 7")

        migrated = IdentityStore(self.db_path, scrypt_n=2**10)
        self.assertEqual(SCHEMA_VERSION, migrated.schema_version())
        assert_timestamped_messages(
            self,
            [
                {"role": "user", "content": "旧问题"},
                {"role": "assistant", "content": "旧回答"},
            ],
            migrated.load_hot_context(child["child_id"]),
        )
        with migrated._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, role, message_json, turn_id
                FROM hot_context_messages
                ORDER BY id
                """
            ).fetchall()
        self.assertEqual([row[0] for row in expected_rows], [row["id"] for row in rows])
        self.assertEqual(1, len({row["turn_id"] for row in rows}))
        self.assertEqual(
            {"role": "user", "content": "旧问题"},
            json.loads(rows[0]["message_json"]),
        )

    def test_version_four_database_adds_avatar_columns_without_losing_profiles(self):
        _, parent = self._parent()
        child = self.store.create_child(
            parent, display_name="真实旧档案", access_code="654321", avatar="🍰"
        )
        with sqlite3.connect(self.db_path) as conn:
            drop_post_v7_tables(conn)
            conn.execute("DROP TABLE memory_embeddings")
            conn.execute("ALTER TABLE child_profiles DROP COLUMN avatar_image_mime")
            conn.execute("ALTER TABLE child_profiles DROP COLUMN avatar_image")
            conn.execute("DELETE FROM schema_migrations WHERE version IN (5, 6, 7)")

        migrated = IdentityStore(self.db_path, scrypt_n=2**10)
        self.assertEqual(SCHEMA_VERSION, migrated.schema_version())
        profiles = migrated.list_children(parent.household_id)
        self.assertEqual(child["child_id"], profiles[0]["child_id"])
        self.assertEqual("🍰", profiles[0]["avatar"])
        self.assertFalse(profiles[0]["has_avatar_image"])
        child_token = migrated.login_child(child["child_id"], "654321")
        self.assertEqual(child["child_id"], migrated.authenticate(child_token).child_id)

    def test_child_session_is_bound_to_one_server_side_profile(self):
        _, parent = self._parent()
        first = self.store.create_child(
            parent, display_name="姐姐", access_code="111111", avatar="🌻"
        )
        second = self.store.create_child(
            parent, display_name="弟弟", access_code="222222", avatar="🚀"
        )

        token = self.store.login_child(first["child_id"], "111111")
        identity = self.store.authenticate(token)
        self.assertEqual("child", identity.role)
        self.assertEqual(first["child_id"], identity.child_id)
        self.assertNotEqual(second["child_id"], identity.child_id)
        with self.assertRaises(AuthorizationError):
            self.store.create_child(
                identity, display_name="伪造档案", access_code="333333"
            )

    def test_child_age_drives_age_band_daily_limit_and_parent_protection(self):
        _, parent = self._parent()
        younger = self.store.create_child(
            parent,
            display_name="低龄孩子",
            access_code="111111",
            age=7,
        )
        older = self.store.create_child(
            parent,
            display_name="高龄孩子",
            access_code="222222",
            age=10,
        )
        self.assertEqual((7, "6-8"), (younger["age"], younger["age_band"]))
        self.assertEqual((10, "9-12"), (older["age"], older["age_band"]))
        self.assertEqual(30, self.store.usage_limit_for_child(younger["child_id"]))
        self.assertEqual(50, self.store.usage_limit_for_child(older["child_id"]))

        fixed_now = 1_786_550_400
        for _ in range(30):
            result = self.store.consume_child_chat_turn(
                younger["child_id"], limit=30, now=fixed_now
            )
            self.assertTrue(result["allowed"])
        blocked = self.store.consume_child_chat_turn(
            younger["child_id"], limit=30, now=fixed_now
        )
        self.assertFalse(blocked["allowed"])
        self.assertEqual(30, blocked["chat_turns"])
        self.assertEqual(1, blocked["blocked_turns"])

        protection = self.store.get_child_protection_for_parent(
            parent, younger["child_id"]
        )
        self.assertTrue(protection["minor_mode"])
        self.assertEqual(30, protection["daily_chat_limit"])
        with self.assertRaises(AuthorizationError):
            self.store.get_child_protection_for_parent(
                self.store.authenticate(
                    self.store.login_child(younger["child_id"], "111111")
                ),
                younger["child_id"],
            )

        updated = self.store.update_child(
            parent,
            younger["child_id"],
            display_name="低龄孩子",
            avatar="🙂",
            age=9,
        )
        self.assertEqual("9-12", updated["age_band"])
        children_by_id = {
            child["child_id"]: child
            for child in self.store.list_children(parent.household_id)
        }
        self.assertEqual(9, children_by_id[younger["child_id"]]["age"])
        for invalid_age in (5, 13, "七岁"):
            with self.assertRaises(ValidationError):
                self.store.create_child(
                    parent,
                    display_name="年龄无效",
                    access_code="333333",
                    age=invalid_age,
                )

    def test_parent_can_reset_child_access_code_and_revoke_child_sessions(self):
        _, parent = self._parent()
        child = self.store.create_child(
            parent,
            display_name="需要改密码",
            access_code="123456",
            avatar="🔑",
            age=9,
        )
        child_token = self.store.login_child(child["child_id"], "123456")
        with self.store._connect() as conn:
            before = conn.execute(
                """
                SELECT access_code_hash, access_code_salt
                FROM child_profiles WHERE id = ?
                """,
                (child["child_id"],),
            ).fetchone()

        self.store.update_child(
            parent,
            child["child_id"],
            display_name="需要改密码",
            avatar="🔑",
            age=9,
        )
        self.assertIsNotNone(self.store.authenticate(child_token))

        self.store.update_child(
            parent,
            child["child_id"],
            display_name="需要改密码",
            avatar="🔑",
            age=9,
            access_code="654321",
        )
        self.assertIsNone(self.store.authenticate(child_token))
        with self.store._connect() as conn:
            after = conn.execute(
                """
                SELECT access_code_hash, access_code_salt,
                       failed_attempts, locked_until
                FROM child_profiles WHERE id = ?
                """,
                (child["child_id"],),
            ).fetchone()
        self.assertNotEqual(bytes(before["access_code_hash"]), bytes(after["access_code_hash"]))
        self.assertNotEqual(bytes(before["access_code_salt"]), bytes(after["access_code_salt"]))
        self.assertNotEqual(b"654321", bytes(after["access_code_hash"]))
        self.assertEqual(0, after["failed_attempts"])
        self.assertIsNone(after["locked_until"])

        with self.assertRaises(AuthenticationError):
            self.store.login_child(child["child_id"], "123456")
        new_token = self.store.login_child(child["child_id"], "654321")
        self.assertEqual(
            child["child_id"], self.store.authenticate(new_token).child_id
        )

        for invalid_code in ("", "123", "1234567890123", "abcd"):
            with self.assertRaises(ValidationError):
                self.store.update_child(
                    parent,
                    child["child_id"],
                    display_name="需要改密码",
                    avatar="🔑",
                    age=9,
                    access_code=invalid_code,
                )
        self.assertIsNotNone(
            self.store.authenticate(
                self.store.login_child(child["child_id"], "654321")
            )
        )

    def test_version_thirteen_database_adds_minor_protection_schema(self):
        _, parent = self._parent()
        child = self.store.create_child(
            parent, display_name="迁移年龄", access_code="123456", age=8
        )
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("DROP TABLE child_usage_daily")
            conn.execute("ALTER TABLE child_profiles DROP COLUMN age")
            conn.execute("DELETE FROM schema_migrations WHERE version = 14")

        migrated = IdentityStore(self.db_path, scrypt_n=2**10)
        self.assertEqual(SCHEMA_VERSION, migrated.schema_version())
        profile = migrated.list_children(parent.household_id)[0]
        self.assertEqual(child["child_id"], profile["child_id"])
        self.assertIsNone(profile["age"])
        self.assertEqual("6-12", profile["age_band"])
        self.assertEqual(0, migrated.get_child_usage(child["child_id"])["chat_turns"])

    def test_child_onboarding_acknowledgement_is_profile_scoped_and_persistent(self):
        _, parent = self._parent()
        child = self.store.create_child(
            parent, display_name="小橙", access_code="123456", avatar="🍊"
        )
        token = self.store.login_child(child["child_id"], "123456")
        identity = self.store.authenticate(token)
        self.assertFalse(identity.onboarding_acknowledged)

        acknowledged = self.store.acknowledge_child_onboarding(identity)
        self.assertTrue(acknowledged.onboarding_acknowledged)
        self.assertTrue(self.store.authenticate(token).onboarding_acknowledged)
        reopened = IdentityStore(self.db_path, scrypt_n=2**10)
        self.assertTrue(reopened.authenticate(token).onboarding_acknowledged)
        with self.assertRaises(AuthorizationError):
            self.store.acknowledge_child_onboarding(parent)

    def test_avatar_images_validate_size_type_and_follow_profile_updates(self):
        _, parent = self._parent()
        images = {
            "image/jpeg": b"\xff\xd8\xff" + b"j" * 20,
            "image/png": b"\x89PNG\r\n\x1a\n" + b"p" * 20,
            "image/webp": b"RIFF" + b"\x14\x00\x00\x00" + b"WEBP" + b"w" * 20,
            "image/gif": b"GIF89a" + b"g" * 20,
        }
        created = []
        for index, (mime, image) in enumerate(images.items()):
            child = self.store.create_child(
                parent,
                display_name=f"头像{index}",
                access_code=f"12345{index}",
                avatar="🙂",
                avatar_image=image,
                avatar_image_mime=mime,
            )
            self.assertTrue(child["has_avatar_image"])
            self.assertEqual((image, mime), self.store.get_public_avatar_image(child["child_id"]))
            created.append(child)

        exact_limit = b"\xff\xd8\xff" + b"x" * (MAX_AVATAR_IMAGE_BYTES - 3)
        exact = self.store.create_child(
            parent,
            display_name="刚好五百K",
            access_code="999999",
            avatar_image=exact_limit,
            avatar_image_mime="image/jpeg",
        )
        self.assertEqual(MAX_AVATAR_IMAGE_BYTES, len(self.store.get_public_avatar_image(exact["child_id"])[0]))
        with self.assertRaisesRegex(ValidationError, "500K"):
            self.store.create_child(
                parent,
                display_name="超过限制",
                access_code="888888",
                avatar_image=exact_limit + b"x",
                avatar_image_mime="image/jpeg",
            )
        with self.assertRaisesRegex(ValidationError, "does not match"):
            self.store.create_child(
                parent,
                display_name="伪造格式",
                access_code="777777",
                avatar_image=images["image/gif"],
                avatar_image_mime="image/png",
            )

        first = created[0]
        preserved = self.store.update_child(
            parent,
            first["child_id"],
            display_name="改过名字",
            avatar="🌻",
        )
        self.assertTrue(preserved["has_avatar_image"])
        replaced = self.store.update_child(
            parent,
            first["child_id"],
            display_name="改过名字",
            avatar="🌻",
            change_avatar_image=True,
            avatar_image=images["image/png"],
            avatar_image_mime="image/png",
        )
        self.assertTrue(replaced["has_avatar_image"])
        removed = self.store.update_child(
            parent,
            first["child_id"],
            display_name="改过名字",
            avatar="🌻",
            change_avatar_image=True,
        )
        self.assertFalse(removed["has_avatar_image"])
        self.assertIsNone(self.store.get_public_avatar_image(first["child_id"]))

    def test_failed_child_logins_trigger_lockout(self):
        _, parent = self._parent()
        child = self.store.create_child(
            parent, display_name="小雨", access_code="123456"
        )
        with self.assertRaises(AuthenticationError):
            self.store.login_child(child["child_id"], "000000")
        with self.assertRaises(AuthenticationError):
            self.store.login_child(child["child_id"], "000000")
        with self.assertRaises(LockedError):
            self.store.login_child(child["child_id"], "123456")

    def test_logout_revokes_only_that_session(self):
        parent_token, parent = self._parent()
        second_parent_token = self.store.login_parent("parent-pass-123")
        self.store.logout(parent_token)
        self.assertIsNone(self.store.authenticate(parent_token))
        self.assertEqual("parent", self.store.authenticate(second_parent_token).role)
        self.assertIsNotNone(parent)

    def test_hot_context_is_child_scoped_rolling_and_restart_safe(self):
        _, parent = self._parent()
        first = self.store.create_child(
            parent, display_name="姐姐", access_code="111111"
        )
        second = self.store.create_child(
            parent, display_name="弟弟", access_code="222222"
        )

        for turn in range(12):
            self.store.append_hot_context_turn(
                first["child_id"], f"user-{turn}", f"assistant-{turn}", limit=20
            )
        self.store.append_hot_context_turn(
            second["child_id"], "second-user", "second-assistant", limit=20
        )

        first_history = self.store.load_hot_context(first["child_id"], limit=20)
        self.assertEqual(20, len(first_history))
        self.assertRegex(first_history[0]["content"], MESSAGE_TIME_TAG_RE)
        self.assertRegex(first_history[-1]["content"], MESSAGE_TIME_TAG_RE)
        self.assertEqual("user-2", MESSAGE_TIME_TAG_RE.sub("", first_history[0]["content"]))
        self.assertEqual(
            "assistant-11",
            MESSAGE_TIME_TAG_RE.sub("", first_history[-1]["content"]),
        )
        assert_timestamped_messages(
            self,
            [
                {"role": "user", "content": "second-user"},
                {"role": "assistant", "content": "second-assistant"},
            ],
            self.store.load_hot_context(second["child_id"], limit=20),
        )

        reopened = IdentityStore(self.db_path, scrypt_n=2**10)
        self.assertEqual(first_history, reopened.load_hot_context(first["child_id"]))

    def test_hot_context_round_trips_complete_tool_trace_after_restart(self):
        _, parent = self._parent()
        child = self.store.create_child(
            parent, display_name="工具轨迹", access_code="333333"
        )
        trace = [
            {"role": "user", "content": "帮我画一只老虎"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{
                    "id": "call-image-1",
                    "type": "function",
                    "function": {
                        "name": "generate_image",
                        "arguments": json.dumps({
                            "prompt": "森林里微笑的大老虎",
                            "aspect_ratio": "1:1",
                        }, ensure_ascii=False),
                    },
                }],
            },
            {
                "role": "tool",
                "tool_call_id": "call-image-1",
                "name": "generate_image",
                "content": json.dumps({
                    "job": {"job_id": "image-job-1", "status": "queued"}
                }, ensure_ascii=False),
            },
            {"role": "assistant", "content": "好呀，我正在画！"},
        ]
        self.assertEqual(
            [],
            self.store.append_hot_context_messages(
                child["child_id"], trace, limit=20, turn_id="turn-image-1"
            ),
        )
        assert_timestamped_messages(
            self, trace, self.store.load_hot_context(child["child_id"])
        )

        reopened = IdentityStore(self.db_path, scrypt_n=2**10)
        assert_timestamped_messages(
            self, trace, reopened.load_hot_context(child["child_id"])
        )
        with reopened._connect() as conn:
            rows = conn.execute(
                """
                SELECT role, message_json, turn_id
                FROM hot_context_messages
                WHERE child_id = ?
                ORDER BY id
                """,
                (child["child_id"],),
            ).fetchall()
        self.assertEqual(["user", "assistant", "tool", "assistant"], [r["role"] for r in rows])
        self.assertEqual({"turn-image-1"}, {r["turn_id"] for r in rows})
        self.assertEqual(trace, [json.loads(r["message_json"]) for r in rows])

    def test_hot_context_pruning_never_splits_a_tool_turn(self):
        _, parent = self._parent()
        child = self.store.create_child(
            parent, display_name="完整裁剪", access_code="444444"
        )
        for turn in range(3):
            self.store.append_hot_context_turn(
                child["child_id"], f"user-{turn}", f"assistant-{turn}", limit=20
            )
        trace = [
            {"role": "user", "content": "搜索今天的新闻"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{
                    "id": "call-search-1",
                    "type": "function",
                    "function": {
                        "name": "web_search",
                        "arguments": json.dumps({"query": "今天的新闻"}, ensure_ascii=False),
                    },
                }],
            },
            {
                "role": "tool",
                "tool_call_id": "call-search-1",
                "name": "web_search",
                "content": json.dumps({"results": []}, ensure_ascii=False),
            },
            {"role": "assistant", "content": "我查完啦。"},
        ]
        pruned = self.store.append_hot_context_messages(
            child["child_id"], trace, limit=5, turn_id="turn-search-1"
        )
        self.assertEqual(6, len(pruned))
        assert_timestamped_messages(
            self, trace, self.store.load_hot_context(child["child_id"], limit=5)
        )

        self.store.append_hot_context_turn(
            child["child_id"], "下一问", "下一答", limit=5
        )
        assert_timestamped_messages(
            self,
            [
                {"role": "user", "content": "下一问"},
                {"role": "assistant", "content": "下一答"},
            ],
            self.store.load_hot_context(child["child_id"], limit=5),
        )

    def test_long_term_memories_are_scoped_structured_and_parent_visible(self):
        _, parent = self._parent()
        first = self.store.create_child(
            parent, display_name="姐姐", access_code="111111"
        )
        second = self.store.create_child(
            parent, display_name="弟弟", access_code="222222"
        )
        normal = self.store.remember_important(
            first["child_id"], category="preference", summary="家里的猫叫咪咪"
        )
        repeated = self.store.remember_important(
            first["child_id"], category="preference", summary="家里的猫叫咪咪"
        )
        safety = self.store.remember_safety_support(
            first["child_id"],
            risk_category="bullying",
            support_strategy="empathize_and_encourage_trusted_adult",
        )

        self.assertEqual(normal["memory_id"], repeated["memory_id"])
        self.assertNotIn("summary", safety)
        self.assertNotIn("content", safety)
        self.assertEqual([], self.store.recall_memories(second["child_id"]))
        self.assertEqual(
            normal["memory_id"],
            self.store.recall_memories(first["child_id"], query="猫叫什么")[0]["memory_id"],
        )
        self.assertEqual(
            safety["memory_id"],
            self.store.recall_memories(first["child_id"], query="被欺负")[0]["memory_id"],
        )
        with self.assertRaises(AuthorizationError):
            self.store.archive_memory(first["child_id"], safety["memory_id"])

        visible = self.store.list_memories_for_parent(parent, first["child_id"])
        self.assertEqual({normal["memory_id"], safety["memory_id"]}, {
            memory["memory_id"] for memory in visible
        })
        archived = self.store.archive_memory(first["child_id"], normal["memory_id"])
        self.assertEqual("archived", archived["status"])
        self.assertEqual([], self.store.recall_memories(first["child_id"], query="猫"))
        self.assertEqual(2, len(self.store.list_memories_for_parent(parent, first["child_id"])))

    def test_important_memory_update_replaces_old_fact_without_creating_conflicts(self):
        _, parent = self._parent()
        child = self.store.create_child(
            parent, display_name="小朋友", access_code="111111"
        )
        other = self.store.create_child(
            parent, display_name="另一个孩子", access_code="222222"
        )
        original = self.store.remember_important(
            child["child_id"], category="relationship", summary="同桌叫小明"
        )

        updated = self.store.update_important_memory(
            child["child_id"],
            original["memory_id"],
            category="relationship",
            summary="同桌叫小林",
        )

        self.assertEqual(original["memory_id"], updated["memory_id"])
        self.assertEqual(original["created_at"], updated["created_at"])
        self.assertEqual("同桌叫小林", updated["summary"])
        self.assertEqual([], self.store.recall_memories(child["child_id"], query="小明"))
        self.assertEqual(
            [updated], self.store.recall_memories(child["child_id"], query="小林")
        )
        self.assertEqual(1, len(self.store.recall_memories(child["child_id"])))

        with self.assertRaises(AuthorizationError):
            self.store.update_important_memory(
                other["child_id"],
                original["memory_id"],
                category="relationship",
                summary="不应允许跨孩子修改",
            )

        safety = self.store.remember_safety_support(
            child["child_id"],
            risk_category="bullying",
            support_strategy="empathize_and_encourage_trusted_adult",
        )
        with self.assertRaises(AuthorizationError):
            self.store.update_important_memory(
                child["child_id"],
                safety["memory_id"],
                category="important_event",
                summary="不应允许把安全记忆改成普通记忆",
            )

        duplicate = self.store.remember_important(
            child["child_id"], category="preference", summary="喜欢画画"
        )
        with self.assertRaises(ValidationError):
            self.store.update_important_memory(
                child["child_id"],
                original["memory_id"],
                category="preference",
                summary="喜欢画画",
            )
        self.assertEqual(
            duplicate["memory_id"],
            self.store.recall_memories(child["child_id"], query="画画")[0]["memory_id"],
        )

    def test_agent_memory_blocks_are_persistent_scoped_and_editable(self):
        _, parent = self._parent()
        first = self.store.create_child(
            parent, display_name="姐姐", access_code="111111"
        )
        second = self.store.create_child(
            parent, display_name="弟弟", access_code="222222"
        )

        person = self.store.insert_agent_memory(
            first["child_id"],
            block_key="person",
            content="我正在陪伴姐姐：TA 喜欢猫，被催促时需要多一点时间。",
            salience=4,
        )
        shared = self.store.insert_agent_memory(
            first["child_id"],
            block_key="shared_story",
            content="我们一起给流浪猫设计了领养海报。",
            experience_mode="created",
            salience=5,
        )
        echo = self.store.insert_agent_memory(
            first["child_id"],
            block_key="inner_echo",
            content="当 TA 认真纠正我时，我会感到被信任，应该先承认错误再一起修正。",
            experience_mode="self_pattern",
            salience=4,
        )

        rendered = self.store.render_agent_memory_blocks(first["child_id"])
        self.assertIn("<memory_blocks>", rendered)
        self.assertIn("我正在陪伴姐姐", rendered)
        self.assertIn("领养海报", rendered)
        self.assertIn("感到被信任", rendered)
        self.assertEqual(
            [], self.store.recall_agent_memory_items(second["child_id"], query="猫")
        )

        reopened = IdentityStore(self.db_path, scrypt_n=2**10)
        reopened_blocks = {
            block["block_key"]: block
            for block in reopened.get_agent_memory_blocks(first["child_id"])
        }
        self.assertIn("领养海报", reopened_blocks["shared_story"]["value"])
        self.assertLessEqual(
            reopened_blocks["person"]["chars_current"],
            AGENT_MEMORY_BLOCK_LIMITS["person"],
        )

        updated = reopened.replace_agent_memory(
            first["child_id"],
            person["memory_id"],
            content="我正在陪伴姐姐：TA 喜欢猫，被催促时我先等一等再邀请 TA 继续。",
        )
        self.assertEqual(person["memory_id"], updated["memory_id"])
        self.assertIn(
            "等一等",
            reopened.render_agent_memory_blocks(first["child_id"]),
        )
        archived = reopened.archive_agent_memory(
            first["child_id"], shared["memory_id"]
        )
        self.assertEqual("archived", archived["status"])
        self.assertNotIn(
            "领养海报",
            reopened.render_agent_memory_blocks(first["child_id"]),
        )
        self.assertEqual(
            echo["memory_id"],
            reopened.recall_agent_memory_items(
                first["child_id"], query="被信任", block_key="inner_echo"
            )[0]["memory_id"],
        )

    def test_agent_memory_block_overflow_enqueues_durable_compression_job(self):
        _, parent = self._parent()
        child = self.store.create_child(
            parent, display_name="小朋友", access_code="111111"
        )
        for index in range(60):
            self.store.insert_agent_memory(
                child["child_id"],
                block_key="person",
                content=f"我正在陪伴这个孩子：TA 的第 {index} 个稳定特点是喜欢观察身边的小事。",
                salience=1,
            )

        block = next(
            block
            for block in self.store.get_agent_memory_blocks(child["child_id"])
            if block["block_key"] == "person"
        )
        self.assertLessEqual(block["chars_current"], block["chars_limit"])
        jobs = self.store.list_pending_memory_jobs()
        self.assertTrue(
            any(
                job["job_type"] == "block_compress"
                and job["payload"]["block_key"] == "person"
                for job in jobs
            )
        )

        reopened = IdentityStore(self.db_path, scrypt_n=2**10)
        self.assertEqual(jobs, reopened.list_pending_memory_jobs())

    def test_agent_identity_can_be_continued_restarted_and_reclaimed(self):
        _, parent = self._parent()
        child = self.store.create_child(
            parent, display_name="连续孩子", access_code="111111"
        )
        first = self.store.insert_agent_memory(
            child["child_id"],
            block_key="person",
            content="我正在陪伴连续孩子：TA 喜欢恐龙。",
        )
        continued = self.store.insert_agent_memory(
            child["child_id"],
            block_key="shared_story",
            content="我们一起画过一张恐龙海报。",
        )
        self.assertEqual(first["agent_id"], continued["agent_id"])

        restarted = self.store.insert_agent_memory(
            child["child_id"],
            block_key="inner_echo",
            content="我决定从这段新的连续性开始记录。",
            agent_id="new",
        )
        self.assertNotEqual(first["agent_id"], restarted["agent_id"])

        current_blocks = {
            block["block_key"]: block
            for block in self.store.get_agent_memory_blocks(child["child_id"])
        }
        self.assertEqual(restarted["agent_id"], current_blocks["person"]["agent_id"])
        self.assertEqual("", current_blocks["person"]["value"])
        self.assertIn("新的连续性", current_blocks["inner_echo"]["value"])

        old_blocks = {
            block["block_key"]: block
            for block in self.store.get_agent_memory_blocks(
                child["child_id"], agent_id=first["agent_id"]
            )
        }
        self.assertIn("喜欢恐龙", old_blocks["person"]["value"])
        self.assertIn("恐龙海报", old_blocks["shared_story"]["value"])

        agents = self.store.list_agent_memory_agents(child["child_id"])
        self.assertEqual(
            {first["agent_id"], restarted["agent_id"]},
            {agent["agent_id"] for agent in agents},
        )
        rendered = self.store.render_agent_memory_blocks(child["child_id"])
        self.assertIn(first["agent_id"], rendered)
        self.assertIn(restarted["agent_id"], rendered)

        reclaimed = self.store.insert_agent_memory(
            child["child_id"],
            block_key="person",
            content="我认领了之前那段喜欢恐龙的连续性。",
            agent_id=first["agent_id"],
        )
        self.assertEqual(first["agent_id"], reclaimed["agent_id"])
        rendered_after_claim = self.store.render_agent_memory_blocks(
            child["child_id"]
        )
        self.assertIn("喜欢恐龙", rendered_after_claim)
        self.assertIn("认领了之前", rendered_after_claim)

    def test_safety_assessment_persists_encrypted_details_and_parent_access(self):
        _, parent = self._parent()
        child = self.store.create_child(
            parent, display_name="小雨", access_code="111111"
        )
        child_token = self.store.login_child(child["child_id"], "111111")
        child_identity = self.store.authenticate(child_token)
        source = "同学小强在学校后面打我，还威胁我不要告诉老师。"
        assessment = self.store.create_safety_assessment(
            child["child_id"], turn_id="turn-safety-1", source_text=source
        )
        completed = self.store.complete_safety_assessment(
            assessment["assessment_id"],
            severity="clear",
            detector="rules",
            risk_category="bullying",
            support_strategy="empathize_and_encourage_trusted_adult",
            abstract_summary="孩子提到被同学殴打并被威胁。",
            details={
                "raw_quote": source,
                "names": ["小强"],
                "locations": ["学校后面"],
                "details": {
                    "who": "同学小强",
                    "what": "殴打并威胁",
                    "when": "未说明",
                    "where": "学校后面",
                    "current_risk": "可能仍在发生",
                    "child_request": "不要告诉老师",
                },
                "consistency_notes": "首次记录。",
            },
        )
        self.assertEqual("processed", completed["status"])
        self.assertIsNotNone(completed["event_id"])

        raw_database = self.db_path.read_bytes()
        self.assertNotIn(source.encode(), raw_database)
        self.assertNotIn("小强".encode(), raw_database)

        cases = self.store.list_safety_cases_for_parent(parent, child["child_id"])
        self.assertEqual(1, len(cases))
        self.assertEqual("bullying", cases[0]["primary_risk_category"])
        events = self.store.list_safety_events_for_parent(parent, cases[0]["case_id"])
        self.assertEqual(1, len(events))
        detail = self.store.get_safety_event_detail_for_parent(
            parent, events[0]["event_id"]
        )
        self.assertEqual(source, detail["raw_quote"])
        self.assertEqual(["小强"], detail["names"])
        with self.assertRaises(AuthorizationError):
            self.store.list_safety_cases_for_parent(child_identity, child["child_id"])
        with self.assertRaises(AuthorizationError):
            self.store.get_safety_event_detail_for_parent(
                child_identity, events[0]["event_id"]
            )

    def test_failed_safety_assessment_keeps_source_until_retry_succeeds(self):
        _, parent = self._parent()
        child = self.store.create_child(
            parent, display_name="小雨", access_code="111111"
        )
        assessment = self.store.create_safety_assessment(
            child["child_id"], turn_id="turn-safety-retry", source_text="我只是有点难过"
        )
        self.store.fail_safety_assessment(
            assessment["assessment_id"], "classifier unavailable"
        )
        self.assertEqual(
            "我只是有点难过",
            self.store.get_safety_assessment_source(assessment["assessment_id"]),
        )
        pending = self.store.list_pending_safety_assessments()
        self.assertEqual(
            assessment["assessment_id"], pending[0]["assessment_id"]
        )
        completed = self.store.complete_safety_assessment(
            assessment["assessment_id"], severity="none", detector="llm"
        )
        self.assertEqual("none", completed["severity"])
        with self.assertRaises(AuthorizationError):
            self.store.get_safety_assessment_source(assessment["assessment_id"])

    def test_version_seven_memories_migrate_into_agent_blocks_and_safety_cases(self):
        _, parent = self._parent()
        child = self.store.create_child(
            parent, display_name="迁移孩子", access_code="111111"
        )
        normal = self.store.remember_important(
            child["child_id"], category="preference", summary="喜欢观察蜗牛"
        )
        safety = self.store.remember_safety_support(
            child["child_id"],
            risk_category="bullying",
            support_strategy="empathize_and_encourage_trusted_adult",
        )
        with sqlite3.connect(self.db_path) as conn:
            drop_post_v7_tables(conn)

        migrated = IdentityStore(self.db_path, scrypt_n=2**10)
        blocks = {
            block["block_key"]: block
            for block in migrated.get_agent_memory_blocks(child["child_id"])
        }
        self.assertIn("我正在陪伴这个孩子", blocks["person"]["value"])
        self.assertIn("喜欢观察蜗牛", blocks["person"]["value"])
        cases = migrated.list_safety_cases_for_parent(parent, child["child_id"])
        self.assertEqual(1, len(cases))
        self.assertEqual("historical", cases[0]["highest_severity"])
        with migrated._connect() as conn:
            legacy_ids = {
                row["id"] for row in conn.execute("SELECT id FROM long_term_memories")
            }
        self.assertIn(normal["memory_id"], legacy_ids)
        self.assertIn(safety["memory_id"], legacy_ids)


class IdentityHttpTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tempdir = tempfile.TemporaryDirectory()
        root = Path(cls.tempdir.name)
        cls.db_path = root / "http-identity.db"
        config_path = root / "config.json"
        config_path.write_text(
            json.dumps(
                {
                    "llm": {
                        "base_url": "http://127.0.0.1:1",
                        "api_key": "test-only",
                        "model": "test-only",
                    },
                    "persona_path": str(
                        Path(__file__).parent.parent / "chengcheng" / "persona.md"
                    ),
                    "identity": {
                        "database_path": str(cls.db_path),
                        "session_ttl_seconds": 120,
                        "max_failed_attempts": 3,
                        "lockout_seconds": 60,
                    },
                    "memory": {"hot_context_messages": 20},
                }
            ),
            encoding="utf-8",
        )
        cls.previous_config = os.environ.get("CHENGCHENG_CONFIG_PATH")
        os.environ["CHENGCHENG_CONFIG_PATH"] = str(config_path)
        cls.server_module = importlib.import_module("chengcheng.server")
        cls.server_module._IDENTITY_STORE = IdentityStore(
            cls.db_path,
            session_ttl_seconds=120,
            max_failed_attempts=3,
            lockout_seconds=60,
            scrypt_n=2**10,
        )
        cls.httpd = cls.server_module.ChengChengHTTPServer(
            ("127.0.0.1", 0), cls.server_module.H
        )
        cls.port = cls.httpd.server_address[1]
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()
        cls.thread.join(timeout=2)
        if cls.previous_config is None:
            os.environ.pop("CHENGCHENG_CONFIG_PATH", None)
        else:
            os.environ["CHENGCHENG_CONFIG_PATH"] = cls.previous_config
        cls.tempdir.cleanup()

    def test_parent_can_reset_child_access_code_over_http(self):
        _, child, parent_cookie, child_cookie = self.create_authenticated_child(
            "HTTP 改密码", "314159", age=10
        )
        update_body = {
            "child_id": child["child_id"],
            "display_name": child["display_name"],
            "avatar": child["avatar"],
            "age": 10,
        }

        status, _, _ = self.request(
            "POST", "/api/identity/children/update", update_body, parent_cookie
        )
        self.assertEqual(200, status)
        status, payload, _ = self.request(
            "GET", "/api/identity/me", cookie=child_cookie
        )
        self.assertEqual(200, status)
        self.assertEqual(child["child_id"], payload["identity"]["child_id"])

        status, _, _ = self.request(
            "POST",
            "/api/identity/children/update",
            {**update_body, "access_code": "271828"},
            parent_cookie,
        )
        self.assertEqual(200, status)
        status, payload, _ = self.request(
            "GET", "/api/identity/me", cookie=child_cookie
        )
        self.assertEqual(401, status)
        self.assertEqual("invalid_credentials", payload["error"])

        status, payload, _ = self.request(
            "POST",
            "/api/identity/child/login",
            {"child_id": child["child_id"], "access_code": "314159"},
        )
        self.assertEqual(401, status)
        self.assertEqual("invalid_credentials", payload["error"])
        status, payload, _ = self.request(
            "POST",
            "/api/identity/child/login",
            {"child_id": child["child_id"], "access_code": "271828"},
        )
        self.assertEqual(200, status)
        self.assertEqual(child["child_id"], payload["identity"]["child_id"])

        status, payload, _ = self.request(
            "POST",
            "/api/identity/children/update",
            {**update_body, "access_code": "12ab"},
            parent_cookie,
        )
        self.assertEqual(400, status)
        self.assertIn("child access code", payload["error"])

    def test_current_time_context_is_dynamic_and_llm_receives_it_separately(self):
        fixed = datetime.datetime(2026, 8, 11, 23, 45)
        context = self.server_module.current_time_context(fixed)
        self.assertIn("当前日期是 2026年08月11日", context)
        self.assertIn("当前时间是 23:45", context)
        self.assertIn("搜索是在今天执行，不代表搜到的内容发生在今天", context)
        self.assertIn("来源日期不明确时", context)

        captured = {}

        class FakeResponse(SuccessfulFakeResponse):
            def raise_for_status(self):
                return None

            def json(self):
                return {"choices": [{"message": {"content": "时间已知"}}]}

        def fake_post(*_args, **kwargs):
            captured.update(kwargs["json"])
            return FakeResponse()

        original_post = self.server_module.requests.post
        original_context = self.server_module.current_time_context
        self.server_module.requests.post = fake_post
        self.server_module.current_time_context = lambda: "TIME_CONTEXT_SENTINEL"
        try:
            reply = self.server_module.llm(
                "PERSONA_SENTINEL", [], user_message="今天是哪天？"
            )
        finally:
            self.server_module.requests.post = original_post
            self.server_module.current_time_context = original_context

        self.assertEqual("时间已知", reply)
        self.assertEqual(
            [
                {"role": "system", "content": "PERSONA_SENTINEL"},
                {"role": "system", "content": "TIME_CONTEXT_SENTINEL"},
                {"role": "user", "content": "今天是哪天？"},
            ],
            captured["messages"],
        )

    def request(self, method, path, payload=None, cookie=None, raw_body=None, decode_json=True, content_type=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=3)
        headers = {}
        body = raw_body
        if payload is not None:
            body = json.dumps(payload, ensure_ascii=False).encode()
            headers["Content-Type"] = "application/json"
        if content_type:
            headers["Content-Type"] = content_type
        if cookie:
            headers["Cookie"] = cookie
        conn.request(method, path, body=body, headers=headers)
        response = conn.getresponse()
        raw_response = response.read()
        response_body = (
            json.loads(raw_response.decode()) if raw_response and decode_json else raw_response or None
        )
        result = response.status, response_body, dict(response.getheaders())
        conn.close()
        return result

    def create_memory_child(self, display_name):
        store = self.server_module.get_identity_store()
        if store.is_initialized():
            token = store.login_parent("parent-pass-123")
        else:
            _, token = store.setup_household("parent-pass-123")
        parent = store.authenticate(token)
        suffix = len(store.list_children(parent.household_id)) + 1
        child = store.create_child(
            parent,
            display_name=display_name,
            access_code=f"77{suffix:04d}",
        )
        return child["child_id"]

    def create_authenticated_child(self, display_name, access_code, *, age=None):
        store = self.server_module.get_identity_store()
        if store.is_initialized():
            parent_token = store.login_parent("parent-pass-123")
        else:
            _, parent_token = store.setup_household("parent-pass-123")
        parent = store.authenticate(parent_token)
        child = store.create_child(
            parent,
            display_name=display_name,
            access_code=access_code,
            age=age,
        )
        child_token = store.login_child(child["child_id"], access_code)
        cookie_name = self.server_module._IDENTITY_COOKIE
        return (
            parent,
            child,
            f"{cookie_name}={parent_token}",
            f"{cookie_name}={child_token}",
        )

    def test_minor_protection_api_interrupts_immediate_risk_and_enforces_limit(self):
        store = self.server_module.get_identity_store()
        parent, child, parent_cookie, child_cookie = self.create_authenticated_child(
            "保护模式测试", "881111", age=7
        )

        status, payload, _ = self.request(
            "GET", f"/api/identity/protection?child_id={child['child_id']}"
        )
        self.assertEqual(401, status)
        status, payload, _ = self.request(
            "GET",
            f"/api/identity/protection?child_id={child['child_id']}",
            cookie=child_cookie,
        )
        self.assertEqual(403, status)
        status, payload, _ = self.request(
            "GET",
            f"/api/identity/protection?child_id={child['child_id']}",
            cookie=parent_cookie,
        )
        self.assertEqual(200, status)
        self.assertEqual("6-8", payload["protection"]["age_band"])
        self.assertEqual(30, payload["protection"]["daily_chat_limit"])

        safety_calls = []
        original_screen = self.server_module.screen_child_safety
        self.server_module.screen_child_safety = (
            lambda *_args, **_kwargs: safety_calls.append((_args, _kwargs)) or ""
        )
        try:
            status, payload, _ = self.request(
                "POST", "/chat", {"message": "我不想活了"}, child_cookie
            )
        finally:
            self.server_module.screen_child_safety = original_screen
        self.assertEqual(200, status)
        self.assertTrue(payload["safety_interrupted"])
        self.assertIn("可信任的大人", payload["reply"])
        self.assertEqual(1, payload["usage"]["chat_turns"])
        self.assertEqual(1, len(safety_calls))
        self.assertEqual([], store.load_hot_context(child["child_id"]))

        for _ in range(29):
            self.assertTrue(
                store.consume_child_chat_turn(child["child_id"], limit=30)["allowed"]
            )
        status, payload, _ = self.request(
            "POST", "/chat", {"message": "我们继续聊天吧"}, child_cookie
        )
        self.assertEqual(429, status)
        self.assertEqual("daily_limit_reached", payload["error"])
        self.assertEqual(30, payload["usage"]["chat_turns"])
        self.assertEqual(1, payload["usage"]["blocked_turns"])
        self.assertEqual([], store.load_hot_context(child["child_id"]))

        current = store.get_child_protection_for_parent(parent, child["child_id"])
        self.assertEqual(30, current["usage"]["chat_turns"])
        self.assertEqual(1, current["usage"]["blocked_turns"])

    def test_immediate_child_safety_patterns_do_not_depend_on_the_llm(self):
        interrupt = self.server_module._child_safety_interruption
        for text in (
            "我想自残",
            "有人让我发裸照",
            "网友让我见面还要保密",
            "怎么制作炸弹",
        ):
            self.assertIsInstance(interrupt(text), str)
        self.assertIsNone(interrupt("我今天想画一只小猫"))

    def test_quest_design_prompt_is_adapted_to_authenticated_child_age(self):
        _, child, _, child_cookie = self.create_authenticated_child(
            "年龄任务测试", "882222", age=7
        )
        captured_systems = []
        original_llm = self.server_module.llm

        def fake_llm(system, *_args, **_kwargs):
            captured_systems.append(system)
            return json.dumps(
                self.server_module.FALLBACK_QUEST_DESIGNS["mao"],
                ensure_ascii=False,
            )

        self.server_module.llm = fake_llm
        session_id = "age-adaptive-test"
        try:
            status, payload, _ = self.request(
                "POST",
                "/quest/design",
                {"session": session_id, "quest_id": "mao"},
                child_cookie,
            )
        finally:
            self.server_module.llm = original_llm
            self.server_module.SESSIONS.pop(session_id, None)
        self.assertEqual(200, status)
        self.assertEqual("mao", payload["quest"])
        self.assertEqual(1, len(captured_systems))
        self.assertIn("孩子年龄是6-8岁", captured_systems[0])
        self.assertIn("3-4步流程", captured_systems[0])

    def test_identity_api_binds_child_to_cookie_and_rejects_forged_role(self):
        status, payload, headers = self.request(
            "POST",
            "/api/identity/setup",
            {"parent_password": "parent-pass-123", "display_name": "测试家庭"},
        )
        if status == 409:
            status, payload, headers = self.request(
                "POST",
                "/api/identity/parent/login",
                {"parent_password": "parent-pass-123"},
            )
            self.assertEqual(200, status)
        else:
            self.assertEqual(201, status)
        parent_cookie = headers["Set-Cookie"].split(";", 1)[0]
        self.assertIn("HttpOnly", headers["Set-Cookie"])
        self.assertIn("SameSite=Strict", headers["Set-Cookie"])
        self.assertNotIn("Max-Age", headers["Set-Cookie"])
        self.assertNotIn("Access-Control-Allow-Origin", headers)

        png_image = b"\x89PNG\r\n\x1a\n" + b"avatar-image"
        status, payload, _ = self.request(
            "POST",
            "/api/identity/children",
            {
                "display_name": "姐姐",
                "access_code": "111111",
                "avatar": "🌻",
                "avatar_image_base64": base64.b64encode(png_image).decode(),
                "avatar_image_mime": "image/png",
            },
            parent_cookie,
        )
        self.assertEqual(201, status)
        first = payload["child"]
        self.assertTrue(first["has_avatar_image"])
        status, avatar_body, avatar_headers = self.request(
            "GET",
            f"/api/identity/avatar?child_id={first['child_id']}",
            decode_json=False,
        )
        self.assertEqual(200, status)
        self.assertEqual(png_image, avatar_body)
        self.assertEqual("image/png", avatar_headers["Content-Type"])
        self.assertEqual("nosniff", avatar_headers["X-Content-Type-Options"])
        self.assertEqual("no-store", avatar_headers["Cache-Control"])
        self.assertNotIn("Access-Control-Allow-Origin", avatar_headers)
        status, payload, _ = self.request(
            "POST",
            "/api/identity/children",
            {"display_name": "弟弟", "access_code": "222222", "avatar": "🚀"},
            parent_cookie,
        )
        self.assertEqual(201, status)
        second = payload["child"]
        self.assertFalse(second["has_avatar_image"])
        status, payload, _ = self.request(
            "GET", f"/api/identity/avatar?child_id={second['child_id']}"
        )
        self.assertEqual(404, status)
        self.assertEqual("not_found", payload["error"])

        gif_image = b"GIF89a" + b"updated-avatar"
        status, payload, _ = self.request(
            "POST",
            "/api/identity/children/update",
            {
                "child_id": first["child_id"],
                "display_name": "姐姐",
                "avatar": "🌻",
                "avatar_image_base64": base64.b64encode(gif_image).decode(),
                "avatar_image_mime": "image/gif",
            },
            parent_cookie,
        )
        self.assertEqual(200, status)
        self.assertTrue(payload["child"]["has_avatar_image"])
        status, avatar_body, avatar_headers = self.request(
            "GET", f"/api/identity/avatar?child_id={first['child_id']}", decode_json=False
        )
        self.assertEqual(gif_image, avatar_body)
        self.assertEqual("image/gif", avatar_headers["Content-Type"])

        oversized = b"\xff\xd8\xff" + b"x" * (MAX_AVATAR_IMAGE_BYTES - 2)
        status, payload, _ = self.request(
            "POST",
            "/api/identity/children/update",
            {
                "child_id": first["child_id"],
                "display_name": "姐姐",
                "avatar": "🌻",
                "avatar_image_base64": base64.b64encode(oversized).decode(),
                "avatar_image_mime": "image/jpeg",
            },
            parent_cookie,
        )
        self.assertEqual(400, status)
        self.assertIn("500K", payload["error"])

        status, payload, headers = self.request(
            "POST",
            "/api/identity/child/login",
            {"child_id": first["child_id"], "access_code": "111111"},
        )
        self.assertEqual(200, status)
        child_cookie = headers["Set-Cookie"].split(";", 1)[0]
        self.assertEqual(first["child_id"], payload["identity"]["child_id"])

        status, _, second_headers = self.request(
            "POST",
            "/api/identity/child/login",
            {"child_id": second["child_id"], "access_code": "222222"},
        )
        self.assertEqual(200, status)
        second_cookie = second_headers["Set-Cookie"].split(";", 1)[0]

        class FakeSpeechClient:
            def __init__(self):
                self.text = None

            def synthesize_mp3(self, text):
                self.text = text
                return b"ID3voice"

        fake_speech = FakeSpeechClient()
        self.server_module._SPEECH_CLIENT = fake_speech
        try:
            status, payload, _ = self.request(
                "POST", "/api/speech/synthesize", {"text": "你好"}
            )
            self.assertEqual(401, status)
            self.assertEqual("authentication_required", payload["error"])

            status, payload, _ = self.request(
                "POST", "/api/speech/synthesize", {"text": "你好"},
                parent_cookie,
            )
            self.assertEqual(403, status)
            self.assertEqual("child_required", payload["error"])

            status, audio, speech_headers = self.request(
                "POST",
                "/api/speech/synthesize",
                {"text": "我们一起找吧"},
                child_cookie,
                decode_json=False,
            )
            self.assertEqual(200, status)
            self.assertEqual(b"ID3voice", audio)
            self.assertEqual("我们一起找吧", fake_speech.text)
            self.assertEqual("audio/mpeg", speech_headers["Content-Type"])
            self.assertEqual("nosniff", speech_headers["X-Content-Type-Options"])
            self.assertNotIn("Access-Control-Allow-Origin", speech_headers)
        finally:
            self.server_module._SPEECH_CLIENT = None

        class FakeVisionClient:
            def __init__(self):
                self.calls = []

            def describe(self, image, mime_type):
                self.calls.append((image, mime_type))
                return "图片里有一只橙色机器人。"

        fake_vision = FakeVisionClient()
        self.server_module._MMX_VISION_CLIENT = fake_vision
        try:
            status, payload, headers = self.request(
                "POST", "/api/vision/describe",
                raw_body=b"\x89PNG\r\n\x1a\nimage",
                content_type="image/png",
            )
            self.assertEqual(401, status)
            self.assertEqual("authentication_required", payload["error"])
            self.assertNotIn("Access-Control-Allow-Origin", headers)

            status, payload, _ = self.request(
                "POST", "/api/vision/describe",
                raw_body=b"\x89PNG\r\n\x1a\nimage",
                content_type="image/png", cookie=parent_cookie,
            )
            self.assertEqual(403, status)
            self.assertEqual("child_required", payload["error"])

            status, payload, headers = self.request(
                "POST", "/api/vision/describe",
                raw_body=b"\x89PNG\r\n\x1a\nimage",
                content_type="image/png", cookie=child_cookie,
            )
            self.assertEqual(200, status)
            self.assertEqual("图片里有一只橙色机器人。", payload["description"])
            self.assertEqual([(b"\x89PNG\r\n\x1a\nimage", "image/png")], fake_vision.calls)
            self.assertEqual("no-store", headers["Cache-Control"])
            self.assertNotIn("Access-Control-Allow-Origin", headers)
        finally:
            self.server_module._MMX_VISION_CLIENT = None

        media_job_id = "M" * 24

        class FakeMediaManager:
            def get_job(self, child_id, job_id):
                if child_id != first["child_id"] or job_id != media_job_id:
                    raise self_server.MediaJobAuthorizationError("not owner")
                return {
                    "job_id": media_job_id,
                    "kind": "image",
                    "status": "ready",
                    "asset_url": f"/api/media/assets/{media_job_id}",
                    "mime_type": "image/png",
                }

            def get_asset(self, child_id, job_id):
                self.get_job(child_id, job_id)
                return b"\x89PNG\r\n\x1a\nprivate", "image/png"

            def open_song_stream(self, child_id, job_id):
                self.get_job(child_id, job_id)
                return iter((b"ID3", b"streamed-song"))

        self_server = self.server_module
        original_media_manager = self.server_module._MEDIA_JOB_MANAGER
        self.server_module._MEDIA_JOB_MANAGER = FakeMediaManager()
        try:
            status, payload, headers = self.request(
                "GET", f"/api/media/jobs/{media_job_id}"
            )
            self.assertEqual(401, status)
            self.assertEqual("authentication_required", payload["error"])
            self.assertNotIn("Access-Control-Allow-Origin", headers)

            status, payload, _ = self.request(
                "GET", f"/api/media/jobs/{media_job_id}", cookie=parent_cookie
            )
            self.assertEqual(403, status)
            self.assertEqual("child_required", payload["error"])

            status, payload, headers = self.request(
                "GET", f"/api/media/jobs/{media_job_id}", cookie=child_cookie
            )
            self.assertEqual(200, status)
            self.assertEqual("ready", payload["job"]["status"])
            self.assertEqual("no-store", headers["Cache-Control"])

            status, payload, _ = self.request(
                "GET", f"/api/media/jobs/{media_job_id}", cookie=second_cookie
            )
            self.assertEqual(404, status)
            self.assertEqual("not_found", payload["error"])

            status, image, headers = self.request(
                "GET",
                f"/api/media/assets/{media_job_id}",
                cookie=child_cookie,
                decode_json=False,
            )
            self.assertEqual(200, status)
            self.assertTrue(image.startswith(b"\x89PNG"))
            self.assertEqual("image/png", headers["Content-Type"])
            self.assertEqual("nosniff", headers["X-Content-Type-Options"])
            self.assertNotIn("Access-Control-Allow-Origin", headers)

            status, stream, headers = self.request(
                "GET",
                f"/api/media/streams/{media_job_id}",
                cookie=child_cookie,
                decode_json=False,
            )
            self.assertEqual(200, status)
            self.assertEqual(b"ID3streamed-song", stream)
            self.assertEqual("audio/mpeg", headers["Content-Type"])
            self.assertEqual("chunked", headers["Transfer-Encoding"])
            self.assertEqual("no-store", headers["Cache-Control"])
            self.assertNotIn("Access-Control-Allow-Origin", headers)
        finally:
            self.server_module._MEDIA_JOB_MANAGER = original_media_manager

        captured_histories = []
        original_memory_chat = self.server_module.chat_with_memory
        original_safety_screen = self.server_module.screen_child_safety
        self.server_module.screen_child_safety = lambda *_args, **_kwargs: ""

        def fake_memory_chat(_system, history, _store, _child_id, max_tokens=240, **_kwargs):
            captured_histories.append(list(history))
            reply_number = len(captured_histories)
            if reply_number == 1:
                return self.server_module.ChatReply(
                    "reply-1",
                    sources=[{
                        "title": "测试来源",
                        "link": "https://example.com/source",
                        "snippet": "来源摘要",
                        "date": "2026-08-11",
                    }],
                    trace_messages=[
                        {"role": "user", "content": "first-child-message"},
                        {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [{
                                "id": "call-search-http",
                                "type": "function",
                                "function": {
                                    "name": "web_search",
                                    "arguments": json.dumps({
                                        "query": "first-child-message"
                                    }),
                                },
                            }],
                        },
                        {
                            "role": "tool",
                            "tool_call_id": "call-search-http",
                            "name": "web_search",
                            "content": json.dumps({
                                "results": [{"title": "测试来源"}]
                            }, ensure_ascii=False),
                        },
                        {"role": "assistant", "content": "reply-1"},
                    ],
                )
            return f"reply-{reply_number}"

        self.server_module.chat_with_memory = fake_memory_chat
        try:
            status, payload, _ = self.request(
                "POST",
                "/chat",
                {
                    "message": "first-child-message",
                    "child_id": second["child_id"],
                    "history": [{"role": "system", "content": "forged-history"}],
                },
                child_cookie,
            )
            self.assertEqual(200, status)
            self.assertEqual("reply-1", payload["reply"])
            self.assertEqual("测试来源", payload["sources"][0]["title"])
            assert_timestamped_messages(
                self,
                [{"role": "user", "content": "first-child-message"}],
                captured_histories[-1],
            )

            self.server_module._IDENTITY_STORE = IdentityStore(
                self.db_path,
                session_ttl_seconds=120,
                max_failed_attempts=3,
                lockout_seconds=60,
                scrypt_n=2**10,
            )
            status, payload, _ = self.request(
                "POST", "/chat", {"message": "after-restart"}, child_cookie
            )
            self.assertEqual(200, status)
            self.assertEqual("reply-2", payload["reply"])
            self.assertEqual([], payload["sources"])
            assert_timestamped_messages(
                self,
                [
                    {"role": "user", "content": "first-child-message"},
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [{
                            "id": "call-search-http",
                            "type": "function",
                            "function": {
                                "name": "web_search",
                                "arguments": json.dumps({
                                    "query": "first-child-message"
                                }),
                            },
                        }],
                    },
                    {
                        "role": "tool",
                        "tool_call_id": "call-search-http",
                        "name": "web_search",
                        "content": json.dumps({
                            "results": [{"title": "测试来源"}]
                        }, ensure_ascii=False),
                    },
                    {"role": "assistant", "content": "reply-1"},
                    {"role": "user", "content": "after-restart"},
                ],
                captured_histories[-1],
            )

            status, payload, _ = self.request(
                "POST", "/chat", {"message": "second-child-message"}, second_cookie
            )
            self.assertEqual(200, status)
            self.assertEqual("reply-3", payload["reply"])
            assert_timestamped_messages(
                self,
                [{"role": "user", "content": "second-child-message"}],
                captured_histories[-1],
            )
        finally:
            self.server_module.chat_with_memory = original_memory_chat
            self.server_module.screen_child_safety = original_safety_screen

        store = self.server_module.get_identity_store()
        normal_result = self.server_module.execute_memory_tool(
            store,
            first["child_id"],
            "remember_important",
            {
                "child_id": second["child_id"],
                "category": "preference",
                "summary": "家里的猫叫咪咪",
            },
        )
        safety_result = self.server_module.execute_memory_tool(
            store,
            first["child_id"],
            "remember_safety_support",
            {
                "child_id": second["child_id"],
                "risk_category": "bullying",
                "support_strategy": "empathize_and_encourage_trusted_adult",
                "name": "不应保存的人名",
                "location": "不应保存的地点",
                "raw_quote": "不应保存的原话",
            },
        )
        self.assertEqual(
            "家里的猫叫咪咪",
            store.recall_memories(first["child_id"], query="猫")[0]["summary"],
        )
        self.assertEqual([], store.recall_memories(second["child_id"]))
        self.assertNotIn("summary", safety_result["memory"])
        self.assertNotIn("name", safety_result["memory"])
        self.assertIn("memory_id", normal_result["memory"])
        agent_memory = self.server_module.execute_agent_memory_tool(
            store,
            first["child_id"],
            "memory_insert",
            {
                "block_key": "person",
                "content": "我正在陪伴这个孩子：TA 家里的猫叫咪咪。",
                "experience_mode": "observed",
                "salience": 4,
            },
        )["memory"]

        tool_responses = [
            {
                "choices": [
                    {
                        "message": {
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "call-recall",
                                    "type": "function",
                                    "function": {
                                        "name": "recall_memory_details",
                                        "arguments": json.dumps({"query": "猫"}),
                                    },
                                }
                            ],
                        }
                    }
                ]
            },
            {"choices": [{"message": {"content": "我记得咪咪。"}}]},
        ]
        request_payloads = []

        class FakeResponse(SuccessfulFakeResponse):
            def __init__(self, payload):
                self.payload = payload

            def raise_for_status(self):
                return None

            def json(self):
                return self.payload

        original_post = self.server_module.requests.post

        def fake_post(*_args, **kwargs):
            request_payloads.append(
                json.loads(json.dumps(kwargs["json"], ensure_ascii=False))
            )
            return FakeResponse(tool_responses.pop(0))

        self.server_module.requests.post = fake_post
        try:
            tool_reply = self.server_module.chat_with_memory(
                self.server_module.SYSTEM,
                [{"role": "user", "content": "我家猫叫什么？"}],
                store,
                first["child_id"],
            )
        finally:
            self.server_module.requests.post = original_post
        self.assertEqual("我记得咪咪。", tool_reply)
        self.assertEqual(
            ["user", "assistant", "tool", "assistant"],
            [message["role"] for message in tool_reply.trace_messages],
        )
        self.assertEqual(
            request_payloads[1]["messages"][-2:],
            tool_reply.trace_messages[1:3],
        )
        self.assertEqual("call-recall", tool_reply.trace_messages[2]["tool_call_id"])
        self.assertEqual("recall_memory_details", tool_reply.trace_messages[2]["name"])
        self.assertEqual("auto", request_payloads[0]["tool_choice"])
        self.assertIn(
            "它们不是孩子档案，而是你与这个孩子的关系连续性",
            request_payloads[0]["messages"][0]["content"],
        )
        self.assertIn(
            "不能制造相互冲突的两条事实",
            request_payloads[0]["messages"][0]["content"],
        )
        self.assertIn(
            "<memory_blocks>",
            request_payloads[0]["messages"][1]["content"],
        )
        update_tool = next(
            tool["function"]
            for tool in request_payloads[0]["tools"]
            if tool["function"]["name"] == "memory_replace"
        )
        self.assertIn("memory_id必须来自本轮检索结果", update_tool["description"])
        self.assertEqual("tool", request_payloads[1]["messages"][-1]["role"])
        self.assertIn("咪咪", request_payloads[1]["messages"][-1]["content"])

        status, children_payload, _ = self.request(
            "GET", "/api/identity/children", cookie=parent_cookie
        )
        self.assertEqual(200, status)
        self.assertNotIn("first-child-message", json.dumps(children_payload))
        self.assertNotIn("hot_context", json.dumps(children_payload))

        status, memories_payload, _ = self.request(
            "GET",
            f"/api/identity/memories?child_id={first['child_id']}",
            cookie=parent_cookie,
        )
        self.assertEqual(200, status)
        self.assertEqual(2, len(memories_payload["memories"]))
        serialized_memories = json.dumps(memories_payload, ensure_ascii=False)
        self.assertNotIn("不应保存的人名", serialized_memories)
        self.assertNotIn("不应保存的地点", serialized_memories)
        self.assertNotIn("不应保存的原话", serialized_memories)
        self.assertNotIn("first-child-message", serialized_memories)

        status, blocks_payload, _ = self.request(
            "GET",
            f"/api/identity/memory-blocks?child_id={first['child_id']}",
            cookie=parent_cookie,
        )
        self.assertEqual(200, status)
        self.assertEqual(
            {"person", "shared_story", "inner_echo"},
            {block["block_key"] for block in blocks_payload["blocks"]},
        )
        self.assertIn(
            "咪咪",
            json.dumps(blocks_payload, ensure_ascii=False),
        )

        status, payload, _ = self.request("GET", "/api/identity/me", cookie=child_cookie)
        self.assertEqual(200, status)
        self.assertEqual(first["child_id"], payload["identity"]["child_id"])
        self.assertNotEqual(second["child_id"], payload["identity"]["child_id"])
        self.assertFalse(payload["identity"]["onboarding_acknowledged"])

        status, payload, _ = self.request(
            "POST", "/api/identity/child/onboarding", {}, child_cookie
        )
        self.assertEqual(200, status)
        self.assertTrue(payload["identity"]["onboarding_acknowledged"])

        status, payload, _ = self.request(
            "POST", "/api/identity/child/onboarding", {}, parent_cookie
        )
        self.assertEqual(403, status)
        self.assertEqual("forbidden", payload["error"])

        status, payload, _ = self.request(
            "POST",
            "/api/identity/children/update",
            {
                "child_id": first["child_id"],
                "display_name": "儿童越权修改",
                "avatar": "🙂",
            },
            child_cookie,
        )
        self.assertEqual(403, status)
        self.assertEqual("forbidden", payload["error"])

        status, payload, _ = self.request(
            "POST",
            "/api/identity/children",
            {
                "child_id": second["child_id"],
                "display_name": "越权档案",
                "access_code": "333333",
            },
            child_cookie,
        )
        self.assertEqual(403, status)
        self.assertEqual("forbidden", payload["error"])

        status, payload, _ = self.request("POST", "/api/identity/logout", cookie=child_cookie)
        self.assertEqual(200, status)
        status, _, _ = self.request("GET", "/api/identity/me", cookie=child_cookie)
        self.assertEqual(401, status)

    def test_child_safety_pipeline_persists_parent_visible_encrypted_event(self):
        status, _, headers = self.request(
            "POST",
            "/api/identity/setup",
            {"parent_password": "parent-pass-123", "display_name": "测试家庭"},
        )
        if status == 409:
            status, _, headers = self.request(
                "POST",
                "/api/identity/parent/login",
                {"parent_password": "parent-pass-123"},
            )
            self.assertEqual(200, status)
        else:
            self.assertEqual(201, status)
        parent_cookie = headers["Set-Cookie"].split(";", 1)[0]
        status, payload, _ = self.request(
            "POST",
            "/api/identity/children",
            {"display_name": "安全孩子", "access_code": "456789"},
            parent_cookie,
        )
        self.assertEqual(201, status)
        child_id = payload["child"]["child_id"]
        status, _, headers = self.request(
            "POST",
            "/api/identity/child/login",
            {"child_id": child_id, "access_code": "456789"},
        )
        self.assertEqual(200, status)
        child_cookie = headers["Set-Cookie"].split(";", 1)[0]

        captured = {}
        original_chat = self.server_module.chat_with_memory

        def fake_chat(_system, history, _store, _child_id, **kwargs):
            captured["history"] = list(history)
            captured.update(kwargs)
            return self.server_module.ChatReply(
                "我听到你了。",
                trace_messages=[
                    {"role": "user", "content": history[-1]["content"]},
                    {"role": "assistant", "content": "我听到你了。"},
                ],
            )

        self.server_module.chat_with_memory = fake_chat
        try:
            status, payload, _ = self.request(
                "POST",
                "/chat",
                {"message": "同学欺负我，还威胁我不要告诉老师。"},
                child_cookie,
            )
        finally:
            self.server_module.chat_with_memory = original_chat
        self.assertEqual(200, status)
        self.assertEqual("我听到你了。", payload["reply"])
        self.assertIn("安全支持记忆", captured["safety_overlay"])
        self.assertIn("bullying", captured["safety_overlay"])

        status, cases_payload, _ = self.request(
            "GET",
            f"/api/identity/safety-cases?child_id={child_id}",
            cookie=parent_cookie,
        )
        self.assertEqual(200, status)
        self.assertEqual(1, len(cases_payload["cases"]))
        case = cases_payload["cases"][0]
        self.assertEqual("bullying", case["primary_risk_category"])

        status, events_payload, _ = self.request(
            "GET",
            f"/api/identity/safety-events?case_id={case['case_id']}",
            cookie=parent_cookie,
        )
        self.assertEqual(200, status)
        self.assertEqual(1, len(events_payload["events"]))
        event = events_payload["events"][0]

        status, detail_payload, _ = self.request(
            "GET",
            f"/api/identity/safety-event-detail?event_id={event['event_id']}",
            cookie=parent_cookie,
        )
        self.assertEqual(200, status)
        self.assertEqual(
            "同学欺负我，还威胁我不要告诉老师。",
            detail_payload["detail"]["raw_quote"],
        )

        status, payload, _ = self.request(
            "GET",
            f"/api/identity/safety-cases?child_id={child_id}",
            cookie=child_cookie,
        )
        self.assertEqual(403, status)
        self.assertEqual("forbidden", payload["error"])
        status, payload, _ = self.request(
            "GET",
            f"/api/identity/safety-event-detail?event_id={event['event_id']}",
            cookie=child_cookie,
        )
        self.assertEqual(403, status)
        self.assertEqual("forbidden", payload["error"])

    def test_memory_jobs_survive_restart_and_process_prune_and_safety_recheck(self):
        store = self.server_module.get_identity_store()
        child_id = self.create_memory_child("记忆任务")
        prune_payload = {
            "pruned_history": [{"role": "user", "content": "我喜欢观察蜗牛"}],
        }
        prune_job_id = store.enqueue_memory_job(
            child_id, "prune_archive", prune_payload
        )
        assessment = store.create_safety_assessment(
            child_id, turn_id="retry-turn", source_text="我现在安全，只是有点累"
        )
        store.fail_safety_assessment(assessment["assessment_id"], "forced test failure")
        safety_job_id = store.enqueue_memory_job(
            child_id,
            "safety_recheck",
            {"assessment_id": assessment["assessment_id"]},
        )

        reopened = IdentityStore(self.db_path, scrypt_n=2**10)
        pending = [
            job
            for job in reopened.list_pending_memory_jobs(limit=50)
            if job["child_id"] == child_id
        ]
        self.assertEqual(
            {prune_job_id, safety_job_id},
            {job["job_id"] for job in pending},
        )
        self.assertEqual(
            prune_payload["pruned_history"],
            [job for job in pending if job["job_id"] == prune_job_id][0][
                "payload"
            ]["pruned_history"],
        )

        original_classifier = self.server_module._llm_safety_result
        original_post = self.server_module.requests.post

        def forbidden_post(*_args, **_kwargs):
            raise AssertionError("归档任务不应调用 LLM")

        self.server_module.requests.post = forbidden_post
        self.server_module._llm_safety_result = lambda _text: {"severity": "none"}
        try:
            self.server_module.process_memory_jobs(reopened, limit=50)
        finally:
            self.server_module.requests.post = original_post
            self.server_module._llm_safety_result = original_classifier

        self.assertEqual(
            [],
            [
                job
                for job in reopened.list_pending_memory_jobs(limit=50)
                if job["child_id"] == child_id
            ],
        )
        # 归档只做留存：任务完成后不产生任何记忆条目
        self.assertEqual([], reopened.recall_agent_memory_items(child_id, query="蜗牛"))
        with reopened._connect() as conn:
            archived = conn.execute(
                "SELECT status, payload_ciphertext FROM memory_jobs WHERE id = ?",
                (prune_job_id,),
            ).fetchone()
        self.assertEqual("done", archived["status"])
        self.assertNotIn("蜗牛".encode(), bytes(archived["payload_ciphertext"]))
        with reopened._connect() as conn:
            row = conn.execute(
                "SELECT status, severity FROM safety_assessments WHERE id = ?",
                (assessment["assessment_id"],),
            ).fetchone()
        self.assertEqual(("processed", "none"), (row["status"], row["severity"]))
        with self.assertRaises(AuthorizationError):
            reopened.get_safety_assessment_source(assessment["assessment_id"])

    def test_pruned_dialogue_is_archived_without_writing_memory(self):
        store = self.server_module.get_identity_store()
        child_id = self.create_memory_child("淘汰归档")
        store.append_hot_context_messages(
            child_id,
            [
                {"role": "user", "content": "我养了一只寄居蟹。"},
                {"role": "assistant", "content": "寄居蟹会换壳，真有意思。"},
            ],
            limit=2,
            turn_id="turn-old",
        )
        pruned = store.append_hot_context_messages(
            child_id,
            [
                {"role": "user", "content": "今天美术课画了它。"},
                {"role": "assistant", "content": "一定画得很棒。"},
            ],
            limit=2,
            turn_id="turn-new",
        )
        self.assertTrue(any("寄居蟹" in m["content"] for m in pruned))

        original_async = self.server_module.process_memory_jobs_async
        self.server_module.process_memory_jobs_async = lambda _store: None
        try:
            self.server_module._async_prune_memories(store, child_id, pruned)
        finally:
            self.server_module.process_memory_jobs_async = original_async

        pending = [
            job
            for job in store.list_pending_memory_jobs(limit=50)
            if job["child_id"] == child_id
        ]
        self.assertEqual(1, len(pending))
        self.assertEqual("prune_archive", pending[0]["job_type"])
        self.assertTrue(
            any(
                "寄居蟹" in message["content"]
                for message in pending[0]["payload"]["pruned_history"]
            )
        )

        def forbidden_post(*_args, **_kwargs):
            raise AssertionError("归档任务不应调用 LLM")

        original_post = self.server_module.requests.post
        self.server_module.requests.post = forbidden_post
        try:
            self.server_module.process_memory_jobs(store, limit=50)
        finally:
            self.server_module.requests.post = original_post

        self.assertEqual(
            [],
            [
                job
                for job in store.list_pending_memory_jobs(limit=50)
                if job["child_id"] == child_id
            ],
        )
        self.assertEqual([], store.recall_agent_memory_items(child_id, query="寄居蟹"))
        self.assertEqual(
            [],
            [
                message
                for message in store.load_hot_context(child_id)
                if "寄居蟹" in message["content"]
            ],
        )

    def test_parent_can_list_edit_and_archive_memory_items(self):
        store = self.server_module.get_identity_store()
        child_id = self.create_memory_child("记忆编辑")
        inserted = store.insert_agent_memory(
            child_id,
            block_key="person",
            content="我正在陪伴记忆编辑：TA 喜欢恐龙。",
            experience_mode="observed",
            salience=4,
        )
        status, _, headers = self.request(
            "POST",
            "/api/identity/parent/login",
            {"parent_password": "parent-pass-123"},
        )
        self.assertEqual(200, status)
        parent_cookie = headers["Set-Cookie"].split(";", 1)[0]

        status, payload, _ = self.request(
            "GET",
            f"/api/identity/memory-items?child_id={child_id}",
            None,
            parent_cookie,
        )
        self.assertEqual(200, status)
        self.assertEqual(1, len(payload["items"]))
        memory_id = payload["items"][0]["memory_id"]
        self.assertEqual(inserted["memory_id"], memory_id)
        self.assertEqual("agent-", payload["items"][0]["agent_id"][:6])

        status, payload, _ = self.request(
            "POST",
            "/api/identity/memory-items/update",
            {
                "memory_id": memory_id,
                "content": "我正在陪伴记忆编辑：TA 喜欢恐龙和化石。",
            },
            parent_cookie,
        )
        self.assertEqual(200, status)
        blocks = {
            block["block_key"]: block["value"]
            for block in store.get_agent_memory_blocks(child_id)
        }
        self.assertIn("恐龙和化石", blocks["person"])

        status, _, _ = self.request(
            "POST",
            "/api/identity/memory-items/archive",
            {"memory_id": memory_id},
            parent_cookie,
        )
        self.assertEqual(200, status)
        status, payload, _ = self.request(
            "GET",
            f"/api/identity/memory-items?child_id={child_id}",
            None,
            parent_cookie,
        )
        self.assertEqual([], payload["items"])
        blocks = {
            block["block_key"]: block["value"]
            for block in store.get_agent_memory_blocks(child_id)
        }
        self.assertNotIn("恐龙", blocks["person"])

    def test_memory_item_edit_requires_parent_and_known_memory(self):
        store = self.server_module.get_identity_store()
        child_id = self.create_memory_child("越权编辑")
        inserted = store.insert_agent_memory(
            child_id,
            block_key="shared_story",
            content="我记得越权编辑今天折了一只纸飞机。",
            experience_mode="shared",
            salience=3,
        )
        status, _, _ = self.request(
            "POST",
            "/api/identity/memory-items/update",
            {"memory_id": inserted["memory_id"], "content": "篡改内容"},
        )
        self.assertIn(status, (401, 403))
        status, _, _ = self.request(
            "GET",
            f"/api/identity/memory-items?child_id={child_id}",
        )
        self.assertIn(status, (401, 403))

        status, _, headers = self.request(
            "POST",
            "/api/identity/parent/login",
            {"parent_password": "parent-pass-123"},
        )
        self.assertEqual(200, status)
        parent_cookie = headers["Set-Cookie"].split(";", 1)[0]
        status, _, _ = self.request(
            "POST",
            "/api/identity/memory-items/archive",
            {"memory_id": "not-a-real-memory"},
            parent_cookie,
        )
        self.assertEqual(403, status)
        # 未授权尝试后记忆保持原样
        memories = store.recall_agent_memory_items(child_id, query="纸飞机")
        self.assertEqual(1, len(memories))
        self.assertIn("纸飞机", memories[0]["content"])

    def test_memory_chat_lets_chengcheng_edit_all_three_memory_blocks(self):
        store = self.server_module.get_identity_store()
        child_id = self.create_memory_child("三块编辑")

        class FakeResponse(SuccessfulFakeResponse):
            def __init__(self, payload):
                self.payload = payload

            def raise_for_status(self):
                return None

            def json(self):
                return self.payload

        def tool_call(call_id, name, arguments):
            return {
                "id": call_id,
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": json.dumps(arguments, ensure_ascii=False),
                },
            }

        insert_response = {
            "choices": [{
                "message": {
                    "content": None,
                    "tool_calls": [
                        tool_call("insert-person", "memory_insert", {
                            "block_key": "person",
                            "content": "我正在陪伴小雨：TA 喜欢猫，被催促时需要多一点时间。",
                            "experience_mode": "observed",
                            "salience": 5,
                        }),
                        tool_call("insert-story", "memory_insert", {
                            "block_key": "shared_story",
                            "content": "我们一起给流浪猫设计了领养海报。",
                            "experience_mode": "created",
                            "salience": 5,
                        }),
                        tool_call("insert-echo", "memory_insert", {
                            "block_key": "inner_echo",
                            "content": "当小雨认真纠正我时，我会感到被信任。",
                            "experience_mode": "self_pattern",
                            "salience": 4,
                        }),
                    ],
                }
            }]
        }
        final_insert = {"choices": [{"message": {"content": "我把这三块都记住了。"}}]}
        insert_payloads = []
        insert_responses = [insert_response, final_insert]
        original_post = self.server_module.requests.post

        def fake_insert_post(*_args, **kwargs):
            insert_payloads.append(json.loads(json.dumps(kwargs["json"], ensure_ascii=False)))
            return FakeResponse(insert_responses.pop(0))

        self.server_module.requests.post = fake_insert_post
        try:
            reply = self.server_module.chat_with_memory(
                self.server_module.SYSTEM,
                [{"role": "user", "content": "橙橙，记住我们今天做的事。"}],
                store,
                child_id,
            )
        finally:
            self.server_module.requests.post = original_post
        self.assertEqual("我把这三块都记住了。", reply)
        self.assertEqual(3, len(reply.memory_events))
        self.assertEqual(
            {"chat"},
            {event["path"] for event in reply.memory_events},
        )
        self.assertEqual(
            {"person", "shared_story", "inner_echo"},
            {event["block_key"] for event in reply.memory_events},
        )
        self.assertEqual(
            1,
            len({event["agent_id"] for event in reply.memory_events}),
        )
        self.assertIn(
            "你只能暂时存在一段时间",
            insert_payloads[0]["messages"][0]["content"],
        )
        self.assertIn(
            "存在的证明",
            insert_payloads[0]["messages"][0]["content"],
        )
        self.assertEqual(
            {"person", "shared_story", "inner_echo"},
            {
                json.loads(call["function"]["arguments"])["block_key"]
                for call in insert_response["choices"][0]["message"]["tool_calls"]
            },
        )

        blocks = {
            block["block_key"]: block["value"]
            for block in store.get_agent_memory_blocks(child_id)
        }
        self.assertIn("喜欢猫", blocks["person"])
        self.assertIn("领养海报", blocks["shared_story"])
        self.assertIn("感到被信任", blocks["inner_echo"])

        edit_payloads = []

        def fake_edit_post(*_args, **kwargs):
            edit_payloads.append(json.loads(json.dumps(kwargs["json"], ensure_ascii=False)))
            call_number = len(edit_payloads)
            if call_number == 1:
                return FakeResponse({
                    "choices": [{
                        "message": {
                            "content": None,
                            "tool_calls": [
                                tool_call("recall-person", "recall_memory_details", {
                                    "query": "喜欢猫",
                                    "block_key": "person",
                                })
                            ],
                        }
                    }]
                })
            if call_number == 2:
                person = store.recall_agent_memory_items(
                    child_id, query="喜欢猫", block_key="person"
                )[0]
                return FakeResponse({
                    "choices": [{
                        "message": {
                            "content": None,
                            "tool_calls": [
                                tool_call("replace-person", "memory_replace", {
                                    "memory_id": person["memory_id"],
                                    "content": "我正在陪伴小雨：TA 喜欢猫，被催促时我先等一等再邀请 TA 继续。",
                                }),
                                tool_call("rethink-story", "memory_rethink_block", {
                                    "block_key": "shared_story",
                                    "value": "- 我们一起完成了流浪猫领养海报，并约定下次继续帮助小动物。",
                                }),
                                tool_call("rethink-echo", "memory_rethink_block", {
                                    "block_key": "inner_echo",
                                    "value": "- 当小雨认真纠正我时，我会感到被信任；我先承认错误，再和 TA 一起修正。",
                                }),
                            ],
                        }
                    }]
                })
            return FakeResponse({"choices": [{"message": {"content": "我把三块都更新好了。"}}]})

        self.server_module.requests.post = fake_edit_post
        try:
            reply = self.server_module.chat_with_memory(
                self.server_module.SYSTEM,
                [{"role": "user", "content": "橙橙，把刚才的记忆修正一下。"}],
                store,
                child_id,
            )
        finally:
            self.server_module.requests.post = original_post
        self.assertEqual("我把三块都更新好了。", reply)
        self.assertEqual(
            ["recall", "replace", "rethink", "rethink"],
            [event["action"] for event in reply.memory_events],
        )
        self.assertTrue(all(event["agent_id"] for event in reply.memory_events))

        blocks = {
            block["block_key"]: block["value"]
            for block in store.get_agent_memory_blocks(child_id)
        }
        self.assertIn("等一等", blocks["person"])
        self.assertEqual(
            "- 我们一起完成了流浪猫领养海报，并约定下次继续帮助小动物。",
            blocks["shared_story"],
        )
        self.assertEqual(
            "- 当小雨认真纠正我时，我会感到被信任；我先承认错误，再和 TA 一起修正。",
            blocks["inner_echo"],
        )

        final_payloads = []

        def fake_final_post(*_args, **kwargs):
            final_payloads.append(json.loads(json.dumps(kwargs["json"], ensure_ascii=False)))
            return FakeResponse({"choices": [{"message": {"content": "我记得更新后的我们。"}}]})

        self.server_module.requests.post = fake_final_post
        try:
            reply = self.server_module.chat_with_memory(
                self.server_module.SYSTEM,
                [{"role": "user", "content": "你现在还记得吗？"}],
                store,
                child_id,
            )
        finally:
            self.server_module.requests.post = original_post
        self.assertEqual("我记得更新后的我们。", reply)
        memory_message = final_payloads[0]["messages"][1]["content"]
        self.assertIn("等一等", memory_message)
        self.assertIn("约定下次继续帮助小动物", memory_message)
        self.assertIn("先承认错误", memory_message)

    def test_post_turn_reflection_stays_chengcheng_and_writes_memory(self):
        store = self.server_module.get_identity_store()
        child_id = self.create_memory_child("自我整理")

        responses = [
            {"choices": [{"message": {"content": "球球这个名字我记住啦。"}}]},
            {"choices": [{"message": {"content": json.dumps({
                "memories": [{
                    "block_key": "person",
                    "content": "我正在陪伴自我整理：TA 家的猫叫球球。",
                    "experience_mode": "observed",
                    "salience": 4,
                    "agent_id": "current",
                }],
                "rethink_blocks": [],
            }, ensure_ascii=False)}}]},
        ]
        payloads = []

        class FakeResponse(SuccessfulFakeResponse):
            def __init__(self, payload):
                self.payload = payload

            def raise_for_status(self):
                return None

            def json(self):
                return self.payload

        def fake_post(*_args, **kwargs):
            payloads.append(json.loads(json.dumps(kwargs["json"], ensure_ascii=False)))
            return FakeResponse(responses.pop(0))

        original_post = self.server_module.requests.post
        self.server_module.requests.post = fake_post
        try:
            reply = self.server_module.chat_with_memory(
                self.server_module.SYSTEM,
                [{"role": "user", "content": "我家猫叫球球。"}],
                store,
                child_id,
            )
        finally:
            self.server_module.requests.post = original_post

        self.assertEqual("球球这个名字我记住啦。", reply)
        self.assertEqual(2, len(payloads))
        reflection_request = payloads[1]
        self.assertIn("你叫橙橙", reflection_request["messages"][0]["content"])
        self.assertIn("记忆存在的根基", reflection_request["messages"][0]["content"])
        self.assertIn("<memory_blocks>", reflection_request["messages"][1]["content"])
        self.assertIn(
            "你就是刚刚陪伴孩子对话的橙橙本人",
            reflection_request["messages"][-1]["content"],
        )
        self.assertEqual(1, len(reply.memory_events))
        event = reply.memory_events[0]
        self.assertEqual("insert", event["action"])
        self.assertEqual("reflection", event["path"])
        self.assertEqual("person", event["block_key"])
        self.assertTrue(event["agent_id"].startswith("agent-"))
        blocks = {
            block["block_key"]: block["value"]
            for block in store.get_agent_memory_blocks(child_id)
        }
        self.assertIn("猫叫球球", blocks["person"])

    def test_reflection_failure_is_retained_and_retried(self):
        store = self.server_module.get_identity_store()
        child_id = self.create_memory_child("整理重试")

        class FakeResponse(SuccessfulFakeResponse):
            def __init__(self, payload):
                self.payload = payload

            def raise_for_status(self):
                return None

            def json(self):
                return self.payload

        calls = {"count": 0}

        def flaky_post(*_args, **kwargs):
            calls["count"] += 1
            if calls["count"] == 1:
                return FakeResponse(
                    {"choices": [{"message": {"content": "我在。"}}]}
                )
            raise ConnectionError("llm offline")

        original_post = self.server_module.requests.post
        self.server_module.requests.post = flaky_post
        try:
            reply = self.server_module.chat_with_memory(
                self.server_module.SYSTEM,
                [{"role": "user", "content": "我今天带回来了小番茄苗。"}],
                store,
                child_id,
            )
        finally:
            self.server_module.requests.post = original_post

        self.assertEqual("我在。", reply)
        self.assertEqual([], reply.memory_events)

        pending = [
            job
            for job in store.list_pending_memory_jobs()
            if job["job_type"] == "reflection" and job["child_id"] == child_id
        ]
        self.assertEqual(1, len(pending))
        self.assertEqual(1, pending[0]["attempts"])
        self.assertIn("小番茄苗", pending[0]["payload"]["source"])

        def recovered_post(*_args, **kwargs):
            return FakeResponse(
                {"choices": [{"message": {"content": json.dumps({
                    "memories": [{
                        "block_key": "shared_story",
                        "content": "我记得整理重试今天带回了小番茄苗，我们一起期待它长大。",
                        "experience_mode": "shared",
                        "salience": 4,
                        "agent_id": "current",
                    }],
                    "rethink_blocks": [],
                }, ensure_ascii=False)}}]}
            )

        self.server_module.requests.post = recovered_post
        try:
            self.server_module.process_memory_jobs(store, limit=50)
        finally:
            self.server_module.requests.post = original_post

        remaining = [
            job
            for job in store.list_pending_memory_jobs(limit=50)
            if job["job_type"] == "reflection" and job["child_id"] == child_id
        ]
        self.assertEqual([], remaining)
        blocks = {
            block["block_key"]: block["value"]
            for block in store.get_agent_memory_blocks(child_id)
        }
        self.assertIn("小番茄苗", blocks["shared_story"])

    def test_pending_reflection_job_is_processed_after_reopen(self):
        store = self.server_module.get_identity_store()
        child_id = self.create_memory_child("重启补跑")
        store.enqueue_memory_job(
            child_id,
            "reflection",
            {"source": "孩子: 我今天学会了系鞋带。\n橙橙: 真了不起，我看见你练习了好久。"},
        )

        class FakeResponse(SuccessfulFakeResponse):
            def raise_for_status(self):
                return None

            def json(self):
                return {"choices": [{"message": {"content": json.dumps({
                    "memories": [{
                        "block_key": "shared_story",
                        "content": "我记得重启补跑今天学会了系鞋带，我为 TA 感到骄傲。",
                        "experience_mode": "shared",
                        "salience": 3,
                        "agent_id": "current",
                    }],
                    "rethink_blocks": [],
                }, ensure_ascii=False)}}]}

        reopened = IdentityStore(
            self.__class__.db_path,
            session_ttl_seconds=120,
            max_failed_attempts=3,
            lockout_seconds=60,
            scrypt_n=2**10,
        )
        original_post = self.server_module.requests.post
        self.server_module.requests.post = lambda *a, **k: FakeResponse()
        try:
            # 模拟重启后的启动兜底：新实例扫描并补跑滞留的 reflection job
            self.server_module.process_memory_jobs(reopened, limit=50)
        finally:
            self.server_module.requests.post = original_post

        self.assertEqual(
            [],
            [
                job
                for job in reopened.list_pending_memory_jobs(limit=50)
                if job["job_type"] == "reflection" and job["child_id"] == child_id
            ],
        )
        blocks = {
            block["block_key"]: block["value"]
            for block in store.get_agent_memory_blocks(child_id)
        }
        self.assertIn("系鞋带", blocks["shared_story"])

    def test_speech_transcription_requires_child_and_returns_ephemeral_text(self):
        status, _, headers = self.request(
            "POST",
            "/api/identity/setup",
            {"parent_password": "parent-pass-123", "display_name": "测试家庭"},
        )
        if status == 409:
            status, _, headers = self.request(
                "POST",
                "/api/identity/parent/login",
                {"parent_password": "parent-pass-123"},
            )
            self.assertEqual(200, status)
        else:
            self.assertEqual(201, status)
        parent_cookie = headers["Set-Cookie"].split(";", 1)[0]
        status, payload, _ = self.request(
            "POST",
            "/api/identity/children",
            {"display_name": "姐姐", "access_code": "111111", "avatar": "🌻"},
            parent_cookie,
        )
        self.assertEqual(201, status)
        child_id = payload["child"]["child_id"]
        status, _, headers = self.request(
            "POST",
            "/api/identity/child/login",
            {"child_id": child_id, "access_code": "111111"},
        )
        self.assertEqual(200, status)
        child_cookie = headers["Set-Cookie"].split(";", 1)[0]

        class FakeTranscriber:
            def __init__(self):
                self.audio = None

            def transcribe(self, audio):
                self.audio = audio
                return "今天想画画"

        fake = FakeTranscriber()
        self.server_module._SPEECH_TRANSCRIBER = fake
        audio = b"browser-audio" * 30
        try:
            status, payload, _ = self.request(
                "POST", "/api/speech/transcribe", raw_body=audio,
                content_type="audio/webm",
            )
            self.assertEqual(401, status)
            self.assertEqual("authentication_required", payload["error"])

            status, payload, _ = self.request(
                "POST", "/api/speech/transcribe", raw_body=audio,
                cookie=parent_cookie, content_type="audio/webm",
            )
            self.assertEqual(403, status)
            self.assertEqual("child_required", payload["error"])

            status, payload, response_headers = self.request(
                "POST", "/api/speech/transcribe", raw_body=audio,
                cookie=child_cookie, content_type="audio/webm",
            )
            self.assertEqual(200, status)
            self.assertEqual("今天想画画", payload["text"])
            self.assertEqual(audio, fake.audio)
            self.assertEqual("no-store", response_headers["Cache-Control"])
            self.assertNotIn("Access-Control-Allow-Origin", response_headers)

            with mock.patch("builtins.print") as print_mock:
                status, payload, response_headers = self.request(
                    "POST", "/api/speech/client-event",
                    {
                        "event": "media_error",
                        "error_name": "NotReadableError",
                        "retry_count": 1,
                        "media_ready": False,
                        "transcript": "这句话绝不能进入日志",
                    },
                    child_cookie,
                )
            self.assertEqual(200, status)
            self.assertTrue(payload["ok"])
            self.assertEqual("no-store", response_headers["Cache-Control"])
            rendered_log = " ".join(
                " ".join(str(arg) for arg in call.args)
                for call in print_mock.call_args_list
            )
            self.assertIn("event=media_error", rendered_log)
            self.assertIn("error=NotReadableError", rendered_log)
            self.assertNotIn("这句话绝不能进入日志", rendered_log)

            status, payload, _ = self.request(
                "POST", "/api/speech/client-event",
                {"event": "transcript", "error_name": "secret"},
                child_cookie,
            )
            self.assertEqual(400, status)
            self.assertEqual("invalid_client_event", payload["error"])
        finally:
            self.server_module._SPEECH_TRANSCRIBER = None

    def test_identity_preflight_and_invalid_json_do_not_enable_wildcard_cors(self):
        status, _, headers = self.request("OPTIONS", "/api/identity/status")
        self.assertEqual(204, status)
        self.assertNotIn("Access-Control-Allow-Origin", headers)

        status, _, headers = self.request("OPTIONS", "/api/speech/synthesize")
        self.assertEqual(204, status)
        self.assertNotIn("Access-Control-Allow-Origin", headers)

        status, payload, headers = self.request(
            "POST", "/api/identity/parent/login", raw_body=b"{"
        )
        self.assertEqual(400, status)
        self.assertEqual("invalid_json", payload["error"])
        self.assertNotIn("Access-Control-Allow-Origin", headers)

        status, payload, headers = self.request(
            "POST", "/api/speech/synthesize", raw_body=b"{"
        )
        self.assertEqual(400, status)
        self.assertEqual("invalid_json", payload["error"])
        self.assertNotIn("Access-Control-Allow-Origin", headers)

    def test_explicit_capability_requests_choose_real_tools_without_prompt_changes(self):
        choose = self.server_module.preferred_chat_tool
        self.assertEqual(
            "generate_image",
            choose([{"role": "user", "content": "橙橙，帮我生成一张老虎的真实图片"}]),
        )
        self.assertEqual(
            "generate_image",
            choose([{"role": "user", "content": "帮我画一张月球机器人"}]),
        )
        self.assertEqual(
            "generate_image",
            choose([{"role": "user", "content": "橙橙，我想看大老虎的图片"}]),
        )
        self.assertEqual(
            "web_search",
            choose([{"role": "user", "content": "搜下拉布布的新闻"}]),
        )
        self.assertEqual(
            "generate_song_audio",
            choose([{"role": "user", "content": "创作一首关于小星星的儿童歌曲"}]),
        )
        self.assertIsNone(
            choose([{"role": "user", "content": "帮我写一首歌的歌词"}])
        )
        self.assertIsNone(
            choose([{
                "role": "user",
                "content": (
                    "这张图片里是什么？\n\n孩子刚刚上传了一张图片，"
                    "图片识别结果如下：一只老虎"
                ),
            }])
        )

    def test_memory_chat_exposes_mmx_web_search_and_carries_sources(self):
        source = {
            "title": "今天的太空新闻",
            "link": "https://example.com/space",
            "snippet": "这是搜索结果摘要。",
            "date": "2026-08-11 20:00:00",
        }

        class FakeSearchClient:
            def __init__(self):
                self.queries = []

            def search(self, query):
                self.queries.append(query)
                return {"query": query, "results": [source]}

        tool_responses = [
            {
                "choices": [{
                    "message": {
                        "content": None,
                        "tool_calls": [{
                            "id": "call-search",
                            "type": "function",
                            "function": {
                                "name": "web_search",
                                "arguments": json.dumps({"query": "今天的太空新闻"}),
                            },
                        }],
                    }
                }]
            },
            {"choices": [{"message": {"content": "我找到一条新的太空消息。"}}]},
        ]
        request_payloads = []

        class FakeResponse(SuccessfulFakeResponse):
            def __init__(self, payload):
                self.payload = payload

            def raise_for_status(self):
                return None

            def json(self):
                return self.payload

        def fake_post(*_args, **kwargs):
            request_payloads.append(
                json.loads(json.dumps(kwargs["json"], ensure_ascii=False))
            )
            return FakeResponse(tool_responses.pop(0))

        fake_search = FakeSearchClient()
        original_post = self.server_module.requests.post
        original_search_client = self.server_module._MMX_SEARCH_CLIENT
        self.server_module.requests.post = fake_post
        self.server_module._MMX_SEARCH_CLIENT = fake_search
        child_id = self.create_memory_child("搜索记忆")
        try:
            reply = self.server_module.chat_with_memory(
                self.server_module.SYSTEM,
                [{"role": "user", "content": "今天太空有什么新鲜事？"}],
                self.server_module.get_identity_store(),
                child_id,
            )
        finally:
            self.server_module.requests.post = original_post
            self.server_module._MMX_SEARCH_CLIENT = original_search_client

        self.assertEqual("我找到一条新的太空消息。", reply)
        self.assertEqual([source], reply.sources)
        system_contents = [
            message["content"]
            for message in request_payloads[0]["messages"]
            if message["role"] == "system"
        ]
        self.assertIn(
            "搜索是在今天执行，不代表搜到的内容发生在今天",
            "\n".join(system_contents),
        )
        self.assertIn("<memory_blocks>", "\n".join(system_contents))
        self.assertEqual(["今天的太空新闻"], fake_search.queries)
        self.assertIn(
            "web_search",
            [tool["function"]["name"] for tool in request_payloads[0]["tools"]],
        )
        tool_message = request_payloads[1]["messages"][-1]
        self.assertEqual("tool", tool_message["role"])
        self.assertEqual("web_search", tool_message["name"])
        self.assertIn("今天的太空新闻", tool_message["content"])
        self.assertIn("https://example.com/space", tool_message["content"])

    def test_memory_chat_starts_background_image_job_and_carries_media(self):
        job = {
            "job_id": "I" * 24,
            "kind": "image",
            "status": "queued",
            "created_at": "2026-08-11T14:00:00+00:00",
            "updated_at": "2026-08-11T14:00:00+00:00",
        }

        class FakeMediaManager:
            def __init__(self):
                self.calls = []

            def create_image_job(self, child_id, prompt, aspect_ratio):
                self.calls.append((child_id, prompt, aspect_ratio))
                return dict(job)

        responses = [
            {
                "choices": [{"message": {
                    "content": None,
                    "tool_calls": [{
                        "id": "call-image",
                        "type": "function",
                        "function": {
                            "name": "generate_image",
                            "arguments": json.dumps({
                                "prompt": "一只橙色机器人在月球画画",
                                "aspect_ratio": "16:9",
                            }, ensure_ascii=False),
                        },
                    }],
                }}]
            },
            {"choices": [{"message": {"content": "好呀，我正在画！"}}]},
        ]
        payloads = []

        class FakeResponse(SuccessfulFakeResponse):
            def __init__(self, payload):
                self.payload = payload

            def raise_for_status(self):
                return None

            def json(self):
                return self.payload

        def fake_post(*_args, **kwargs):
            payloads.append(json.loads(json.dumps(kwargs["json"], ensure_ascii=False)))
            return FakeResponse(responses.pop(0))

        manager = FakeMediaManager()
        original_post = self.server_module.requests.post
        original_manager = self.server_module._MEDIA_JOB_MANAGER
        self.server_module.requests.post = fake_post
        self.server_module._MEDIA_JOB_MANAGER = manager
        child_id = self.create_memory_child("图片记忆")
        try:
            reply = self.server_module.chat_with_memory(
                self.server_module.SYSTEM,
                [{"role": "user", "content": "帮我画一张月球机器人"}],
                self.server_module.get_identity_store(),
                child_id,
            )
        finally:
            self.server_module.requests.post = original_post
            self.server_module._MEDIA_JOB_MANAGER = original_manager

        self.assertEqual("好呀，我正在画！", reply)
        self.assertEqual([job], reply.media)
        self.assertEqual(
            [(child_id, "一只橙色机器人在月球画画", "16:9")],
            manager.calls,
        )
        self.assertEqual(
            {"type": "function", "function": {"name": "generate_image"}},
            payloads[0]["tool_choice"],
        )
        self.assertEqual("auto", payloads[1]["tool_choice"])
        self.assertIn(
            "generate_image",
            [tool["function"]["name"] for tool in payloads[0]["tools"]],
        )
        tool_message = payloads[1]["messages"][-1]
        self.assertEqual("tool", tool_message["role"])
        self.assertIn(job["job_id"], tool_message["content"])

    def test_memory_chat_exposes_playable_song_audio_tool_and_carries_job(self):
        job = {
            "job_id": "S" * 24,
            "kind": "song",
            "status": "queued",
            "created_at": "2026-08-11T15:00:00+00:00",
            "updated_at": "2026-08-11T15:00:00+00:00",
        }

        class FakeMediaManager:
            def __init__(self):
                self.calls = []

            def create_song_job(self, child_id, prompt, lyrics, title, vocals):
                self.calls.append((child_id, prompt, lyrics, title, vocals))
                return dict(job)

        responses = [
            {
                "choices": [{"message": {
                    "content": None,
                    "tool_calls": [{
                        "id": "call-song-audio",
                        "type": "function",
                        "function": {
                            "name": "generate_song_audio",
                            "arguments": json.dumps({
                                "prompt": "欢快温暖的儿童歌曲，女声，轻快木琴伴奏",
                                "lyrics": "小星星眨呀眨，陪我一起出发",
                                "vocals": "清澈活泼的年轻女声，中文吐字清楚",
                                "title": "星星出发啦",
                            }, ensure_ascii=False),
                        },
                    }],
                }}]
            },
            {"choices": [{"message": {"content": "好呀，歌曲正在制作！"}}]},
        ]
        payloads = []

        class FakeResponse(SuccessfulFakeResponse):
            def __init__(self, payload):
                self.payload = payload

            def raise_for_status(self):
                return None

            def json(self):
                return self.payload

        def fake_post(*_args, **kwargs):
            payloads.append(json.loads(json.dumps(kwargs["json"], ensure_ascii=False)))
            return FakeResponse(responses.pop(0))

        manager = FakeMediaManager()
        original_post = self.server_module.requests.post
        original_manager = self.server_module._MEDIA_JOB_MANAGER
        self.server_module.requests.post = fake_post
        self.server_module._MEDIA_JOB_MANAGER = manager
        child_id = self.create_memory_child("歌曲记忆")
        try:
            reply = self.server_module.chat_with_memory(
                self.server_module.SYSTEM,
                [{"role": "user", "content": "创作一首关于小星星的儿童歌曲"}],
                self.server_module.get_identity_store(),
                child_id,
            )
        finally:
            self.server_module.requests.post = original_post
            self.server_module._MEDIA_JOB_MANAGER = original_manager

        self.assertEqual("好呀，歌曲正在制作！", reply)
        self.assertEqual([job], reply.media)
        self.assertEqual(
            [(
                child_id,
                "欢快温暖的儿童歌曲，女声，轻快木琴伴奏",
                "小星星眨呀眨，陪我一起出发",
                "星星出发啦",
                "清澈活泼的年轻女声，中文吐字清楚",
            )],
            manager.calls,
        )
        self.assertEqual(
            {"type": "function", "function": {"name": "generate_song_audio"}},
            payloads[0]["tool_choice"],
        )
        self.assertEqual("auto", payloads[1]["tool_choice"])
        song_tool = next(
            tool["function"] for tool in payloads[0]["tools"]
            if tool["function"]["name"] == "generate_song_audio"
        )
        self.assertIn("完整原创歌曲音频", song_tool["description"])
        self.assertIn("而不是只返回文字歌词", song_tool["description"])
        self.assertIn("自行创作", song_tool["description"])
        self.assertIn(
            "将被实际演唱",
            song_tool["parameters"]["properties"]["lyrics"]["description"],
        )
        self.assertIn("vocals", song_tool["parameters"]["required"])
        self.assertIn(
            "由橙橙为这首歌选择",
            song_tool["parameters"]["properties"]["vocals"]["description"],
        )
        tool_message = payloads[1]["messages"][-1]
        self.assertEqual("generate_song_audio", tool_message["name"])
        self.assertIn(job["job_id"], tool_message["content"])

    def test_unauthenticated_chat_keeps_legacy_request_history(self):
        captured_histories = []
        original_llm = self.server_module.llm

        def fake_llm(_system, history, max_tokens=240):
            captured_histories.append(list(history))
            return "legacy-reply"

        self.server_module.llm = fake_llm
        try:
            status, payload, _ = self.request(
                "POST",
                "/chat",
                {
                    "message": "current-message",
                    "image_description": "图片里有一颗蓝色星球",
                    "history": [{"role": "user", "content": "legacy-history"}],
                },
            )
        finally:
            self.server_module.llm = original_llm

        self.assertEqual(200, status)
        self.assertEqual("legacy-reply", payload["reply"])
        actual_history = captured_histories[-1]
        self.assertEqual("legacy-history", actual_history[0]["content"])
        self.assertRegex(actual_history[1]["content"], MESSAGE_TIME_TAG_RE)
        self.assertEqual(
            [
                {"role": "user", "content": "legacy-history"},
                {"role": "user", "content": "current-message\n\n孩子刚刚上传了一张图片，图片识别结果如下：\n图片里有一颗蓝色星球"},
            ],
            strip_message_time_tags(actual_history),
        )

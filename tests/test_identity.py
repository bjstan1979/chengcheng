import base64
import datetime
import http.client
import importlib
import json
import os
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
    SCHEMA_VERSION,
    ValidationError,
)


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

    def test_version_one_database_migrates_without_losing_identity_rows(self):
        _, parent = self._parent()
        child = self.store.create_child(
            parent, display_name="保留档案", access_code="123456"
        )
        with sqlite3.connect(self.db_path) as conn:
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
            conn.execute("DROP TABLE memory_embeddings")
            conn.execute("DROP INDEX idx_long_term_memory_child_status")
            conn.execute("DROP TABLE long_term_memories")
            conn.execute("DELETE FROM schema_migrations WHERE version IN (3, 4, 5, 6, 7)")

        migrated = IdentityStore(self.db_path, scrypt_n=2**10)
        self.assertEqual(SCHEMA_VERSION, migrated.schema_version())
        self.assertEqual(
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
        self.assertEqual(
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
        self.assertEqual("user-2", first_history[0]["content"])
        self.assertEqual("assistant-11", first_history[-1]["content"])
        self.assertEqual(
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
        self.assertEqual(trace, self.store.load_hot_context(child["child_id"]))

        reopened = IdentityStore(self.db_path, scrypt_n=2**10)
        self.assertEqual(trace, reopened.load_hot_context(child["child_id"]))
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
        self.assertEqual(trace, self.store.load_hot_context(child["child_id"], limit=5))

        self.store.append_hot_context_turn(
            child["child_id"], "下一问", "下一答", limit=5
        )
        self.assertEqual(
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

    def test_current_time_context_is_dynamic_and_llm_receives_it_separately(self):
        fixed = datetime.datetime(2026, 8, 11, 23, 45)
        context = self.server_module.current_time_context(fixed)
        self.assertIn("当前日期是 2026年08月11日", context)
        self.assertIn("当前时间是 23:45", context)
        self.assertIn("搜索是在今天执行，不代表搜到的内容发生在今天", context)
        self.assertIn("来源日期不明确时", context)

        captured = {}

        class FakeResponse:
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

    def test_identity_api_binds_child_to_cookie_and_rejects_forged_role(self):
        status, payload, headers = self.request(
            "POST",
            "/api/identity/setup",
            {"parent_password": "parent-pass-123", "display_name": "测试家庭"},
        )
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

        def fake_memory_chat(_system, history, _store, _child_id, max_tokens=240):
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
            self.assertEqual(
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
            self.assertEqual(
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
            self.assertEqual(
                [{"role": "user", "content": "second-child-message"}],
                captured_histories[-1],
            )
        finally:
            self.server_module.chat_with_memory = original_memory_chat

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
                                        "name": "recall_memories",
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

        class FakeResponse:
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
        self.assertEqual("recall_memories", tool_reply.trace_messages[2]["name"])
        self.assertEqual("auto", request_payloads[0]["tool_choice"])
        self.assertIn(
            "涉及孩子生活、人际关系、自我成长的重要事件，应主动记录为普通重要记忆",
            request_payloads[0]["messages"][0]["content"],
        )
        self.assertIn(
            "不能把纠正后的事实另存成第二条记忆",
            request_payloads[0]["messages"][0]["content"],
        )
        update_tool = next(
            tool["function"]
            for tool in request_payloads[0]["tools"]
            if tool["function"]["name"] == "update_important_memory"
        )
        self.assertIn("摘要只写当前有效事实", update_tool["description"])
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

        class FakeResponse:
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
        try:
            reply = self.server_module.chat_with_memory(
                self.server_module.SYSTEM,
                [{"role": "user", "content": "今天太空有什么新鲜事？"}],
                self.server_module.get_identity_store(),
                "child-search-test",
            )
        finally:
            self.server_module.requests.post = original_post
            self.server_module._MMX_SEARCH_CLIENT = original_search_client

        self.assertEqual("我找到一条新的太空消息。", reply)
        self.assertEqual([source], reply.sources)
        self.assertEqual("system", request_payloads[0]["messages"][1]["role"])
        self.assertIn(
            "搜索是在今天执行，不代表搜到的内容发生在今天",
            request_payloads[0]["messages"][1]["content"],
        )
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

        class FakeResponse:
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
        try:
            reply = self.server_module.chat_with_memory(
                self.server_module.SYSTEM,
                [{"role": "user", "content": "帮我画一张月球机器人"}],
                self.server_module.get_identity_store(),
                "child-image-test",
            )
        finally:
            self.server_module.requests.post = original_post
            self.server_module._MEDIA_JOB_MANAGER = original_manager

        self.assertEqual("好呀，我正在画！", reply)
        self.assertEqual([job], reply.media)
        self.assertEqual(
            [("child-image-test", "一只橙色机器人在月球画画", "16:9")],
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

        class FakeResponse:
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
        try:
            reply = self.server_module.chat_with_memory(
                self.server_module.SYSTEM,
                [{"role": "user", "content": "创作一首关于小星星的儿童歌曲"}],
                self.server_module.get_identity_store(),
                "child-song-test",
            )
        finally:
            self.server_module.requests.post = original_post
            self.server_module._MEDIA_JOB_MANAGER = original_manager

        self.assertEqual("好呀，歌曲正在制作！", reply)
        self.assertEqual([job], reply.media)
        self.assertEqual(
            [(
                "child-song-test",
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
        self.assertEqual(
            [
                {"role": "user", "content": "legacy-history"},
                {"role": "user", "content": "current-message\n\n孩子刚刚上传了一张图片，图片识别结果如下：\n图片里有一颗蓝色星球"},
            ],
            captured_histories[-1],
        )

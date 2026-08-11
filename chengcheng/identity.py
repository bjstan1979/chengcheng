"""Local household identity, authenticated sessions, and child hot context."""

from __future__ import annotations

import hashlib
import json
import hmac
import os
import re
import secrets
import struct
import sqlite3
import time
import uuid
from dataclasses import dataclass
from pathlib import Path


SCHEMA_VERSION = 7
MAX_AVATAR_IMAGE_BYTES = 500 * 1024
AVATAR_IMAGE_MIME_TYPES = (
    "image/jpeg",
    "image/png",
    "image/webp",
    "image/gif",
)
_CHILD_CODE_RE = re.compile(r"^[0-9]{4,12}$")
NORMAL_MEMORY_CATEGORIES = (
    "preference",
    "relationship",
    "important_event",
    "strength",
    "support_preference",
)
SAFETY_RISK_CATEGORIES = (
    "self_harm",
    "bullying",
    "sexual_harm",
    "physical_abuse",
    "emotional_abuse",
    "neglect",
    "online_grooming",
    "fraud",
    "harmful_content",
    "domestic_violence",
    "family_instability",
    "other_safety",
)
SAFETY_SUPPORT_STRATEGIES = (
    "empathize_and_encourage_trusted_adult",
    "urgent_trusted_adult_and_emergency_help",
    "reassure_not_child_fault_and_seek_safe_adult",
    "stop_contact_and_tell_parent",
    "nonjudgmental_disclosure_to_parent",
)
MEMORY_SEARCH_ALIASES = {
    "self_harm": "自伤 自杀 不想活",
    "bullying": "霸凌 欺凌 欺负 排挤",
    "sexual_harm": "性伤害 性骚扰 性侵",
    "physical_abuse": "身体虐待 家暴 体罚",
    "emotional_abuse": "情感虐待 心理虐待 贬低",
    "neglect": "忽视 无人照顾",
    "online_grooming": "网络诱骗 陌生人 照片 见面",
    "fraud": "诈骗 骗钱 充值 支付密码",
    "harmful_content": "不良内容 暴力 色情 恐怖",
    "domestic_violence": "家庭暴力 家人打架",
    "family_instability": "家庭不稳定 成瘾 精神问题",
    "other_safety": "其他安全风险",
    "empathize_and_encourage_trusted_adult": "共情 鼓励 告诉 信任 大人",
    "urgent_trusted_adult_and_emergency_help": "立即 求助 大人 紧急 热线",
    "reassure_not_child_fault_and_seek_safe_adult": "不是孩子的错 安全 大人",
    "stop_contact_and_tell_parent": "停止联系 告诉父母",
    "nonjudgmental_disclosure_to_parent": "不指责 告诉父母",
}


class IdentityError(Exception):
    """Base error for identity operations."""


class AlreadyInitializedError(IdentityError):
    pass


class NotInitializedError(IdentityError):
    pass


class ValidationError(IdentityError):
    pass


class AuthenticationError(IdentityError):
    pass


class AuthorizationError(IdentityError):
    pass


class LockedError(AuthenticationError):
    def __init__(self, retry_after: int):
        self.retry_after = max(1, int(retry_after))
        super().__init__("too many failed attempts")


@dataclass(frozen=True)
class AuthenticatedIdentity:
    role: str
    household_id: str
    child_id: str | None
    display_name: str | None
    onboarding_acknowledged: bool
    expires_at: int

    def as_dict(self) -> dict:
        return {
            "role": self.role,
            "household_id": self.household_id,
            "child_id": self.child_id,
            "display_name": self.display_name,
            "onboarding_acknowledged": self.onboarding_acknowledged,
            "expires_at": self.expires_at,
        }


class IdentityStore:
    """SQLite-backed identity and hot-context store; raw session tokens stay out."""

    def __init__(
        self,
        database_path: str | Path,
        *,
        session_ttl_seconds: int = 1800,
        max_failed_attempts: int = 5,
        lockout_seconds: int = 300,
        scrypt_n: int = 2**14,
    ):
        self.database_path = Path(database_path).expanduser().resolve()
        self.session_ttl_seconds = max(60, int(session_ttl_seconds))
        self.max_failed_attempts = max(2, int(max_failed_attempts))
        self.lockout_seconds = max(10, int(lockout_seconds))
        self.scrypt_n = int(scrypt_n)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self._migrate()

    def _secure_database_files(self) -> None:
        for suffix in ("", "-wal", "-shm"):
            path = Path(f"{self.database_path}{suffix}")
            if path.exists():
                os.chmod(path, 0o600)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.database_path, timeout=10)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA busy_timeout = 10000")
        conn.execute("PRAGMA schema_version").fetchone()
        self._secure_database_files()
        return conn

    def _migrate(self) -> None:
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode = WAL")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS schema_migrations (
                    version INTEGER PRIMARY KEY,
                    applied_at INTEGER NOT NULL
                )
                """
            )
            row = conn.execute("SELECT MAX(version) AS version FROM schema_migrations").fetchone()
            version = int(row["version"] or 0)
            if version > SCHEMA_VERSION:
                raise RuntimeError(
                    f"identity database schema {version} is newer than supported {SCHEMA_VERSION}"
                )

            if version < 1:
                conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS households (
                        id TEXT PRIMARY KEY,
                        display_name TEXT NOT NULL,
                        parent_password_hash BLOB NOT NULL,
                        parent_password_salt BLOB NOT NULL,
                        failed_attempts INTEGER NOT NULL DEFAULT 0,
                        locked_until INTEGER,
                        created_at INTEGER NOT NULL,
                        updated_at INTEGER NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS child_profiles (
                        id TEXT PRIMARY KEY,
                        household_id TEXT NOT NULL REFERENCES households(id) ON DELETE CASCADE,
                        display_name TEXT NOT NULL,
                        avatar TEXT NOT NULL DEFAULT '',
                        access_code_hash BLOB NOT NULL,
                        access_code_salt BLOB NOT NULL,
                        failed_attempts INTEGER NOT NULL DEFAULT 0,
                        locked_until INTEGER,
                        active INTEGER NOT NULL DEFAULT 1 CHECK(active IN (0, 1)),
                        created_at INTEGER NOT NULL,
                        updated_at INTEGER NOT NULL
                    );

                    CREATE INDEX IF NOT EXISTS idx_child_profiles_household
                        ON child_profiles(household_id, active, created_at);

                    CREATE TABLE IF NOT EXISTS auth_sessions (
                        token_hash TEXT PRIMARY KEY,
                        household_id TEXT NOT NULL REFERENCES households(id) ON DELETE CASCADE,
                        child_id TEXT REFERENCES child_profiles(id) ON DELETE CASCADE,
                        role TEXT NOT NULL CHECK(role IN ('parent', 'child')),
                        created_at INTEGER NOT NULL,
                        last_seen_at INTEGER NOT NULL,
                        expires_at INTEGER NOT NULL,
                        CHECK(
                            (role = 'parent' AND child_id IS NULL)
                            OR (role = 'child' AND child_id IS NOT NULL)
                        )
                    );

                    CREATE INDEX IF NOT EXISTS idx_auth_sessions_expiry
                        ON auth_sessions(expires_at);
                    """
                )
                conn.execute(
                    "INSERT INTO schema_migrations(version, applied_at) VALUES(?, ?)",
                    (1, int(time.time())),
                )
                version = 1

            if version < 2:
                conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS hot_context_messages (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        child_id TEXT NOT NULL REFERENCES child_profiles(id) ON DELETE CASCADE,
                        role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
                        content TEXT NOT NULL,
                        created_at INTEGER NOT NULL
                    );

                    CREATE INDEX IF NOT EXISTS idx_hot_context_child_message
                        ON hot_context_messages(child_id, id);
                    """
                )
                conn.execute(
                    "INSERT INTO schema_migrations(version, applied_at) VALUES(?, ?)",
                    (2, int(time.time())),
                )
                version = 2

            if version < 3:
                conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS long_term_memories (
                        id TEXT PRIMARY KEY,
                        child_id TEXT NOT NULL REFERENCES child_profiles(id) ON DELETE CASCADE,
                        memory_type TEXT NOT NULL CHECK(memory_type IN ('normal', 'safety')),
                        category TEXT NOT NULL,
                        summary TEXT,
                        support_strategy TEXT,
                        fingerprint TEXT NOT NULL,
                        status TEXT NOT NULL DEFAULT 'active'
                            CHECK(status IN ('active', 'archived')),
                        created_at INTEGER NOT NULL,
                        updated_at INTEGER NOT NULL,
                        archived_at INTEGER,
                        CHECK(
                            (memory_type = 'normal' AND summary IS NOT NULL
                                AND support_strategy IS NULL)
                            OR
                            (memory_type = 'safety' AND summary IS NULL
                                AND support_strategy IS NOT NULL)
                        ),
                        UNIQUE(child_id, fingerprint)
                    );

                    CREATE INDEX IF NOT EXISTS idx_long_term_memory_child_status
                        ON long_term_memories(child_id, status, updated_at DESC);
                    """
                )
                conn.execute(
                    "INSERT INTO schema_migrations(version, applied_at) VALUES(?, ?)",
                    (3, int(time.time())),
                )
                version = 3

            if version < 4:
                child_columns = {
                    row["name"]
                    for row in conn.execute("PRAGMA table_info(child_profiles)").fetchall()
                }
                if "onboarding_acknowledged_at" not in child_columns:
                    conn.execute(
                        "ALTER TABLE child_profiles ADD COLUMN onboarding_acknowledged_at INTEGER"
                    )
                conn.execute(
                    "INSERT INTO schema_migrations(version, applied_at) VALUES(?, ?)",
                    (4, int(time.time())),
                )
                version = 4

            if version < 5:
                child_columns = {
                    row["name"]
                    for row in conn.execute("PRAGMA table_info(child_profiles)").fetchall()
                }
                if "avatar_image" not in child_columns:
                    conn.execute("ALTER TABLE child_profiles ADD COLUMN avatar_image BLOB")
                if "avatar_image_mime" not in child_columns:
                    conn.execute("ALTER TABLE child_profiles ADD COLUMN avatar_image_mime TEXT")
                conn.execute(
                    "INSERT INTO schema_migrations(version, applied_at) VALUES(?, ?)",
                    (5, int(time.time())),
                )
                version = 5

            if version < 6:
                # 长期记忆的语义向量表（用于关键词召回不足时的向量兜底）
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS memory_embeddings (
                        memory_id TEXT PRIMARY KEY REFERENCES long_term_memories(id) ON DELETE CASCADE,
                        child_id TEXT NOT NULL,
                        embedding BLOB NOT NULL,
                        dim INTEGER NOT NULL,
                        updated_at INTEGER NOT NULL
                    );
                    """
                )
                conn.execute(
                    "INSERT INTO schema_migrations(version, applied_at) VALUES(?, ?)",
                    (6, int(time.time())),
                )
                version = 6

            if version < 7:
                hot_columns = {
                    row["name"]
                    for row in conn.execute(
                        "PRAGMA table_info(hot_context_messages)"
                    ).fetchall()
                }
                if {"message_json", "turn_id"}.issubset(hot_columns):
                    # Supports reopening a database whose v7 table was already
                    # created but whose migration marker was not committed.
                    conn.execute(
                        """
                        CREATE INDEX IF NOT EXISTS idx_hot_context_child_message
                            ON hot_context_messages(child_id, id)
                        """
                    )
                    conn.execute(
                        """
                        CREATE INDEX IF NOT EXISTS idx_hot_context_child_turn
                            ON hot_context_messages(child_id, turn_id, id)
                        """
                    )
                else:
                    legacy_rows = conn.execute(
                        """
                        SELECT id, child_id, role, content, created_at
                        FROM hot_context_messages
                        ORDER BY child_id, id
                        """
                    ).fetchall()
                    migrated_rows = []
                    current_child = None
                    current_turn_id = None
                    for legacy in legacy_rows:
                        child_id = legacy["child_id"]
                        role = legacy["role"]
                        if child_id != current_child or role == "user" or current_turn_id is None:
                            current_child = child_id
                            current_turn_id = f"legacy-{child_id}-{legacy['id']}"
                        message = {"role": role, "content": legacy["content"]}
                        migrated_rows.append(
                            (
                                legacy["id"],
                                child_id,
                                role,
                                legacy["content"],
                                json.dumps(message, ensure_ascii=False, separators=(",", ":")),
                                current_turn_id,
                                legacy["created_at"],
                            )
                        )

                    conn.execute("DROP INDEX IF EXISTS idx_hot_context_child_message")
                    conn.execute(
                        "ALTER TABLE hot_context_messages RENAME TO hot_context_messages_v6"
                    )
                    conn.execute(
                        """
                        CREATE TABLE hot_context_messages (
                            id INTEGER PRIMARY KEY AUTOINCREMENT,
                            child_id TEXT NOT NULL
                                REFERENCES child_profiles(id) ON DELETE CASCADE,
                            role TEXT NOT NULL
                                CHECK(role IN ('user', 'assistant', 'tool')),
                            content TEXT NOT NULL DEFAULT '',
                            message_json TEXT NOT NULL,
                            turn_id TEXT NOT NULL,
                            created_at INTEGER NOT NULL
                        )
                        """
                    )
                    if migrated_rows:
                        conn.executemany(
                            """
                            INSERT INTO hot_context_messages(
                                id, child_id, role, content, message_json, turn_id, created_at
                            ) VALUES(?, ?, ?, ?, ?, ?, ?)
                            """,
                            migrated_rows,
                        )
                    conn.execute("DROP TABLE hot_context_messages_v6")
                    conn.execute(
                        """
                        CREATE INDEX idx_hot_context_child_message
                            ON hot_context_messages(child_id, id)
                        """
                    )
                    conn.execute(
                        """
                        CREATE INDEX idx_hot_context_child_turn
                            ON hot_context_messages(child_id, turn_id, id)
                        """
                    )
                conn.execute(
                    "INSERT INTO schema_migrations(version, applied_at) VALUES(?, ?)",
                    (7, int(time.time())),
                )
        self._secure_database_files()

    @staticmethod
    def _clean_text(value, *, field: str, minimum: int, maximum: int) -> str:
        text = str(value or "").strip()
        if not minimum <= len(text) <= maximum:
            raise ValidationError(f"{field} must be {minimum}-{maximum} characters")
        if any(ord(char) < 32 for char in text):
            raise ValidationError(f"{field} contains control characters")
        return text

    def _hash_secret(self, secret: str, salt: bytes) -> bytes:
        return hashlib.scrypt(
            secret.encode("utf-8"),
            salt=salt,
            n=self.scrypt_n,
            r=8,
            p=1,
            dklen=32,
        )

    def _new_secret_hash(self, secret: str) -> tuple[bytes, bytes]:
        salt = secrets.token_bytes(16)
        return self._hash_secret(secret, salt), salt

    def _matches_secret(self, secret: str, expected: bytes, salt: bytes) -> bool:
        candidate = self._hash_secret(secret, salt)
        return hmac.compare_digest(candidate, bytes(expected))

    @staticmethod
    def _token_hash(raw_token: str) -> str:
        return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()

    def is_initialized(self) -> bool:
        with self._connect() as conn:
            row = conn.execute("SELECT 1 FROM households LIMIT 1").fetchone()
        return row is not None

    def setup_household(
        self, parent_password: str, *, display_name: str = "我的家庭"
    ) -> tuple[dict, str]:
        password = str(parent_password or "")
        if not 8 <= len(password) <= 128:
            raise ValidationError("parent password must be 8-128 characters")
        name = self._clean_text(
            display_name, field="household display name", minimum=1, maximum=50
        )
        password_hash, salt = self._new_secret_hash(password)
        household_id = str(uuid.uuid4())
        now = int(time.time())

        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            if conn.execute("SELECT 1 FROM households LIMIT 1").fetchone():
                raise AlreadyInitializedError("household is already initialized")
            conn.execute(
                """
                INSERT INTO households(
                    id, display_name, parent_password_hash, parent_password_salt,
                    created_at, updated_at
                ) VALUES(?, ?, ?, ?, ?, ?)
                """,
                (household_id, name, password_hash, salt, now, now),
            )
            raw_token = self._create_session(conn, household_id, "parent", None, now)
        return {"household_id": household_id, "display_name": name}, raw_token

    def _only_household(self, conn: sqlite3.Connection) -> sqlite3.Row:
        row = conn.execute("SELECT * FROM households ORDER BY created_at LIMIT 1").fetchone()
        if row is None:
            raise NotInitializedError("household has not been initialized")
        return row

    def _create_session(
        self,
        conn: sqlite3.Connection,
        household_id: str,
        role: str,
        child_id: str | None,
        now: int | None = None,
    ) -> str:
        now = int(time.time()) if now is None else now
        raw_token = secrets.token_urlsafe(32)
        conn.execute(
            """
            INSERT INTO auth_sessions(
                token_hash, household_id, child_id, role,
                created_at, last_seen_at, expires_at
            ) VALUES(?, ?, ?, ?, ?, ?, ?)
            """,
            (
                self._token_hash(raw_token),
                household_id,
                child_id,
                role,
                now,
                now,
                now + self.session_ttl_seconds,
            ),
        )
        return raw_token

    def _verify_with_lockout(
        self,
        conn: sqlite3.Connection,
        *,
        table: str,
        row: sqlite3.Row,
        supplied: str,
        hash_column: str,
        salt_column: str,
        now: int,
    ) -> None:
        locked_until = int(row["locked_until"] or 0)
        if locked_until > now:
            raise LockedError(locked_until - now)

        failed_attempts = 0 if locked_until else int(row["failed_attempts"] or 0)
        if self._matches_secret(supplied, row[hash_column], row[salt_column]):
            conn.execute(
                f"UPDATE {table} SET failed_attempts = 0, locked_until = NULL, updated_at = ? WHERE id = ?",
                (now, row["id"]),
            )
            return

        failed_attempts += 1
        next_lock = now + self.lockout_seconds if failed_attempts >= self.max_failed_attempts else None
        conn.execute(
            f"UPDATE {table} SET failed_attempts = ?, locked_until = ?, updated_at = ? WHERE id = ?",
            (failed_attempts, next_lock, now, row["id"]),
        )
        # Authentication failures are raised to callers, so persist the counter first.
        conn.commit()
        raise AuthenticationError("invalid credentials")

    def login_parent(self, parent_password: str) -> str:
        now = int(time.time())
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            household = self._only_household(conn)
            self._verify_with_lockout(
                conn,
                table="households",
                row=household,
                supplied=str(parent_password or ""),
                hash_column="parent_password_hash",
                salt_column="parent_password_salt",
                now=now,
            )
            return self._create_session(conn, household["id"], "parent", None, now)

    def create_child(
        self,
        parent_identity: AuthenticatedIdentity,
        *,
        display_name: str,
        access_code: str,
        avatar: str = "",
        avatar_image: bytes | None = None,
        avatar_image_mime: str | None = None,
    ) -> dict:
        if parent_identity.role != "parent":
            raise AuthorizationError("parent authentication is required")
        name = self._clean_text(display_name, field="child display name", minimum=1, maximum=24)
        avatar_value = self._clean_text(avatar or "🙂", field="avatar", minimum=1, maximum=16)
        image_value, image_mime = self._validate_avatar_image(
            avatar_image, avatar_image_mime
        )
        code = str(access_code or "")
        if not _CHILD_CODE_RE.fullmatch(code):
            raise ValidationError("child access code must contain 4-12 digits")
        code_hash, salt = self._new_secret_hash(code)
        child_id = str(uuid.uuid4())
        now = int(time.time())
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO child_profiles(
                    id, household_id, display_name, avatar,
                    access_code_hash, access_code_salt, avatar_image,
                    avatar_image_mime, created_at, updated_at
                ) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    child_id,
                    parent_identity.household_id,
                    name,
                    avatar_value,
                    code_hash,
                    salt,
                    image_value,
                    image_mime,
                    now,
                    now,
                ),
            )
        return {
            "child_id": child_id,
            "display_name": name,
            "avatar": avatar_value,
            "has_avatar_image": image_value is not None,
            "active": True,
        }

    @staticmethod
    def _validate_avatar_image(
        avatar_image: bytes | None, avatar_image_mime: str | None
    ) -> tuple[bytes | None, str | None]:
        if avatar_image is None and avatar_image_mime is None:
            return None, None
        if not isinstance(avatar_image, bytes) or not avatar_image:
            raise ValidationError("avatar image must not be empty")
        if len(avatar_image) > MAX_AVATAR_IMAGE_BYTES:
            raise ValidationError("avatar image must not exceed 500K")
        mime = str(avatar_image_mime or "").lower().strip()
        if mime not in AVATAR_IMAGE_MIME_TYPES:
            raise ValidationError("avatar image type must be jpg, png, webp, or gif")
        signatures = {
            "image/jpeg": avatar_image.startswith(b"\xff\xd8\xff"),
            "image/png": avatar_image.startswith(b"\x89PNG\r\n\x1a\n"),
            "image/gif": avatar_image.startswith((b"GIF87a", b"GIF89a")),
            "image/webp": (
                len(avatar_image) >= 12
                and avatar_image.startswith(b"RIFF")
                and avatar_image[8:12] == b"WEBP"
            ),
        }
        if not signatures[mime]:
            raise ValidationError("avatar image content does not match its type")
        return avatar_image, mime

    def update_child(
        self,
        parent_identity: AuthenticatedIdentity,
        child_id: str,
        *,
        display_name: str,
        avatar: str,
        change_avatar_image: bool = False,
        avatar_image: bytes | None = None,
        avatar_image_mime: str | None = None,
    ) -> dict:
        if parent_identity.role != "parent":
            raise AuthorizationError("parent authentication is required")
        name = self._clean_text(display_name, field="child display name", minimum=1, maximum=24)
        avatar_value = self._clean_text(avatar or "🙂", field="avatar", minimum=1, maximum=16)
        if change_avatar_image:
            image_value, image_mime = self._validate_avatar_image(
                avatar_image, avatar_image_mime
            ) if avatar_image is not None else (None, None)
        now = int(time.time())
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            child = conn.execute(
                """
                SELECT id FROM child_profiles
                WHERE id = ? AND household_id = ? AND active = 1
                """,
                (str(child_id or ""), parent_identity.household_id),
            ).fetchone()
            if child is None:
                raise AuthorizationError("child profile is outside this household")
            if change_avatar_image:
                conn.execute(
                    """
                    UPDATE child_profiles
                    SET display_name = ?, avatar = ?, avatar_image = ?,
                        avatar_image_mime = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (name, avatar_value, image_value, image_mime, now, child_id),
                )
            else:
                conn.execute(
                    """
                    UPDATE child_profiles
                    SET display_name = ?, avatar = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (name, avatar_value, now, child_id),
                )
            row = conn.execute(
                """
                SELECT id, display_name, avatar, active, created_at, updated_at,
                       avatar_image IS NOT NULL AS has_avatar_image
                FROM child_profiles WHERE id = ?
                """,
                (child_id,),
            ).fetchone()
        return {
            "child_id": row["id"],
            "display_name": row["display_name"],
            "avatar": row["avatar"],
            "has_avatar_image": bool(row["has_avatar_image"]),
            "active": bool(row["active"]),
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def list_children(self, household_id: str) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, display_name, avatar, active, created_at, updated_at,
                       avatar_image IS NOT NULL AS has_avatar_image
                FROM child_profiles
                WHERE household_id = ? AND active = 1
                ORDER BY created_at, id
                """,
                (household_id,),
            ).fetchall()
        return [
            {
                "child_id": row["id"],
                "display_name": row["display_name"],
                "avatar": row["avatar"],
                "has_avatar_image": bool(row["has_avatar_image"]),
                "active": bool(row["active"]),
                "created_at": row["created_at"],
                "updated_at": row["updated_at"],
            }
            for row in rows
        ]

    def public_profiles(self) -> list[dict]:
        with self._connect() as conn:
            household = self._only_household(conn)
        return [
            {
                "child_id": child["child_id"],
                "display_name": child["display_name"],
                "avatar": child["avatar"],
                "has_avatar_image": child["has_avatar_image"],
            }
            for child in self.list_children(household["id"])
        ]

    def get_public_avatar_image(self, child_id: str) -> tuple[bytes, str] | None:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT avatar_image, avatar_image_mime
                FROM child_profiles
                WHERE id = ? AND active = 1 AND avatar_image IS NOT NULL
                """,
                (str(child_id or ""),),
            ).fetchone()
        if row is None:
            return None
        return bytes(row["avatar_image"]), row["avatar_image_mime"]

    def login_child(self, child_id: str, access_code: str) -> str:
        now = int(time.time())
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            household = self._only_household(conn)
            child = conn.execute(
                """
                SELECT * FROM child_profiles
                WHERE id = ? AND household_id = ? AND active = 1
                """,
                (str(child_id or ""), household["id"]),
            ).fetchone()
            if child is None:
                raise AuthenticationError("invalid credentials")
            self._verify_with_lockout(
                conn,
                table="child_profiles",
                row=child,
                supplied=str(access_code or ""),
                hash_column="access_code_hash",
                salt_column="access_code_salt",
                now=now,
            )
            return self._create_session(conn, household["id"], "child", child["id"], now)

    def acknowledge_child_onboarding(
        self, child_identity: AuthenticatedIdentity
    ) -> AuthenticatedIdentity:
        if child_identity.role != "child" or not child_identity.child_id:
            raise AuthorizationError("child authentication is required")
        now = int(time.time())
        with self._connect() as conn:
            updated = conn.execute(
                """
                UPDATE child_profiles
                SET onboarding_acknowledged_at = COALESCE(onboarding_acknowledged_at, ?),
                    updated_at = ?
                WHERE id = ? AND household_id = ? AND active = 1
                """,
                (now, now, child_identity.child_id, child_identity.household_id),
            )
            if updated.rowcount != 1:
                raise AuthorizationError("active child profile is required")
        return AuthenticatedIdentity(
            role=child_identity.role,
            household_id=child_identity.household_id,
            child_id=child_identity.child_id,
            display_name=child_identity.display_name,
            onboarding_acknowledged=True,
            expires_at=child_identity.expires_at,
        )

    @staticmethod
    def _hot_context_content(value, *, field: str) -> str:
        if not isinstance(value, str):
            raise ValidationError(f"{field} must be text")
        content = value.strip()
        if not content:
            raise ValidationError(f"{field} must not be empty")
        if len(content) > 20_000:
            raise ValidationError(f"{field} is too long")
        return content

    @classmethod
    def _normalize_hot_context_message(cls, value) -> tuple[dict, str, str]:
        if not isinstance(value, dict):
            raise ValidationError("hot context message must be an object")
        message = dict(value)
        role = message.get("role")
        if role not in ("user", "assistant", "tool"):
            raise ValidationError("hot context message role is invalid")

        content = message.get("content")
        if role == "user":
            content = cls._hot_context_content(content, field="user message")
            message["content"] = content
        elif role == "assistant":
            if content is not None and not isinstance(content, str):
                raise ValidationError("assistant message content must be text or null")
            if isinstance(content, str) and len(content) > 20_000:
                raise ValidationError("assistant message is too long")
            tool_calls = message.get("tool_calls")
            if tool_calls is not None and not isinstance(tool_calls, list):
                raise ValidationError("assistant tool_calls must be a list")
            if not (isinstance(content, str) and content.strip()) and not tool_calls:
                raise ValidationError("assistant message must contain text or tool calls")
        else:
            if not isinstance(content, str):
                raise ValidationError("tool message content must be text")
            if len(content) > 500_000:
                raise ValidationError("tool message is too long")
            if not str(message.get("tool_call_id") or "").strip():
                raise ValidationError("tool message tool_call_id is required")
            if not str(message.get("name") or "").strip():
                raise ValidationError("tool message name is required")

        try:
            message_json = json.dumps(
                message, ensure_ascii=False, separators=(",", ":")
            )
        except (TypeError, ValueError) as error:
            raise ValidationError("hot context message must be JSON serializable") from error
        if len(message_json) > 600_000:
            raise ValidationError("hot context message is too large")
        content_column = content if isinstance(content, str) else ""
        return message, content_column, message_json

    @staticmethod
    def _recent_hot_context_turn_ids(conn, child_id: str, message_limit: int) -> list[str]:
        turns = conn.execute(
            """
            SELECT turn_id, COUNT(*) AS message_count, MAX(id) AS last_id
            FROM hot_context_messages
            WHERE child_id = ?
            GROUP BY turn_id
            ORDER BY last_id DESC
            """,
            (child_id,),
        ).fetchall()
        kept = []
        kept_messages = 0
        for turn in turns:
            turn_count = int(turn["message_count"])
            if kept and kept_messages + turn_count > message_limit:
                break
            kept.append(turn["turn_id"])
            kept_messages += turn_count
        return kept

    @staticmethod
    def _decode_hot_context_rows(rows) -> list[dict]:
        messages = []
        for row in rows:
            try:
                message = json.loads(row["message_json"])
                if not isinstance(message, dict):
                    raise ValueError("message_json is not an object")
            except (json.JSONDecodeError, TypeError, ValueError):
                message = {"role": row["role"], "content": row["content"]}
            messages.append(message)
        return messages

    def load_hot_context(self, child_id: str, *, limit: int = 20) -> list[dict]:
        message_limit = max(1, min(int(limit), 100))
        child_key = str(child_id or "")
        with self._connect() as conn:
            kept_turn_ids = self._recent_hot_context_turn_ids(
                conn, child_key, message_limit
            )
            if not kept_turn_ids:
                return []
            placeholders = ",".join("?" for _ in kept_turn_ids)
            rows = conn.execute(
                f"""
                SELECT role, content, message_json
                FROM hot_context_messages
                WHERE child_id = ? AND turn_id IN ({placeholders})
                ORDER BY id
                """,
                (child_key, *kept_turn_ids),
            ).fetchall()
        return self._decode_hot_context_rows(rows)

    def get_hot_context_excess(self, child_id: str, *, limit: int = 20) -> list[dict]:
        """Return complete old turns that fall outside the hot-context limit."""
        message_limit = max(1, min(int(limit), 100))
        child_key = str(child_id or "")
        with self._connect() as conn:
            kept_turn_ids = self._recent_hot_context_turn_ids(
                conn, child_key, message_limit
            )
            if kept_turn_ids:
                placeholders = ",".join("?" for _ in kept_turn_ids)
                rows = conn.execute(
                    f"""
                    SELECT role, content, message_json
                    FROM hot_context_messages
                    WHERE child_id = ? AND turn_id NOT IN ({placeholders})
                    ORDER BY id
                    """,
                    (child_key, *kept_turn_ids),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT role, content, message_json
                    FROM hot_context_messages
                    WHERE child_id = ?
                    ORDER BY id
                    """,
                    (child_key,),
                ).fetchall()
        return self._decode_hot_context_rows(rows)

    def append_hot_context_messages(
        self,
        child_id: str,
        messages: list[dict],
        *,
        limit: int = 20,
        turn_id: str | None = None,
    ) -> list[dict]:
        """Persist one complete turn and prune only at whole-turn boundaries."""
        if not isinstance(messages, list) or not messages:
            raise ValidationError("hot context messages must be a non-empty list")
        message_limit = max(1, min(int(limit), 100))
        normalized = [self._normalize_hot_context_message(message) for message in messages]
        turn_key = str(turn_id or uuid.uuid4().hex).strip()
        if not turn_key or len(turn_key) > 200:
            raise ValidationError("hot context turn_id is invalid")
        now = int(time.time())
        child_key = str(child_id or "")
        pruned_rows = []
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            child = conn.execute(
                "SELECT 1 FROM child_profiles WHERE id = ? AND active = 1",
                (child_key,),
            ).fetchone()
            if child is None:
                raise AuthorizationError("active child profile is required")
            conn.executemany(
                """
                INSERT INTO hot_context_messages(
                    child_id, role, content, message_json, turn_id, created_at
                ) VALUES(?, ?, ?, ?, ?, ?)
                """,
                [
                    (child_key, message["role"], content, message_json, turn_key, now)
                    for message, content, message_json in normalized
                ],
            )
            kept_turn_ids = self._recent_hot_context_turn_ids(
                conn, child_key, message_limit
            )
            placeholders = ",".join("?" for _ in kept_turn_ids)
            pruned_rows = conn.execute(
                f"""
                SELECT role, content, message_json
                FROM hot_context_messages
                WHERE child_id = ? AND turn_id NOT IN ({placeholders})
                ORDER BY id
                """,
                (child_key, *kept_turn_ids),
            ).fetchall()
            conn.execute(
                f"""
                DELETE FROM hot_context_messages
                WHERE child_id = ? AND turn_id NOT IN ({placeholders})
                """,
                (child_key, *kept_turn_ids),
            )
        self._secure_database_files()
        return self._decode_hot_context_rows(pruned_rows)

    def append_hot_context_turn(
        self,
        child_id: str,
        user_content: str,
        assistant_content: str,
        *,
        limit: int = 20,
    ) -> None:
        self.append_hot_context_messages(
            child_id,
            [
                {"role": "user", "content": user_content},
                {"role": "assistant", "content": assistant_content},
            ],
            limit=limit,
        )

    @staticmethod
    def _memory_fingerprint(*parts: str) -> str:
        normalized = "\x1f".join(" ".join(part.lower().split()) for part in parts)
        return hashlib.sha256(normalized.encode("utf-8")).hexdigest()

    @staticmethod
    def _memory_summary(value) -> str:
        if not isinstance(value, str):
            raise ValidationError("memory summary must be text")
        summary = " ".join(value.split())
        if not 1 <= len(summary) <= 300:
            raise ValidationError("memory summary must be 1-300 characters")
        if any(ord(char) < 32 for char in summary):
            raise ValidationError("memory summary contains control characters")
        return summary

    @staticmethod
    def _require_choice(value, choices: tuple[str, ...], *, field: str) -> str:
        selected = str(value or "")
        if selected not in choices:
            raise ValidationError(f"invalid {field}")
        return selected

    @staticmethod
    def _memory_dict(row: sqlite3.Row) -> dict:
        result = {
            "memory_id": row["id"],
            "memory_type": row["memory_type"],
            "status": row["status"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "archived_at": row["archived_at"],
        }
        if row["memory_type"] == "safety":
            result["risk_category"] = row["category"]
            result["support_strategy"] = row["support_strategy"]
        else:
            result["category"] = row["category"]
            result["summary"] = row["summary"]
        return result

    def _remember_memory(
        self,
        child_id: str,
        *,
        memory_type: str,
        category: str,
        summary: str | None,
        support_strategy: str | None,
    ) -> dict:
        fingerprint = self._memory_fingerprint(
            memory_type, category, summary or "", support_strategy or ""
        )
        now = int(time.time())
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            child = conn.execute(
                "SELECT 1 FROM child_profiles WHERE id = ? AND active = 1",
                (str(child_id or ""),),
            ).fetchone()
            if child is None:
                raise AuthorizationError("active child profile is required")
            existing = conn.execute(
                """
                SELECT * FROM long_term_memories
                WHERE child_id = ? AND fingerprint = ?
                """,
                (child_id, fingerprint),
            ).fetchone()
            if existing is not None:
                conn.execute(
                    """
                    UPDATE long_term_memories
                    SET status = 'active', updated_at = ?, archived_at = NULL
                    WHERE id = ?
                    """,
                    (now, existing["id"]),
                )
                memory_id = existing["id"]
            else:
                memory_id = str(uuid.uuid4())
                conn.execute(
                    """
                    INSERT INTO long_term_memories(
                        id, child_id, memory_type, category, summary,
                        support_strategy, fingerprint, created_at, updated_at
                    ) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        memory_id,
                        child_id,
                        memory_type,
                        category,
                        summary,
                        support_strategy,
                        fingerprint,
                        now,
                        now,
                    ),
                )
            row = conn.execute(
                "SELECT * FROM long_term_memories WHERE id = ?", (memory_id,)
            ).fetchone()
        self._secure_database_files()
        return self._memory_dict(row)

    def remember_important(self, child_id: str, *, category: str, summary: str) -> dict:
        selected_category = self._require_choice(
            category, NORMAL_MEMORY_CATEGORIES, field="memory category"
        )
        clean_summary = self._memory_summary(summary)
        return self._remember_memory(
            child_id,
            memory_type="normal",
            category=selected_category,
            summary=clean_summary,
            support_strategy=None,
        )

    def remember_safety_support(
        self, child_id: str, *, risk_category: str, support_strategy: str
    ) -> dict:
        selected_risk = self._require_choice(
            risk_category, SAFETY_RISK_CATEGORIES, field="safety risk category"
        )
        selected_strategy = self._require_choice(
            support_strategy,
            SAFETY_SUPPORT_STRATEGIES,
            field="safety support strategy",
        )
        return self._remember_memory(
            child_id,
            memory_type="safety",
            category=selected_risk,
            summary=None,
            support_strategy=selected_strategy,
        )

    def store_memory_embedding(
        self, memory_id: str, *, text: str, embedding: list[float]
    ) -> None:
        """把一个长期记忆的语义向量存入 memory_embeddings 表。"""
        if not text or not embedding:
            return
        blob = struct.pack(f"{len(embedding)}f", *embedding)
        now = int(time.time())
        with self._connect() as conn:
            # 先查 memory_id 属于哪个 child
            row = conn.execute(
                "SELECT child_id FROM long_term_memories WHERE id = ?", (str(memory_id or ""),)
            ).fetchone()
            if row is None:
                return
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                """
                INSERT INTO memory_embeddings(memory_id, child_id, embedding, dim, updated_at)
                VALUES(?, ?, ?, ?, ?)
                ON CONFLICT(memory_id) DO UPDATE SET
                    embedding = excluded.embedding,
                    dim = excluded.dim,
                    updated_at = excluded.updated_at
                """,
                (memory_id, row["child_id"], sqlite3.Binary(blob), len(embedding), now),
            )
        self._secure_database_files()

    def vector_recall_memories(
        self, child_id: str, *, query_embedding: list[float], limit: int = 5
    ) -> list[dict]:
        """基于余弦相似度召回语义相近的长期记忆（向量兜底）。

        只返回已有向量、且与 query 超过阈值相关的结果，降序。
        """
        if not query_embedding:
            return []
        memory_limit = max(1, min(int(limit), 20))
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT m.id, m.memory_type, m.category, m.summary,
                       m.support_strategy, e.embedding, e.dim
                FROM long_term_memories m
                JOIN memory_embeddings e ON e.memory_id = m.id
                WHERE m.child_id = ? AND m.status = 'active' AND e.child_id = ?
                """,
                (str(child_id or ""), str(child_id or "")),
            ).fetchall()
        q = list(map(float, query_embedding))
        scored = []
        for row in rows:
            dim = row["dim"]
            vec = struct.unpack(f"{dim}f", row["embedding"])
            if len(vec) != len(q):
                continue
            # 余弦相似度
            dot = sum(a * b for a, b in zip(q, vec))
            nq = (sum(a * a for a in q) ** 0.5) or 1.0
            nv = (sum(a * a for a in vec) ** 0.5) or 1.0
            sim = dot / (nq * nv)
            if sim > 0.30:  # 阈值，过滤无关
                scored.append((sim, row))
        scored.sort(key=lambda x: -x[0])
        return [self._memory_dict_pair(row) for _, row in scored[:memory_limit]]

    @staticmethod
    def _memory_dict_pair(row: sqlite3.Row) -> dict:
        result = {
            "memory_id": row["id"],
            "memory_type": row["memory_type"],
            "status": "active",
            "category": row["category"],
            "summary": row["summary"],
            "support_strategy": row["support_strategy"],
        }
        return result


    @staticmethod
    def _search_terms(query: str) -> list[str]:
        terms = []
        for token in re.findall(r"[a-zA-Z0-9_]+|[\u4e00-\u9fff]+", query.lower()):
            if "\u4e00" <= token[0] <= "\u9fff" and len(token) > 1:
                terms.extend(token[index : index + 2] for index in range(len(token) - 1))
            else:
                terms.append(token)
        return list(dict.fromkeys(terms))[:20]

    def recall_memories(self, child_id: str, *, query: str = "", limit: int = 10) -> list[dict]:
        memory_limit = max(1, min(int(limit), 20))
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM long_term_memories
                WHERE child_id = ? AND status = 'active'
                ORDER BY updated_at DESC, id
                LIMIT 100
                """,
                (str(child_id or ""),),
            ).fetchall()
        terms = self._search_terms(str(query or ""))
        if not terms:
            selected = rows[:memory_limit]
        else:
            scored = []
            for index, row in enumerate(rows):
                searchable = " ".join(
                    str(value or "").lower()
                    for value in (
                        row["category"],
                        row["summary"],
                        row["support_strategy"],
                    )
                )
                searchable += " " + MEMORY_SEARCH_ALIASES.get(row["category"], "")
                searchable += " " + MEMORY_SEARCH_ALIASES.get(
                    row["support_strategy"], ""
                )
                score = sum(1 for term in terms if term in searchable)
                if score:
                    scored.append((score, -index, row))
            selected = [item[2] for item in sorted(scored, reverse=True)[:memory_limit]]
        return [self._memory_dict(row) for row in selected]

    def update_important_memory(
        self, child_id: str, memory_id: str, *, category: str, summary: str
    ) -> dict:
        selected_category = self._require_choice(
            category, NORMAL_MEMORY_CATEGORIES, field="memory category"
        )
        clean_summary = self._memory_summary(summary)
        fingerprint = self._memory_fingerprint("normal", selected_category, clean_summary, "")
        now = int(time.time())
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                """
                SELECT * FROM long_term_memories
                WHERE id = ? AND child_id = ? AND memory_type = 'normal'
                    AND status = 'active'
                """,
                (str(memory_id or ""), str(child_id or "")),
            ).fetchone()
            if row is None:
                raise AuthorizationError("active normal memory was not found")
            duplicate = conn.execute(
                """
                SELECT id FROM long_term_memories
                WHERE child_id = ? AND fingerprint = ? AND id != ?
                """,
                (child_id, fingerprint, memory_id),
            ).fetchone()
            if duplicate is not None:
                raise ValidationError("an equivalent memory already exists")
            conn.execute(
                """
                UPDATE long_term_memories
                SET category = ?, summary = ?, fingerprint = ?, updated_at = ?
                WHERE id = ?
                """,
                (selected_category, clean_summary, fingerprint, now, memory_id),
            )
            updated = conn.execute(
                "SELECT * FROM long_term_memories WHERE id = ?", (memory_id,)
            ).fetchone()
        return self._memory_dict(updated)

    def archive_memory(self, child_id: str, memory_id: str) -> dict:
        now = int(time.time())
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                """
                SELECT * FROM long_term_memories
                WHERE id = ? AND child_id = ? AND memory_type = 'normal'
                    AND status = 'active'
                """,
                (str(memory_id or ""), str(child_id or "")),
            ).fetchone()
            if row is None:
                raise AuthorizationError("active memory was not found")
            conn.execute(
                """
                UPDATE long_term_memories
                SET status = 'archived', updated_at = ?, archived_at = ?
                WHERE id = ?
                """,
                (now, now, memory_id),
            )
            archived = conn.execute(
                "SELECT * FROM long_term_memories WHERE id = ?", (memory_id,)
            ).fetchone()
        return self._memory_dict(archived)

    def list_memories_for_parent(
        self, parent_identity: AuthenticatedIdentity, child_id: str
    ) -> list[dict]:
        if parent_identity.role != "parent":
            raise AuthorizationError("parent authentication is required")
        with self._connect() as conn:
            child = conn.execute(
                """
                SELECT 1 FROM child_profiles
                WHERE id = ? AND household_id = ? AND active = 1
                """,
                (str(child_id or ""), parent_identity.household_id),
            ).fetchone()
            if child is None:
                raise AuthorizationError("child profile is outside this household")
            rows = conn.execute(
                """
                SELECT * FROM long_term_memories
                WHERE child_id = ?
                ORDER BY status, updated_at DESC, id
                """,
                (child_id,),
            ).fetchall()
        return [self._memory_dict(row) for row in rows]

    def authenticate(self, raw_token: str | None, *, touch: bool = True) -> AuthenticatedIdentity | None:
        if not raw_token:
            return None
        now = int(time.time())
        token_hash = self._token_hash(raw_token)
        with self._connect() as conn:
            conn.execute("DELETE FROM auth_sessions WHERE expires_at <= ?", (now,))
            row = conn.execute(
                """
                SELECT s.role, s.household_id, s.child_id, s.expires_at,
                       c.display_name, c.active AS child_active,
                       c.onboarding_acknowledged_at
                FROM auth_sessions AS s
                LEFT JOIN child_profiles AS c ON c.id = s.child_id
                WHERE s.token_hash = ?
                """,
                (token_hash,),
            ).fetchone()
            if row is None:
                return None
            if row["role"] == "child" and not bool(row["child_active"]):
                conn.execute("DELETE FROM auth_sessions WHERE token_hash = ?", (token_hash,))
                return None
            expires_at = int(row["expires_at"])
            if touch:
                expires_at = now + self.session_ttl_seconds
                conn.execute(
                    """
                    UPDATE auth_sessions
                    SET last_seen_at = ?, expires_at = ?
                    WHERE token_hash = ?
                    """,
                    (now, expires_at, token_hash),
                )
        return AuthenticatedIdentity(
            role=row["role"],
            household_id=row["household_id"],
            child_id=row["child_id"],
            display_name=row["display_name"],
            onboarding_acknowledged=(
                row["role"] != "child" or row["onboarding_acknowledged_at"] is not None
            ),
            expires_at=expires_at,
        )

    def logout(self, raw_token: str | None) -> None:
        if not raw_token:
            return
        with self._connect() as conn:
            conn.execute(
                "DELETE FROM auth_sessions WHERE token_hash = ?",
                (self._token_hash(raw_token),),
            )

    def schema_version(self) -> int:
        with self._connect() as conn:
            row = conn.execute("SELECT MAX(version) AS version FROM schema_migrations").fetchone()
        return int(row["version"] or 0)

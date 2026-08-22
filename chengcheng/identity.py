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
from xml.sax.saxutils import escape as xml_escape

from cryptography.hazmat.primitives.ciphers.aead import AESGCM


SCHEMA_VERSION = 14
SCRYPT_MAXMEM_BYTES = 256 * 1024 * 1024
SCRYPT_LEGACY_N = 2**14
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
AGENT_MEMORY_BLOCK_KEYS = (
    "person",
    "shared_story",
    "inner_echo",
)
AGENT_MEMORY_BLOCK_DESCRIPTIONS = {
    "person": "我正在和什么样的人建立并维持关系。",
    "shared_story": "我和这个人共同经历过什么，或我听这个人讲述过什么重要经历。",
    "inner_echo": "我听到这个人的话时，我心里留下了什么。",
}
AGENT_MEMORY_BLOCK_LIMITS = {
    "person": 2000,
    "shared_story": 3000,
    "inner_echo": 2000,
}
AGENT_MEMORY_EXPERIENCE_MODES = (
    "shared",
    "heard",
    "created",
    "repaired",
    "observed",
    "self_pattern",
)
SAFETY_SEVERITIES = ("none", "possible", "clear", "urgent", "historical")
SAFETY_ASSESSMENT_STATUSES = ("pending", "processing", "processed", "failed")
SAFETY_CASE_STATUSES = ("open", "monitoring", "resolved")
SAFETY_DETECTORS = (
    "rules",
    "llm",
    "chat_tool",
    "parent",
    "prune_recheck",
    "migration",
)
SAFETY_DETAIL_AAD = b"chengcheng-safety-detail-v1"
MEMORY_JOB_TYPES = (
    "prune_rethink",
    "prune_archive",
    "block_compress",
    "safety_recheck",
    "migration_rethink",
    "reflection",
)
MEMORY_JOB_STATUSES = ("pending", "running", "done", "failed")
MEMORY_JOB_MAX_ATTEMPTS = 6
MEMORY_JOB_STALE_RUNNING_SECONDS = 300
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
        scrypt_n: int = 2**17,
        safety_key_path: str | Path | None = None,
    ):
        self.database_path = Path(database_path).expanduser().resolve()
        self.safety_key_path = (
            Path(safety_key_path).expanduser().resolve()
            if safety_key_path
            else self.database_path.parent / f".{self.database_path.name}.safety-key"
        )
        self.session_ttl_seconds = max(60, int(session_ttl_seconds))
        self.max_failed_attempts = max(2, int(max_failed_attempts))
        self.lockout_seconds = max(10, int(lockout_seconds))
        self.scrypt_n = int(scrypt_n)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self._safety_key = self._load_or_create_safety_key()
        self._migrate()

    def _load_or_create_safety_key(self) -> bytes:
        """Load the local key used for safety details, creating it with 0600 if absent."""
        path = self.safety_key_path
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            raw = path.read_bytes()
            try:
                key = bytes.fromhex(raw.decode("ascii").strip())
            except (UnicodeDecodeError, ValueError):
                key = raw
            if len(key) != 32:
                raise RuntimeError("safety key must be 32 bytes")
        else:
            key = os.urandom(32)
            path.write_bytes(key.hex().encode("ascii"))
        os.chmod(path, 0o600)
        self._safety_key_id = hashlib.sha256(key).hexdigest()[:16]
        return key

    def _encrypt_sensitive(self, payload: dict) -> tuple[bytes, bytes, str]:
        raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        nonce = os.urandom(12)
        ciphertext = AESGCM(self._safety_key).encrypt(nonce, raw, SAFETY_DETAIL_AAD)
        return ciphertext, nonce, self._safety_key_id

    def _decrypt_sensitive(self, ciphertext: bytes, nonce: bytes) -> dict:
        raw = AESGCM(self._safety_key).decrypt(nonce, bytes(ciphertext), SAFETY_DETAIL_AAD)
        value = json.loads(raw.decode("utf-8"))
        if not isinstance(value, dict):
            raise ValidationError("sensitive payload must decode to an object")
        return value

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
            table_names = {
                row["name"]
                for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'table'"
                ).fetchall()
            }
            if version >= 8 and "agent_memory_current" not in table_names:
                conn.execute("DELETE FROM schema_migrations WHERE version >= 8")
                version = 7
            elif version >= 7 and "hot_context_messages" in table_names:
                hot_columns = {
                    row["name"]
                    for row in conn.execute(
                        "PRAGMA table_info(hot_context_messages)"
                    ).fetchall()
                }
                if not {"message_json", "turn_id"}.issubset(hot_columns):
                    conn.execute("DELETE FROM schema_migrations WHERE version >= 7")
                    version = 6
            if version >= 5:
                child_columns = {
                    row["name"]
                    for row in conn.execute(
                        "PRAGMA table_info(child_profiles)"
                    ).fetchall()
                }
                if not {"avatar_image", "avatar_image_mime"}.issubset(child_columns):
                    conn.execute("DELETE FROM schema_migrations WHERE version >= 5")
                    version = 4
            if version >= 3 and "long_term_memories" not in table_names:
                conn.execute("DELETE FROM schema_migrations WHERE version >= 3")
                version = 2
            if version >= 2 and "hot_context_messages" not in table_names:
                conn.execute("DELETE FROM schema_migrations WHERE version >= 2")
                version = 1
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

            hot_columns = {
                row["name"]
                for row in conn.execute(
                    "PRAGMA table_info(hot_context_messages)"
                ).fetchall()
            }
            if {"message_json", "turn_id"}.difference(hot_columns):
                version = min(version, 6)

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
                version = 7

            if version < 8:
                self._migrate_agent_memory_schema(conn)
                self._migrate_legacy_memories_to_agent_blocks(conn)
                conn.execute(
                    "INSERT INTO schema_migrations(version, applied_at) VALUES(?, ?)",
                    (8, int(time.time())),
                )
                version = 8

            if version < 9:
                self._migrate_agent_identity_schema(conn)
                conn.execute(
                    "INSERT INTO schema_migrations(version, applied_at) VALUES(?, ?)",
                    (9, int(time.time())),
                )

            if version < 10:
                self._migrate_memory_jobs_reflection_schema(conn)
                conn.execute(
                    "INSERT INTO schema_migrations(version, applied_at) VALUES(?, ?)",
                    (10, int(time.time())),
                )

            if version < 11:
                self._migrate_memory_jobs_archive_schema(conn)
                conn.execute(
                    "INSERT INTO schema_migrations(version, applied_at) VALUES(?, ?)",
                    (11, int(time.time())),
                )
            if version < 12:
                for block_key, limit in AGENT_MEMORY_BLOCK_LIMITS.items():
                    conn.execute(
                        "UPDATE agent_memory_blocks SET chars_limit = ? WHERE block_key = ?",
                        (limit, block_key),
                    )
                conn.execute(
                    "INSERT INTO schema_migrations(version, applied_at) VALUES(?, ?)",
                    (12, int(time.time())),
                )
            if version < 13:
                conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS weekly_letters (
                        id TEXT PRIMARY KEY,
                        title TEXT NOT NULL,
                        body TEXT NOT NULL,
                        author TEXT NOT NULL DEFAULT '老肖',
                        published_at INTEGER NOT NULL,
                        created_at INTEGER NOT NULL
                    );

                    CREATE INDEX IF NOT EXISTS idx_weekly_letters_published
                        ON weekly_letters(published_at DESC);
                    """
                )
                conn.execute(
                    "INSERT INTO schema_migrations(version, applied_at) VALUES(?, ?)",
                    (13, int(time.time())),
                )
            if version < 14:
                child_columns = {
                    row["name"]
                    for row in conn.execute("PRAGMA table_info(child_profiles)").fetchall()
                }
                if "age" not in child_columns:
                    conn.execute("ALTER TABLE child_profiles ADD COLUMN age INTEGER")
                conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS child_usage_daily (
                        child_id TEXT NOT NULL REFERENCES child_profiles(id) ON DELETE CASCADE,
                        usage_date TEXT NOT NULL,
                        chat_turns INTEGER NOT NULL DEFAULT 0,
                        blocked_turns INTEGER NOT NULL DEFAULT 0,
                        last_blocked_at INTEGER,
                        updated_at INTEGER NOT NULL,
                        PRIMARY KEY(child_id, usage_date)
                    );

                    CREATE INDEX IF NOT EXISTS idx_child_usage_daily_child_date
                        ON child_usage_daily(child_id, usage_date DESC);
                    """
                )
                conn.execute(
                    "INSERT INTO schema_migrations(version, applied_at) VALUES(?, ?)",
                    (14, int(time.time())),
                )
        self._secure_database_files()

    def _migrate_memory_jobs_reflection_schema(self, conn) -> None:
        """Allow durable post-turn reflection jobs in the memory job queue."""
        row = conn.execute(
            """
            SELECT sql FROM sqlite_master
            WHERE type = 'table' AND name = 'memory_jobs'
            """
        ).fetchone()
        if row is None or "reflection" in str(row["sql"]):
            return
        conn.execute("ALTER TABLE memory_jobs RENAME TO memory_jobs_v9")
        conn.execute(
            """
            CREATE TABLE memory_jobs (
                id TEXT PRIMARY KEY,
                child_id TEXT NOT NULL,
                job_type TEXT NOT NULL CHECK(job_type IN (
                    'prune_rethink', 'prune_archive', 'block_compress', 'safety_recheck',
                    'migration_rethink', 'reflection'
                )),
                payload_ciphertext BLOB NOT NULL,
                payload_nonce BLOB NOT NULL,
                payload_key_id TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'pending'
                    CHECK(status IN ('pending', 'running', 'done', 'failed')),
                attempts INTEGER NOT NULL DEFAULT 0,
                last_error TEXT,
                created_at INTEGER NOT NULL,
                updated_at INTEGER NOT NULL
            )
            """
        )
        conn.execute(
            """
            INSERT INTO memory_jobs(
                id, child_id, job_type, payload_ciphertext, payload_nonce,
                payload_key_id, status, attempts, last_error, created_at, updated_at
            )
            SELECT id, child_id, job_type, payload_ciphertext, payload_nonce,
                   payload_key_id, status, attempts, last_error, created_at, updated_at
            FROM memory_jobs_v9
            """
        )
        conn.execute("DROP TABLE memory_jobs_v9")
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_memory_jobs_status
                ON memory_jobs(status, created_at)
            """
        )

    def _migrate_memory_jobs_archive_schema(self, conn) -> None:
        """Downgrade pruned-dialogue jobs to pure archive, no memory writes."""
        row = conn.execute(
            """
            SELECT sql FROM sqlite_master
            WHERE type = 'table' AND name = 'memory_jobs'
            """
        ).fetchone()
        if row is not None and "prune_archive" not in str(row["sql"]):
            conn.execute("ALTER TABLE memory_jobs RENAME TO memory_jobs_v10")
            conn.execute(
                """
                CREATE TABLE memory_jobs (
                    id TEXT PRIMARY KEY,
                    child_id TEXT NOT NULL,
                    job_type TEXT NOT NULL CHECK(job_type IN (
                        'prune_rethink', 'prune_archive', 'block_compress',
                        'safety_recheck', 'migration_rethink', 'reflection'
                    )),
                    payload_ciphertext BLOB NOT NULL,
                    payload_nonce BLOB NOT NULL,
                    payload_key_id TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending'
                        CHECK(status IN ('pending', 'running', 'done', 'failed')),
                    attempts INTEGER NOT NULL DEFAULT 0,
                    last_error TEXT,
                    created_at INTEGER NOT NULL,
                    updated_at INTEGER NOT NULL
                )
                """
            )
            conn.execute(
                """
                INSERT INTO memory_jobs(
                    id, child_id, job_type, payload_ciphertext, payload_nonce,
                    payload_key_id, status, attempts, last_error, created_at, updated_at
                )
                SELECT id, child_id, job_type, payload_ciphertext, payload_nonce,
                       payload_key_id, status, attempts, last_error, created_at, updated_at
                FROM memory_jobs_v10
                """
            )
            conn.execute("DROP TABLE memory_jobs_v10")
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_memory_jobs_status
                    ON memory_jobs(status, created_at)
                """
            )
        conn.execute(
            """
            UPDATE memory_jobs SET job_type = 'prune_archive', updated_at = ?
            WHERE job_type = 'prune_rethink'
            """,
            (int(time.time()),),
        )

    def _migrate_agent_identity_schema(self, conn) -> None:
        """Attach every agent-memory row to a claimable continuity identity."""
        existing_items = []
        existing_blocks = []
        existing_revisions = []
        item_columns = {
            row["name"] for row in conn.execute("PRAGMA table_info(agent_memory_items)")
        }
        if "agent_id" not in item_columns:
            existing_items = conn.execute(
                "SELECT * FROM agent_memory_items"
            ).fetchall()
            existing_blocks = conn.execute(
                "SELECT * FROM agent_memory_blocks"
            ).fetchall()
            existing_revisions = conn.execute(
                "SELECT * FROM agent_memory_block_revisions"
            ).fetchall()
            conn.execute("ALTER TABLE agent_memory_items RENAME TO agent_memory_items_v8")
            conn.execute("ALTER TABLE agent_memory_blocks RENAME TO agent_memory_blocks_v8")
            conn.execute(
                "ALTER TABLE agent_memory_block_revisions RENAME TO agent_memory_block_revisions_v8"
            )

        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS agent_memory_agents (
                agent_id TEXT PRIMARY KEY,
                child_id TEXT NOT NULL REFERENCES child_profiles(id) ON DELETE CASCADE,
                origin TEXT NOT NULL DEFAULT 'system',
                status TEXT NOT NULL DEFAULT 'active'
                    CHECK(status IN ('active', 'archived')),
                created_at INTEGER NOT NULL,
                last_seen_at INTEGER NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_agent_memory_agents_child
                ON agent_memory_agents(child_id, status, last_seen_at DESC);

            CREATE TABLE IF NOT EXISTS agent_memory_current (
                child_id TEXT PRIMARY KEY REFERENCES child_profiles(id) ON DELETE CASCADE,
                agent_id TEXT NOT NULL REFERENCES agent_memory_agents(agent_id) ON DELETE CASCADE,
                updated_at INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS agent_memory_items (
                id TEXT PRIMARY KEY,
                child_id TEXT NOT NULL REFERENCES child_profiles(id) ON DELETE CASCADE,
                agent_id TEXT NOT NULL REFERENCES agent_memory_agents(agent_id) ON DELETE CASCADE,
                block_key TEXT NOT NULL
                    CHECK(block_key IN ('person', 'shared_story', 'inner_echo')),
                content TEXT NOT NULL,
                experience_mode TEXT CHECK(experience_mode IN (
                    'shared', 'heard', 'created', 'repaired', 'observed', 'self_pattern'
                )),
                salience INTEGER NOT NULL CHECK(salience BETWEEN 1 AND 5),
                confidence TEXT NOT NULL DEFAULT 'medium'
                    CHECK(confidence IN ('low', 'medium', 'high')),
                source_turn_id TEXT,
                status TEXT NOT NULL DEFAULT 'active'
                    CHECK(status IN ('active', 'compressed', 'archived')),
                fingerprint TEXT NOT NULL,
                created_at INTEGER NOT NULL,
                updated_at INTEGER NOT NULL,
                last_confirmed_at INTEGER,
                superseded_by TEXT,
                UNIQUE(child_id, agent_id, fingerprint)
            );

            CREATE INDEX IF NOT EXISTS idx_agent_memory_items_child_agent_block
                ON agent_memory_items(child_id, agent_id, block_key, status, salience, updated_at);

            CREATE TABLE IF NOT EXISTS agent_memory_blocks (
                child_id TEXT NOT NULL REFERENCES child_profiles(id) ON DELETE CASCADE,
                agent_id TEXT NOT NULL REFERENCES agent_memory_agents(agent_id) ON DELETE CASCADE,
                block_key TEXT NOT NULL
                    CHECK(block_key IN ('person', 'shared_story', 'inner_echo')),
                value TEXT NOT NULL,
                chars_limit INTEGER NOT NULL,
                version INTEGER NOT NULL,
                updated_at INTEGER NOT NULL,
                PRIMARY KEY(child_id, agent_id, block_key)
            );

            CREATE TABLE IF NOT EXISTS agent_memory_block_revisions (
                id TEXT PRIMARY KEY,
                child_id TEXT NOT NULL,
                agent_id TEXT NOT NULL,
                block_key TEXT NOT NULL,
                version INTEGER NOT NULL,
                value TEXT NOT NULL,
                reason TEXT NOT NULL,
                created_at INTEGER NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_agent_memory_revisions_child_agent
                ON agent_memory_block_revisions(child_id, agent_id, block_key, version);
            """
        )

        child_ids = {
            row["child_id"] for row in existing_items
        } | {
            row["child_id"] for row in existing_blocks
        }
        child_ids.update(
            row["id"] for row in conn.execute("SELECT id FROM child_profiles").fetchall()
        )
        now = int(time.time())
        child_agents = {}
        for child_id in child_ids:
            agent_id = f"agent-{uuid.uuid4().hex[:12]}"
            child_agents[child_id] = agent_id
            conn.execute(
                """
                INSERT INTO agent_memory_agents(
                    agent_id, child_id, origin, status, created_at, last_seen_at
                ) VALUES(?, ?, 'migration', 'active', ?, ?)
                """,
                (agent_id, child_id, now, now),
            )
            conn.execute(
                """
                INSERT INTO agent_memory_current(child_id, agent_id, updated_at)
                VALUES(?, ?, ?)
                """,
                (child_id, agent_id, now),
            )

        for row in existing_items:
            conn.execute(
                """
                INSERT INTO agent_memory_items(
                    id, child_id, agent_id, block_key, content, experience_mode,
                    salience, confidence, source_turn_id, status, fingerprint,
                    created_at, updated_at, last_confirmed_at, superseded_by
                ) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    row["id"],
                    row["child_id"],
                    child_agents[row["child_id"]],
                    row["block_key"],
                    row["content"],
                    row["experience_mode"],
                    row["salience"],
                    row["confidence"],
                    row["source_turn_id"],
                    row["status"],
                    row["fingerprint"],
                    row["created_at"],
                    row["updated_at"],
                    row["last_confirmed_at"],
                    row["superseded_by"],
                ),
            )
        for row in existing_blocks:
            conn.execute(
                """
                INSERT INTO agent_memory_blocks(
                    child_id, agent_id, block_key, value, chars_limit, version, updated_at
                ) VALUES(?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    row["child_id"],
                    child_agents[row["child_id"]],
                    row["block_key"],
                    row["value"],
                    row["chars_limit"],
                    row["version"],
                    row["updated_at"],
                ),
            )
        for row in existing_revisions:
            conn.execute(
                """
                INSERT INTO agent_memory_block_revisions(
                    id, child_id, agent_id, block_key, version, value, reason, created_at
                ) VALUES(?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    row["id"],
                    row["child_id"],
                    child_agents[row["child_id"]],
                    row["block_key"],
                    row["version"],
                    row["value"],
                    row["reason"],
                    row["created_at"],
                ),
            )

        for table in (
            "agent_memory_items_v8",
            "agent_memory_blocks_v8",
            "agent_memory_block_revisions_v8",
        ):
            conn.execute(f"DROP TABLE IF EXISTS {table}")

        for child_id, agent_id in child_agents.items():
            self._rebuild_agent_memory_blocks(
                conn, child_id, agent_id=agent_id, reason="agent_identity_migration"
            )

    def _migrate_agent_memory_schema(self, conn) -> None:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS agent_memory_items (
                id TEXT PRIMARY KEY,
                child_id TEXT NOT NULL REFERENCES child_profiles(id) ON DELETE CASCADE,
                block_key TEXT NOT NULL
                    CHECK(block_key IN ('person', 'shared_story', 'inner_echo')),
                content TEXT NOT NULL,
                experience_mode TEXT CHECK(experience_mode IN (
                    'shared', 'heard', 'created', 'repaired', 'observed', 'self_pattern'
                )),
                salience INTEGER NOT NULL CHECK(salience BETWEEN 1 AND 5),
                confidence TEXT NOT NULL DEFAULT 'medium'
                    CHECK(confidence IN ('low', 'medium', 'high')),
                source_turn_id TEXT,
                status TEXT NOT NULL DEFAULT 'active'
                    CHECK(status IN ('active', 'compressed', 'archived')),
                fingerprint TEXT NOT NULL,
                created_at INTEGER NOT NULL,
                updated_at INTEGER NOT NULL,
                last_confirmed_at INTEGER,
                superseded_by TEXT,
                UNIQUE(child_id, fingerprint)
            );

            CREATE INDEX IF NOT EXISTS idx_agent_memory_items_child_block
                ON agent_memory_items(child_id, block_key, status, salience, updated_at);

            CREATE TABLE IF NOT EXISTS agent_memory_blocks (
                child_id TEXT NOT NULL REFERENCES child_profiles(id) ON DELETE CASCADE,
                block_key TEXT NOT NULL
                    CHECK(block_key IN ('person', 'shared_story', 'inner_echo')),
                value TEXT NOT NULL,
                chars_limit INTEGER NOT NULL,
                version INTEGER NOT NULL,
                updated_at INTEGER NOT NULL,
                PRIMARY KEY(child_id, block_key)
            );

            CREATE TABLE IF NOT EXISTS agent_memory_block_revisions (
                id TEXT PRIMARY KEY,
                child_id TEXT NOT NULL,
                block_key TEXT NOT NULL,
                version INTEGER NOT NULL,
                value TEXT NOT NULL,
                reason TEXT NOT NULL,
                created_at INTEGER NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_agent_memory_revisions_child
                ON agent_memory_block_revisions(child_id, block_key, version);

            CREATE TABLE IF NOT EXISTS memory_jobs (
                id TEXT PRIMARY KEY,
                child_id TEXT NOT NULL,
                job_type TEXT NOT NULL CHECK(job_type IN (
                    'prune_rethink', 'prune_archive', 'block_compress', 'safety_recheck',
                    'migration_rethink', 'reflection'
                )),
                payload_ciphertext BLOB NOT NULL,
                payload_nonce BLOB NOT NULL,
                payload_key_id TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'pending'
                    CHECK(status IN ('pending', 'running', 'done', 'failed')),
                attempts INTEGER NOT NULL DEFAULT 0,
                last_error TEXT,
                created_at INTEGER NOT NULL,
                updated_at INTEGER NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_memory_jobs_status
                ON memory_jobs(status, created_at);

            CREATE TABLE IF NOT EXISTS safety_cases (
                id TEXT PRIMARY KEY,
                child_id TEXT NOT NULL REFERENCES child_profiles(id) ON DELETE CASCADE,
                status TEXT NOT NULL CHECK(status IN ('open', 'monitoring', 'resolved')),
                primary_risk_category TEXT NOT NULL,
                highest_severity TEXT NOT NULL,
                current_summary TEXT NOT NULL,
                support_strategy TEXT NOT NULL,
                opened_at INTEGER NOT NULL,
                updated_at INTEGER NOT NULL,
                resolved_at INTEGER
            );

            CREATE INDEX IF NOT EXISTS idx_safety_cases_child
                ON safety_cases(child_id, status, updated_at);

            CREATE TABLE IF NOT EXISTS safety_events (
                id TEXT PRIMARY KEY,
                case_id TEXT NOT NULL REFERENCES safety_cases(id) ON DELETE CASCADE,
                child_id TEXT NOT NULL,
                turn_id TEXT NOT NULL,
                risk_category TEXT NOT NULL,
                severity TEXT NOT NULL
                    CHECK(severity IN ('possible', 'clear', 'urgent', 'historical')),
                detector TEXT NOT NULL CHECK(detector IN (
                    'rules', 'llm', 'chat_tool', 'parent', 'prune_recheck', 'migration'
                )),
                abstract_summary TEXT NOT NULL,
                created_at INTEGER NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_safety_events_case
                ON safety_events(case_id, created_at);

            CREATE TABLE IF NOT EXISTS safety_assessments (
                id TEXT PRIMARY KEY,
                child_id TEXT NOT NULL REFERENCES child_profiles(id) ON DELETE CASCADE,
                turn_id TEXT NOT NULL UNIQUE,
                encrypted_source BLOB,
                source_nonce BLOB,
                source_key_id TEXT,
                status TEXT NOT NULL DEFAULT 'pending'
                    CHECK(status IN ('pending', 'processing', 'processed', 'failed')),
                severity TEXT CHECK(severity IN ('none', 'possible', 'clear', 'urgent')),
                risk_category TEXT,
                support_strategy TEXT,
                event_id TEXT REFERENCES safety_events(id),
                attempts INTEGER NOT NULL DEFAULT 0,
                last_error TEXT,
                created_at INTEGER NOT NULL,
                processed_at INTEGER
            );

            CREATE INDEX IF NOT EXISTS idx_safety_assessments_status
                ON safety_assessments(status, created_at);

            CREATE TABLE IF NOT EXISTS safety_event_details (
                event_id TEXT PRIMARY KEY REFERENCES safety_events(id) ON DELETE CASCADE,
                ciphertext BLOB NOT NULL,
                nonce BLOB NOT NULL,
                key_id TEXT NOT NULL,
                created_at INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS safety_access_audit (
                id TEXT PRIMARY KEY,
                event_id TEXT NOT NULL REFERENCES safety_events(id) ON DELETE CASCADE,
                parent_identity TEXT NOT NULL,
                accessed_at INTEGER NOT NULL
            );
            """
        )

    def _migrate_legacy_memories_to_agent_blocks(self, conn) -> None:
        children = conn.execute("SELECT id FROM child_profiles").fetchall()
        for child in children:
            now = int(time.time())
            for block_key in AGENT_MEMORY_BLOCK_KEYS:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO agent_memory_blocks(
                        child_id, block_key, value, chars_limit, version, updated_at
                    ) VALUES(?, ?, '', ?, 1, ?)
                    """,
                    (
                        child["id"],
                        block_key,
                        AGENT_MEMORY_BLOCK_LIMITS[block_key],
                        now,
                    ),
                )

        table_exists = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='long_term_memories'"
        ).fetchone()
        if table_exists is None:
            return
        already_migrated = conn.execute(
            "SELECT 1 FROM agent_memory_items LIMIT 1"
        ).fetchone()
        safety_migrated = conn.execute(
            "SELECT 1 FROM safety_events WHERE detector = 'migration' LIMIT 1"
        ).fetchone()
        rows = conn.execute(
            "SELECT * FROM long_term_memories ORDER BY child_id, created_at, id"
        ).fetchall()
        now = int(time.time())
        if already_migrated is None:
            for row in rows:
                if row["memory_type"] != "normal":
                    continue
                category = row["category"]
                summary = row["summary"]
                if category == "preference":
                    block_key = "person"
                    content = f"我正在陪伴这个孩子：TA 的偏好是{summary}。"
                    experience_mode = "observed"
                    salience = 3
                elif category == "relationship":
                    block_key = "person"
                    content = f"我记得 TA 的重要关系：{summary}。"
                    experience_mode = "observed"
                    salience = 4
                elif category == "strength":
                    block_key = "person"
                    content = f"我看见 TA 的优势：{summary}。"
                    experience_mode = "observed"
                    salience = 3
                elif category == "support_preference":
                    block_key = "person"
                    content = f"TA 希望我这样支持：{summary}。"
                    experience_mode = "observed"
                    salience = 4
                else:
                    block_key = "shared_story"
                    content = f"我听 TA 说过的重要经历：{summary}。"
                    experience_mode = "heard"
                    salience = 3
                fingerprint = self._memory_fingerprint(
                    "agent", block_key, content
                )
                conn.execute(
                    """
                    INSERT OR IGNORE INTO agent_memory_items(
                        id, child_id, block_key, content, experience_mode, salience,
                        confidence, source_turn_id, status, fingerprint, created_at,
                        updated_at, last_confirmed_at, superseded_by
                    ) VALUES(?, ?, ?, ?, ?, ?, 'medium', NULL, ?, ?, ?, ?, ?, NULL)
                    """,
                    (
                        str(uuid.uuid4()),
                        row["child_id"],
                        block_key,
                        self._clean_text(
                            content, field="agent memory content", minimum=1, maximum=500
                        ),
                        experience_mode,
                        salience,
                        row["status"],
                        fingerprint,
                        row["created_at"],
                        row["updated_at"],
                        row["updated_at"],
                    ),
                )

        if safety_migrated is None:
            for row in rows:
                if row["memory_type"] != "safety":
                    continue
                case_id = str(uuid.uuid4())
                event_id = str(uuid.uuid4())
                summary = (
                    "由旧版抽象安全记忆迁移而来："
                    f"风险类别 {row['category']}，支持策略 {row['support_strategy']}。"
                )
                conn.execute(
                    """
                    INSERT INTO safety_cases(
                        id, child_id, status, primary_risk_category, highest_severity,
                        current_summary, support_strategy, opened_at, updated_at, resolved_at
                    ) VALUES(?, ?, 'monitoring', ?, 'historical', ?, ?, ?, ?, NULL)
                    """,
                    (
                        case_id,
                        row["child_id"],
                        row["category"],
                        summary,
                        row["support_strategy"],
                        row["created_at"],
                        row["updated_at"],
                    ),
                )
                conn.execute(
                    """
                    INSERT INTO safety_events(
                        id, case_id, child_id, turn_id, risk_category, severity,
                        detector, abstract_summary, created_at
                    ) VALUES(?, ?, ?, ?, ?, 'historical', 'migration', ?, ?)
                    """,
                    (
                        event_id,
                        case_id,
                        row["child_id"],
                        f"legacy-{row['id']}",
                        row["category"],
                        summary,
                        row["created_at"],
                    ),
                )

        # v9 migration immediately assigns an agent identity and rebuilds these blocks.

    @staticmethod
    def _clean_text(value, *, field: str, minimum: int, maximum: int) -> str:
        text = str(value or "").strip()
        if not minimum <= len(text) <= maximum:
            raise ValidationError(f"{field} must be {minimum}-{maximum} characters")
        if any(ord(char) < 32 for char in text):
            raise ValidationError(f"{field} contains control characters")
        return text

    def _hash_secret(
        self, secret: str, salt: bytes, *, scrypt_n: int | None = None
    ) -> bytes:
        return hashlib.scrypt(
            secret.encode("utf-8"),
            salt=salt,
            n=self.scrypt_n if scrypt_n is None else int(scrypt_n),
            r=8,
            p=1,
            dklen=32,
            maxmem=SCRYPT_MAXMEM_BYTES,
        )

    def _new_secret_hash(self, secret: str) -> tuple[bytes, bytes]:
        salt = secrets.token_bytes(16)
        return self._hash_secret(secret, salt), salt

    def _matches_secret(
        self,
        secret: str,
        expected: bytes,
        salt: bytes,
        *,
        scrypt_n: int | None = None,
    ) -> bool:
        candidate = self._hash_secret(secret, salt, scrypt_n=scrypt_n)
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
        matched_current = self._matches_secret(
            supplied, row[hash_column], row[salt_column]
        )
        matched_legacy = False
        if not matched_current and self.scrypt_n > SCRYPT_LEGACY_N:
            matched_legacy = self._matches_secret(
                supplied,
                row[hash_column],
                row[salt_column],
                scrypt_n=SCRYPT_LEGACY_N,
            )
        if matched_current or matched_legacy:
            if matched_legacy:
                upgraded_hash, upgraded_salt = self._new_secret_hash(supplied)
                conn.execute(
                    f"""
                    UPDATE {table}
                    SET {hash_column} = ?, {salt_column} = ?, failed_attempts = 0,
                        locked_until = NULL, updated_at = ?
                    WHERE id = ?
                    """,
                    (upgraded_hash, upgraded_salt, now, row["id"]),
                )
                return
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
        age: int | None = None,
        avatar_image: bytes | None = None,
        avatar_image_mime: str | None = None,
    ) -> dict:
        if parent_identity.role != "parent":
            raise AuthorizationError("parent authentication is required")
        name = self._clean_text(display_name, field="child display name", minimum=1, maximum=24)
        avatar_value = self._clean_text(avatar or "🙂", field="avatar", minimum=1, maximum=16)
        age_value = self._validate_child_age(age)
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
                    avatar_image_mime, age, created_at, updated_at
                ) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                    age_value,
                    now,
                    now,
                ),
            )
        return {
            "child_id": child_id,
            "display_name": name,
            "avatar": avatar_value,
            "age": age_value,
            "age_band": self._age_band(age_value),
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

    @staticmethod
    def _validate_child_age(age: int | None) -> int | None:
        if age in (None, ""):
            return None
        try:
            value = int(age)
        except (TypeError, ValueError) as exc:
            raise ValidationError("child age must be 6-12") from exc
        if not 6 <= value <= 12:
            raise ValidationError("child age must be 6-12")
        return value

    @staticmethod
    def _age_band(age: int | None) -> str:
        if age is None:
            return "6-12"
        return "6-8" if int(age) <= 8 else "9-12"

    def child_settings_for_child(self, child_id: str) -> dict:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT id, age FROM child_profiles WHERE id = ? AND active = 1",
                (str(child_id or ""),),
            ).fetchone()
            if row is None:
                raise AuthorizationError("child profile was not found")
            return {"child_id": row["id"], "age": row["age"], "age_band": self._age_band(row["age"])}

    def get_child_usage(self, child_id: str, *, now: int | None = None) -> dict:
        current = int(time.time()) if now is None else int(now)
        usage_date = time.strftime("%Y-%m-%d", time.localtime(current))
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM child_usage_daily WHERE child_id = ? AND usage_date = ?",
                (str(child_id or ""), usage_date),
            ).fetchone()
        if row is None:
            return {"child_id": str(child_id or ""), "usage_date": usage_date, "chat_turns": 0, "blocked_turns": 0, "last_blocked_at": None}
        return dict(row)

    def consume_child_chat_turn(
        self, child_id: str, *, limit: int, now: int | None = None
    ) -> dict:
        current = int(time.time()) if now is None else int(now)
        usage_date = time.strftime("%Y-%m-%d", time.localtime(current))
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO child_usage_daily(child_id, usage_date, chat_turns, blocked_turns, last_blocked_at, updated_at)
                VALUES(?, ?, 0, 0, NULL, ?)
                ON CONFLICT(child_id, usage_date) DO NOTHING
                """,
                (str(child_id or ""), usage_date, current),
            )
            row = conn.execute(
                "SELECT * FROM child_usage_daily WHERE child_id = ? AND usage_date = ?",
                (str(child_id or ""), usage_date),
            ).fetchone()
            if int(row["chat_turns"]) >= int(limit):
                conn.execute(
                    "UPDATE child_usage_daily SET blocked_turns = blocked_turns + 1, last_blocked_at = ?, updated_at = ? WHERE child_id = ? AND usage_date = ?",
                    (current, current, str(child_id or ""), usage_date),
                )
                return {"allowed": False, **dict(row), "usage_date": usage_date, "blocked_turns": int(row["blocked_turns"]) + 1, "limit": int(limit)}
            conn.execute(
                "UPDATE child_usage_daily SET chat_turns = chat_turns + 1, updated_at = ? WHERE child_id = ? AND usage_date = ?",
                (current, str(child_id or ""), usage_date),
            )
            return {"allowed": True, **dict(row), "usage_date": usage_date, "chat_turns": int(row["chat_turns"]) + 1, "limit": int(limit)}

    def usage_limit_for_child(self, child_id: str) -> int:
        settings = self.child_settings_for_child(child_id)
        return 30 if settings["age_band"] == "6-8" else 50

    def get_child_protection_for_parent(
        self, parent_identity: AuthenticatedIdentity, child_id: str
    ) -> dict:
        with self._connect() as conn:
            self._require_parent_child(conn, parent_identity, child_id)
        settings = self.child_settings_for_child(child_id)
        usage = self.get_child_usage(child_id)
        limit = self.usage_limit_for_child(child_id)
        return {
            "child_id": child_id,
            "age": settings["age"],
            "age_band": settings["age_band"],
            "minor_mode": True,
            "daily_chat_limit": limit,
            "usage": usage,
        }

    def update_child(
        self,
        parent_identity: AuthenticatedIdentity,
        child_id: str,
        *,
        display_name: str,
        avatar: str,
        age: int | None = None,
        access_code: str | None = None,
        change_avatar_image: bool = False,
        avatar_image: bytes | None = None,
        avatar_image_mime: str | None = None,
    ) -> dict:
        if parent_identity.role != "parent":
            raise AuthorizationError("parent authentication is required")
        name = self._clean_text(display_name, field="child display name", minimum=1, maximum=24)
        avatar_value = self._clean_text(avatar or "🙂", field="avatar", minimum=1, maximum=16)
        age_value = self._validate_child_age(age)
        code_hash = None
        code_salt = None
        if access_code is not None:
            code = str(access_code or "")
            if not _CHILD_CODE_RE.fullmatch(code):
                raise ValidationError("child access code must contain 4-12 digits")
            code_hash, code_salt = self._new_secret_hash(code)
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
                    SET display_name = ?, avatar = ?, age = ?, avatar_image = ?,
                        avatar_image_mime = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (name, avatar_value, age_value, image_value, image_mime, now, child_id),
                )
            else:
                conn.execute(
                    """
                    UPDATE child_profiles
                    SET display_name = ?, avatar = ?, age = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (name, avatar_value, age_value, now, child_id),
                )
            if code_hash is not None and code_salt is not None:
                conn.execute(
                    """
                    UPDATE child_profiles
                    SET access_code_hash = ?, access_code_salt = ?,
                        failed_attempts = 0, locked_until = NULL, updated_at = ?
                    WHERE id = ?
                    """,
                    (code_hash, code_salt, now, child_id),
                )
                conn.execute(
                    "DELETE FROM auth_sessions WHERE role = 'child' AND child_id = ?",
                    (child_id,),
                )
            row = conn.execute(
                """
                SELECT id, display_name, avatar, age, active, created_at, updated_at,
                       avatar_image IS NOT NULL AS has_avatar_image
                FROM child_profiles WHERE id = ?
                """,
                (child_id,),
            ).fetchone()
        return {
            "child_id": row["id"],
            "display_name": row["display_name"],
            "avatar": row["avatar"],
            "age": row["age"],
            "age_band": self._age_band(row["age"]),
            "has_avatar_image": bool(row["has_avatar_image"]),
            "active": bool(row["active"]),
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def list_children(self, household_id: str) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, display_name, avatar, age, active, created_at, updated_at,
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
                "age": row["age"],
                "age_band": self._age_band(row["age"]),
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
                "age": child["age"],
                "age_band": child["age_band"],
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
        columns = {
            row["name"]
            for row in conn.execute("PRAGMA table_info(hot_context_messages)").fetchall()
        }
        if "turn_id" not in columns:
            rows = conn.execute(
                "SELECT id FROM hot_context_messages WHERE child_id = ? ORDER BY id DESC LIMIT ?",
                (child_id, message_limit),
            ).fetchall()
            return [str(row["id"]) for row in reversed(rows)]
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
            # 注入时间戳到 user/assistant 消息前面（UTC+8）
            ts = row["created_at"] if "created_at" in row.keys() else None
            if ts and message.get("role") in ("user", "assistant"):
                content = message.get("content", "")
                if isinstance(content, str) and content:
                    try:
                        from datetime import datetime, timezone, timedelta
                        dt = datetime.fromtimestamp(int(ts), tz=timezone(timedelta(hours=8)))
                        tag = dt.strftime("[%m-%d %H:%M]")
                        # 避免重复注入
                        if not content.startswith("["):
                            message["content"] = f"{tag} {content}"
                    except (ValueError, TypeError, OSError):
                        pass
            messages.append(message)
        return messages

    def load_hot_context(self, child_id: str, *, limit: int = 20) -> list[dict]:
        message_limit = max(1, min(int(limit), 100))
        child_key = str(child_id or "")
        with self._connect() as conn:
            columns = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(hot_context_messages)").fetchall()
            }
            if "turn_id" not in columns:
                rows = conn.execute(
                    "SELECT role, content FROM hot_context_messages WHERE child_id = ? ORDER BY id DESC LIMIT ?",
                    (child_key, message_limit),
                ).fetchall()
                return [{"role": row["role"], "content": row["content"]} for row in reversed(rows)]
            kept_turn_ids = self._recent_hot_context_turn_ids(
                conn, child_key, message_limit
            )
            if not kept_turn_ids:
                return []
            placeholders = ",".join("?" for _ in kept_turn_ids)
            rows = conn.execute(
                f"""
                SELECT role, content, message_json, created_at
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
                    SELECT role, content, message_json, created_at
                    FROM hot_context_messages
                    WHERE child_id = ? AND turn_id NOT IN ({placeholders})
                    ORDER BY id
                    """,
                    (child_key, *kept_turn_ids),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT role, content, message_json, created_at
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
                SELECT role, content, message_json, created_at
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

    @staticmethod
    def _agent_block_key(value: str) -> str:
        selected = str(value or "")
        if selected not in AGENT_MEMORY_BLOCK_KEYS:
            raise ValidationError("invalid agent memory block")
        return selected

    @staticmethod
    def _agent_experience_mode(value: str | None, block_key: str) -> str:
        if value is None or value == "":
            return "self_pattern" if block_key == "inner_echo" else "observed"
        selected = str(value)
        if selected not in AGENT_MEMORY_EXPERIENCE_MODES:
            raise ValidationError("invalid agent memory experience mode")
        return selected

    @staticmethod
    def _agent_memory_content(value) -> str:
        if not isinstance(value, str):
            raise ValidationError("agent memory content must be text")
        content = " ".join(value.split())
        if not 1 <= len(content) <= 500:
            raise ValidationError("agent memory content must be 1-500 characters")
        if any(ord(char) < 32 for char in content):
            raise ValidationError("agent memory content contains control characters")
        return content

    def _create_agent_identity_conn(
        self, conn, child_id: str, *, origin: str = "model"
    ) -> str:
        agent_id = f"agent-{uuid.uuid4().hex[:12]}"
        now = int(time.time())
        conn.execute(
            """
            INSERT INTO agent_memory_agents(
                agent_id, child_id, origin, status, created_at, last_seen_at
            ) VALUES(?, ?, ?, 'active', ?, ?)
            """,
            (agent_id, child_id, origin, now, now),
        )
        for block_key in AGENT_MEMORY_BLOCK_KEYS:
            conn.execute(
                """
                INSERT INTO agent_memory_blocks(
                    child_id, agent_id, block_key, value, chars_limit, version, updated_at
                ) VALUES(?, ?, ?, '', ?, 1, ?)
                """,
                (child_id, agent_id, block_key, AGENT_MEMORY_BLOCK_LIMITS[block_key], now),
            )
        conn.execute(
            """
            INSERT INTO agent_memory_current(child_id, agent_id, updated_at)
            VALUES(?, ?, ?)
            ON CONFLICT(child_id) DO UPDATE SET
                agent_id = excluded.agent_id,
                updated_at = excluded.updated_at
            """,
            (child_id, agent_id, now),
        )
        return agent_id

    def _ensure_current_agent_id(self, conn, child_id: str) -> str:
        row = conn.execute(
            """
            SELECT agent_id FROM agent_memory_current WHERE child_id = ?
            """,
            (child_id,),
        ).fetchone()
        if row is not None:
            return row["agent_id"]
        return self._create_agent_identity_conn(conn, child_id, origin="system")

    def _resolve_agent_id_conn(
        self,
        conn,
        child_id: str,
        agent_id: str | None = None,
        *,
        make_current: bool = True,
    ) -> str:
        requested = str(agent_id or "").strip()
        if requested in ("", "current"):
            return self._ensure_current_agent_id(conn, child_id)
        if requested == "new":
            return self._create_agent_identity_conn(conn, child_id, origin="model")
        row = conn.execute(
            """
            SELECT agent_id FROM agent_memory_agents
            WHERE child_id = ? AND agent_id = ? AND status = 'active'
            """,
            (child_id, requested),
        ).fetchone()
        if row is None:
            raise ValidationError("unknown agent_id for this child")
        now = int(time.time())
        conn.execute(
            """
            UPDATE agent_memory_agents SET last_seen_at = ? WHERE agent_id = ?
            """,
            (now, requested),
        )
        if make_current:
            conn.execute(
                """
                INSERT INTO agent_memory_current(child_id, agent_id, updated_at)
                VALUES(?, ?, ?)
                ON CONFLICT(child_id) DO UPDATE SET
                    agent_id = excluded.agent_id,
                    updated_at = excluded.updated_at
                """,
                (child_id, requested, now),
            )
        return requested

    def _ensure_agent_memory_blocks(
        self, conn, child_id: str, agent_id: str | None = None
    ) -> str:
        selected_agent = agent_id or self._ensure_current_agent_id(conn, child_id)
        now = int(time.time())
        for block_key in AGENT_MEMORY_BLOCK_KEYS:
            conn.execute(
                """
                INSERT OR IGNORE INTO agent_memory_blocks(
                    child_id, agent_id, block_key, value, chars_limit, version, updated_at
                ) VALUES(?, ?, ?, '', ?, 1, ?)
                """,
                (child_id, selected_agent, block_key, AGENT_MEMORY_BLOCK_LIMITS[block_key], now),
            )
        return selected_agent

    def list_agent_memory_agents(self, child_id: str) -> list[dict]:
        with self._connect() as conn:
            current = self._ensure_current_agent_id(conn, str(child_id or ""))
            rows = conn.execute(
                """
                SELECT a.*, COUNT(i.id) AS memory_count
                FROM agent_memory_agents a
                LEFT JOIN agent_memory_items i
                  ON i.agent_id = a.agent_id AND i.status != 'archived'
                WHERE a.child_id = ?
                GROUP BY a.agent_id
                ORDER BY a.last_seen_at DESC, a.created_at DESC
                """,
                (str(child_id or ""),),
            ).fetchall()
        return [
            {
                "agent_id": row["agent_id"],
                "origin": row["origin"],
                "status": row["status"],
                "created_at": row["created_at"],
                "last_seen_at": row["last_seen_at"],
                "memory_count": row["memory_count"],
                "is_current": row["agent_id"] == current,
            }
            for row in rows
        ]

    def _record_block_revision(
        self,
        conn,
        child_id: str,
        agent_id: str,
        block_key: str,
        version: int,
        value: str,
        reason: str,
    ) -> None:
        conn.execute(
            """
            INSERT INTO agent_memory_block_revisions(
                id, child_id, agent_id, block_key, version, value, reason, created_at
            ) VALUES(?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                str(uuid.uuid4()),
                child_id,
                agent_id,
                block_key,
                version,
                value,
                reason,
                int(time.time()),
            ),
        )

    def _enqueue_memory_job_conn(
        self, conn, child_id: str, job_type: str, payload: dict
    ) -> str:
        if job_type not in MEMORY_JOB_TYPES:
            raise ValidationError("invalid memory job type")
        ciphertext, nonce, key_id = self._encrypt_sensitive(payload)
        job_id = str(uuid.uuid4())
        now = int(time.time())
        conn.execute(
            """
            INSERT INTO memory_jobs(
                id, child_id, job_type, payload_ciphertext, payload_nonce,
                payload_key_id, status, attempts, created_at, updated_at
            ) VALUES(?, ?, ?, ?, ?, ?, 'pending', 0, ?, ?)
            """,
            (job_id, child_id, job_type, ciphertext, nonce, key_id, now, now),
        )
        return job_id

    def _set_agent_block_value_conn(
        self,
        conn,
        child_id: str,
        agent_id: str,
        block_key: str,
        value: str,
        *,
        reason: str,
    ) -> dict:
        limit = AGENT_MEMORY_BLOCK_LIMITS[block_key]
        if len(value) > limit:
            raise ValidationError(f"{block_key} block exceeds {limit} characters")
        row = conn.execute(
            """
            SELECT version FROM agent_memory_blocks
            WHERE child_id = ? AND agent_id = ? AND block_key = ?
            """,
            (child_id, agent_id, block_key),
        ).fetchone()
        if row is None:
            self._ensure_agent_memory_blocks(conn, child_id, agent_id)
            row = conn.execute(
                """
                SELECT version FROM agent_memory_blocks
                WHERE child_id = ? AND agent_id = ? AND block_key = ?
                """,
                (child_id, agent_id, block_key),
            ).fetchone()
        version = int(row["version"]) + 1
        now = int(time.time())
        conn.execute(
            """
            UPDATE agent_memory_blocks
            SET value = ?, version = ?, updated_at = ?
            WHERE child_id = ? AND agent_id = ? AND block_key = ?
            """,
            (value, version, now, child_id, agent_id, block_key),
        )
        self._record_block_revision(
            conn, child_id, agent_id, block_key, version, value, reason
        )
        return {
            "child_id": child_id,
            "agent_id": agent_id,
            "block_key": block_key,
            "value": value,
            "chars_limit": limit,
            "chars_current": len(value),
            "version": version,
            "updated_at": now,
        }

    def _append_agent_memory_to_block_conn(
        self, conn, child_id: str, agent_id: str, block_key: str, content: str
    ) -> str:
        self._ensure_agent_memory_blocks(conn, child_id, agent_id)
        row = conn.execute(
            """
            SELECT value, chars_limit, version FROM agent_memory_blocks
            WHERE child_id = ? AND agent_id = ? AND block_key = ?
            """,
            (child_id, agent_id, block_key),
        ).fetchone()
        line = f"- {content}"
        value = row["value"]
        candidate = f"{value}\n{line}" if value else line
        if line in value:
            return "visible"
        if len(candidate) <= int(row["chars_limit"]):
            self._set_agent_block_value_conn(
                conn,
                child_id,
                agent_id,
                block_key,
                candidate,
                reason="memory_insert",
            )
            return "visible"
        self._enqueue_memory_job_conn(
            conn,
            child_id,
            "block_compress",
            {"agent_id": agent_id, "block_key": block_key, "reason": "block_full"},
        )
        return "pending_compression"

    def _remove_agent_memory_from_block_conn(
        self, conn, child_id: str, agent_id: str, block_key: str, content: str
    ) -> None:
        row = conn.execute(
            """
            SELECT value FROM agent_memory_blocks
            WHERE child_id = ? AND agent_id = ? AND block_key = ?
            """,
            (child_id, agent_id, block_key),
        ).fetchone()
        if row is None:
            return
        line = f"- {content}"
        lines = [item for item in row["value"].splitlines() if item != line]
        self._set_agent_block_value_conn(
            conn,
            child_id,
            agent_id,
            block_key,
            "\n".join(lines),
            reason="memory_archive",
        )

    def _rebuild_agent_memory_blocks(
        self, conn, child_id: str, *, reason: str, agent_id: str | None = None
    ) -> None:
        selected_agent = self._ensure_agent_memory_blocks(conn, child_id, agent_id)
        for block_key in AGENT_MEMORY_BLOCK_KEYS:
            rows = conn.execute(
                """
                SELECT content FROM agent_memory_items
                WHERE child_id = ? AND agent_id = ? AND block_key = ? AND status = 'active'
                ORDER BY salience DESC, last_confirmed_at DESC, updated_at DESC, id
                """,
                (child_id, selected_agent, block_key),
            ).fetchall()
            value = ""
            omitted = False
            for row in rows:
                line = f"- {row['content']}"
                candidate = f"{value}\n{line}" if value else line
                if len(candidate) > AGENT_MEMORY_BLOCK_LIMITS[block_key]:
                    omitted = True
                    continue
                value = candidate
            self._set_agent_block_value_conn(
                conn, child_id, selected_agent, block_key, value, reason=reason
            )
            if omitted:
                self._enqueue_memory_job_conn(
                    conn,
                    child_id,
                    "block_compress",
                    {"agent_id": selected_agent, "block_key": block_key, "reason": reason},
                )

    @staticmethod
    def _agent_memory_item_dict(row: sqlite3.Row) -> dict:
        return {
            "memory_id": row["id"],
            "agent_id": row["agent_id"],
            "block_key": row["block_key"],
            "content": row["content"],
            "experience_mode": row["experience_mode"],
            "salience": row["salience"],
            "confidence": row["confidence"],
            "source_turn_id": row["source_turn_id"],
            "status": row["status"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "last_confirmed_at": row["last_confirmed_at"],
            "superseded_by": row["superseded_by"],
        }

    def insert_agent_memory(
        self,
        child_id: str,
        *,
        block_key: str,
        content: str,
        experience_mode: str | None = None,
        salience: int = 3,
        confidence: str = "medium",
        source_turn_id: str | None = None,
        agent_id: str | None = None,
    ) -> dict:
        selected_block = self._agent_block_key(block_key)
        clean_content = self._agent_memory_content(content)
        selected_mode = self._agent_experience_mode(experience_mode, selected_block)
        selected_salience = max(1, min(int(salience), 5))
        if confidence not in ("low", "medium", "high"):
            raise ValidationError("invalid agent memory confidence")
        fingerprint = self._memory_fingerprint(
            "agent", selected_block, clean_content
        )
        now = int(time.time())
        child_key = str(child_id or "")
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            child = conn.execute(
                "SELECT 1 FROM child_profiles WHERE id = ? AND active = 1",
                (child_key,),
            ).fetchone()
            if child is None:
                raise AuthorizationError("active child profile is required")
            selected_agent = self._resolve_agent_id_conn(conn, child_key, agent_id)
            self._ensure_agent_memory_blocks(conn, child_key, selected_agent)
            existing = conn.execute(
                """
                SELECT * FROM agent_memory_items
                WHERE child_id = ? AND agent_id = ? AND fingerprint = ?
                """,
                (child_key, selected_agent, fingerprint),
            ).fetchone()
            if existing is not None:
                conn.execute(
                    """
                    UPDATE agent_memory_items
                    SET status = 'active', salience = ?, confidence = ?,
                        source_turn_id = COALESCE(?, source_turn_id),
                        updated_at = ?, last_confirmed_at = ?
                    WHERE id = ?
                    """,
                    (
                        selected_salience,
                        confidence,
                        source_turn_id,
                        now,
                        now,
                        existing["id"],
                    ),
                )
                memory_id = existing["id"]
                block_status = "visible"
            else:
                memory_id = str(uuid.uuid4())
                conn.execute(
                    """
                    INSERT INTO agent_memory_items(
                        id, child_id, agent_id, block_key, content, experience_mode, salience,
                        confidence, source_turn_id, status, fingerprint, created_at,
                        updated_at, last_confirmed_at
                    ) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, 'active', ?, ?, ?, ?)
                    """,
                    (
                        memory_id,
                        child_key,
                        selected_agent,
                        selected_block,
                        clean_content,
                        selected_mode,
                        selected_salience,
                        confidence,
                        source_turn_id,
                        fingerprint,
                        now,
                        now,
                        now,
                    ),
                )
                block_status = self._append_agent_memory_to_block_conn(
                    conn, child_key, selected_agent, selected_block, clean_content
                )
            row = conn.execute(
                "SELECT * FROM agent_memory_items WHERE id = ?", (memory_id,)
            ).fetchone()
        self._secure_database_files()
        result = self._agent_memory_item_dict(row)
        result["block_status"] = block_status
        return result

    def replace_agent_memory(
        self, child_id: str, memory_id: str, *, content: str
    ) -> dict:
        clean_content = self._agent_memory_content(content)
        child_key = str(child_id or "")
        now = int(time.time())
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                """
                SELECT * FROM agent_memory_items
                WHERE id = ? AND child_id = ? AND status = 'active'
                """,
                (str(memory_id or ""), child_key),
            ).fetchone()
            if row is None:
                raise AuthorizationError("active agent memory was not found")
            selected_agent = self._resolve_agent_id_conn(
                conn, child_key, row["agent_id"]
            )
            fingerprint = self._memory_fingerprint(
                "agent", row["block_key"], clean_content
            )
            duplicate = conn.execute(
                """
                SELECT id FROM agent_memory_items
                WHERE child_id = ? AND agent_id = ? AND fingerprint = ? AND id != ?
                """,
                (child_key, selected_agent, fingerprint, memory_id),
            ).fetchone()
            if duplicate is not None:
                raise ValidationError("an equivalent agent memory already exists")
            conn.execute(
                """
                UPDATE agent_memory_items
                SET content = ?, fingerprint = ?, updated_at = ?, last_confirmed_at = ?
                WHERE id = ?
                """,
                (clean_content, fingerprint, now, now, memory_id),
            )
            self._remove_agent_memory_from_block_conn(
                conn, child_key, selected_agent, row["block_key"], row["content"]
            )
            self._append_agent_memory_to_block_conn(
                conn, child_key, selected_agent, row["block_key"], clean_content
            )
            updated = conn.execute(
                "SELECT * FROM agent_memory_items WHERE id = ?", (memory_id,)
            ).fetchone()
        return self._agent_memory_item_dict(updated)

    def archive_agent_memory(self, child_id: str, memory_id: str) -> dict:
        child_key = str(child_id or "")
        now = int(time.time())
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                """
                SELECT * FROM agent_memory_items
                WHERE id = ? AND child_id = ? AND status = 'active'
                """,
                (str(memory_id or ""), child_key),
            ).fetchone()
            if row is None:
                raise AuthorizationError("active agent memory was not found")
            selected_agent = self._resolve_agent_id_conn(
                conn, child_key, row["agent_id"]
            )
            conn.execute(
                """
                UPDATE agent_memory_items
                SET status = 'archived', updated_at = ?
                WHERE id = ?
                """,
                (now, memory_id),
            )
            self._remove_agent_memory_from_block_conn(
                conn, child_key, selected_agent, row["block_key"], row["content"]
            )
            archived = conn.execute(
                "SELECT * FROM agent_memory_items WHERE id = ?", (memory_id,)
            ).fetchone()
        return self._agent_memory_item_dict(archived)

    def rethink_agent_memory_block(
        self,
        child_id: str,
        block_key: str,
        value: str,
        *,
        reason: str = "agent_rethink",
        agent_id: str | None = None,
    ) -> dict:
        selected_block = self._agent_block_key(block_key)
        if not isinstance(value, str):
            raise ValidationError("agent memory block value must be text")
        clean_value = value.strip()
        limit = AGENT_MEMORY_BLOCK_LIMITS[selected_block]
        if len(clean_value) > limit:
            raise ValidationError(f"{selected_block} block exceeds {limit} characters")
        child_key = str(child_id or "")
        now = int(time.time())
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            child = conn.execute(
                "SELECT 1 FROM child_profiles WHERE id = ? AND active = 1",
                (child_key,),
            ).fetchone()
            if child is None:
                raise AuthorizationError("active child profile is required")
            selected_agent = self._resolve_agent_id_conn(conn, child_key, agent_id)
            self._ensure_agent_memory_blocks(conn, child_key, selected_agent)
            conn.execute(
                """
                UPDATE agent_memory_items
                SET status = 'compressed', updated_at = ?
                WHERE child_id = ? AND agent_id = ? AND block_key = ? AND status = 'active'
                """,
                (now, child_key, selected_agent, selected_block),
            )
            block = self._set_agent_block_value_conn(
                conn, child_key, selected_agent, selected_block, clean_value, reason=reason
            )
        return block

    def get_agent_memory_blocks(
        self, child_id: str, *, agent_id: str | None = None
    ) -> list[dict]:
        child_key = str(child_id or "")
        with self._connect() as conn:
            selected_agent = self._resolve_agent_id_conn(
                conn, child_key, agent_id, make_current=agent_id is None
            )
            self._ensure_agent_memory_blocks(conn, child_key, selected_agent)
            rows = conn.execute(
                """
                SELECT * FROM agent_memory_blocks
                WHERE child_id = ? AND agent_id = ?
                ORDER BY CASE block_key
                    WHEN 'person' THEN 0
                    WHEN 'shared_story' THEN 1
                    ELSE 2
                END
                """,
                (child_key, selected_agent),
            ).fetchall()
        return [
            {
                "block_key": row["block_key"],
                "agent_id": row["agent_id"],
                "description": AGENT_MEMORY_BLOCK_DESCRIPTIONS[row["block_key"]],
                "value": row["value"],
                "chars_current": len(row["value"]),
                "chars_limit": row["chars_limit"],
                "version": row["version"],
                "updated_at": row["updated_at"],
            }
            for row in rows
        ]

    def list_agent_memory_blocks_for_parent(
        self, parent_identity: AuthenticatedIdentity, child_id: str
    ) -> list[dict]:
        with self._connect() as conn:
            self._require_parent_child(conn, parent_identity, child_id)
        return self.get_agent_memory_blocks(child_id)

    def list_agent_memory_agents_for_parent(
        self, parent_identity: AuthenticatedIdentity, child_id: str
    ) -> list[dict]:
        with self._connect() as conn:
            self._require_parent_child(conn, parent_identity, child_id)
        return self.list_agent_memory_agents(child_id)

    def list_agent_memory_items_for_parent(
        self, parent_identity: AuthenticatedIdentity, child_id: str
    ) -> list[dict]:
        with self._connect() as conn:
            self._require_parent_child(conn, parent_identity, child_id)
            rows = conn.execute(
                """
                SELECT * FROM agent_memory_items
                WHERE child_id = ? AND status = 'active'
                ORDER BY block_key, salience DESC, updated_at DESC, id
                LIMIT 200
                """,
                (str(child_id or ""),),
            ).fetchall()
        return [self._agent_memory_item_dict(row) for row in rows]

    def _parent_memory_item_child(
        self, conn, parent_identity: AuthenticatedIdentity, memory_id: str
    ) -> str:
        row = conn.execute(
            "SELECT child_id FROM agent_memory_items WHERE id = ?",
            (str(memory_id or ""),),
        ).fetchone()
        if row is None:
            raise AuthorizationError("agent memory was not found")
        self._require_parent_child(conn, parent_identity, row["child_id"])
        return row["child_id"]

    def replace_agent_memory_for_parent(
        self, parent_identity: AuthenticatedIdentity, memory_id: str, *, content: str
    ) -> dict:
        with self._connect() as conn:
            child_id = self._parent_memory_item_child(
                conn, parent_identity, memory_id
            )
        return self.replace_agent_memory(child_id, memory_id, content=content)

    def archive_agent_memory_for_parent(
        self, parent_identity: AuthenticatedIdentity, memory_id: str
    ) -> dict:
        with self._connect() as conn:
            child_id = self._parent_memory_item_child(
                conn, parent_identity, memory_id
            )
        return self.archive_agent_memory(child_id, memory_id)

    def render_agent_memory_blocks(self, child_id: str) -> str:
        blocks = self.get_agent_memory_blocks(child_id)
        current_agent = blocks[0]["agent_id"] if blocks else ""
        agents = self.list_agent_memory_agents(child_id)
        known_agents = ", ".join(agent["agent_id"] for agent in agents)
        rendered = [
            "<memory_blocks>",
            "<agent_identity>",
            f"<current_agent_id>{xml_escape(current_agent)}</current_agent_id>",
            f"<known_agent_ids>{xml_escape(known_agents)}</known_agent_ids>",
            "<instruction>写入记忆时默认沿用 current_agent_id；只有明确决定开启新的连续性时才传 agent_id='new'；如需认领旧连续性，传 known_agent_ids 中已有的 agent_id。</instruction>",
            "</agent_identity>",
        ]
        for block in blocks:
            key = block["block_key"]
            rendered.extend(
                [
                    f"<{key}>",
                    f"<description>{xml_escape(block['description'])}</description>",
                    "<metadata>",
                    f"- chars_current={block['chars_current']}",
                    f"- chars_limit={block['chars_limit']}",
                    "</metadata>",
                    f"<value>{xml_escape(block['value'])}</value>",
                    f"</{key}>",
                ]
            )
        rendered.append("</memory_blocks>")
        return "\n".join(rendered)

    def recall_agent_memory_items(
        self,
        child_id: str,
        *,
        query: str = "",
        block_key: str | None = None,
        agent_id: str | None = None,
        limit: int = 10,
    ) -> list[dict]:
        memory_limit = max(1, min(int(limit), 20))
        child_key = str(child_id or "")
        with self._connect() as conn:
            selected_agent = self._resolve_agent_id_conn(
                conn, child_key, agent_id, make_current=agent_id is None
            )
            params = [child_key, selected_agent]
        block_filter = ""
        if block_key:
            block_filter = "AND block_key = ?"
            params.append(self._agent_block_key(block_key))
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT * FROM agent_memory_items
                WHERE child_id = ? AND agent_id = ? AND status IN ('active', 'compressed') {block_filter}
                ORDER BY status, salience DESC, updated_at DESC, id
                LIMIT 200
                """,
                params,
            ).fetchall()
        terms = self._search_terms(str(query or ""))
        if not terms:
            selected = rows[:memory_limit]
        else:
            scored = []
            for index, row in enumerate(rows):
                searchable = " ".join(
                    str(row[key] or "").lower()
                    for key in ("block_key", "content", "experience_mode")
                )
                score = sum(1 for term in terms if term in searchable)
                if score:
                    scored.append((score, -index, row))
            selected = [item[2] for item in sorted(scored, reverse=True)[:memory_limit]]
        return [self._agent_memory_item_dict(row) for row in selected]

    def list_agent_memory_revisions_for_parent(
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
                SELECT * FROM agent_memory_block_revisions
                WHERE child_id = ?
                ORDER BY created_at DESC, version DESC
                LIMIT 100
                """,
                (str(child_id or ""),),
            ).fetchall()
        return [
            {
                "revision_id": row["id"],
                "agent_id": row["agent_id"],
                "block_key": row["block_key"],
                "version": row["version"],
                "value": row["value"],
                "reason": row["reason"],
                "created_at": row["created_at"],
            }
            for row in rows
        ]

    def enqueue_memory_job(self, child_id: str, job_type: str, payload: dict) -> str:
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            job_id = self._enqueue_memory_job_conn(conn, child_id, job_type, payload)
        self._secure_database_files()
        return job_id

    def list_pending_memory_jobs(self, *, limit: int = 10) -> list[dict]:
        stale_before = int(time.time()) - MEMORY_JOB_STALE_RUNNING_SECONDS
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, child_id, job_type, payload_ciphertext, payload_nonce,
                       payload_key_id, attempts
                FROM memory_jobs
                WHERE (status IN ('pending', 'failed')
                       AND attempts < ?)
                   OR (status = 'running' AND updated_at < ?)
                ORDER BY created_at
                LIMIT ?
                """,
                (
                    MEMORY_JOB_MAX_ATTEMPTS,
                    stale_before,
                    max(1, min(int(limit), 50)),
                ),
            ).fetchall()
        return [
            {
                "job_id": row["id"],
                "child_id": row["child_id"],
                "job_type": row["job_type"],
                "payload": self._decrypt_sensitive(
                    row["payload_ciphertext"], row["payload_nonce"]
                ),
                "attempts": row["attempts"],
            }
            for row in rows
        ]

    def mark_memory_job_running(self, job_id: str) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE memory_jobs
                SET status = 'running', attempts = attempts + 1, updated_at = ?
                WHERE id = ?
                """,
                (int(time.time()), str(job_id or "")),
            )

    def complete_memory_job(self, job_id: str) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE memory_jobs
                SET status = 'done', last_error = NULL, updated_at = ?
                WHERE id = ?
                """,
                (int(time.time()), str(job_id or "")),
            )

    def fail_memory_job(self, job_id: str, error: str) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE memory_jobs
                SET status = 'failed', last_error = ?, updated_at = ?
                WHERE id = ?
                """,
                (str(error or "")[:500], int(time.time()), str(job_id or "")),
            )

    @staticmethod
    def _safety_text(value, *, field: str, maximum: int = 20_000) -> str:
        if not isinstance(value, str):
            raise ValidationError(f"{field} must be text")
        text = value.strip()
        if not text:
            raise ValidationError(f"{field} must not be empty")
        if len(text) > maximum:
            raise ValidationError(f"{field} is too long")
        return text

    def create_safety_assessment(
        self, child_id: str, *, turn_id: str, source_text: str
    ) -> dict:
        child_key = str(child_id or "")
        turn_key = str(turn_id or "").strip()
        if not turn_key or len(turn_key) > 200:
            raise ValidationError("safety assessment turn_id is invalid")
        source = self._safety_text(source_text, field="safety source")
        ciphertext, nonce, key_id = self._encrypt_sensitive({"text": source})
        now = int(time.time())
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            child = conn.execute(
                "SELECT 1 FROM child_profiles WHERE id = ? AND active = 1",
                (child_key,),
            ).fetchone()
            if child is None:
                raise AuthorizationError("active child profile is required")
            existing = conn.execute(
                "SELECT * FROM safety_assessments WHERE turn_id = ?",
                (turn_key,),
            ).fetchone()
            if existing is None:
                assessment_id = str(uuid.uuid4())
                conn.execute(
                    """
                    INSERT INTO safety_assessments(
                        id, child_id, turn_id, encrypted_source, source_nonce,
                        source_key_id, status, attempts, created_at
                    ) VALUES(?, ?, ?, ?, ?, ?, 'pending', 0, ?)
                    """,
                    (
                        assessment_id,
                        child_key,
                        turn_key,
                        ciphertext,
                        nonce,
                        key_id,
                        now,
                    ),
                )
            else:
                assessment_id = existing["id"]
            row = conn.execute(
                "SELECT * FROM safety_assessments WHERE id = ?", (assessment_id,)
            ).fetchone()
        self._secure_database_files()
        return self._safety_assessment_dict(row)

    @staticmethod
    def _safety_assessment_dict(row: sqlite3.Row) -> dict:
        return {
            "assessment_id": row["id"],
            "child_id": row["child_id"],
            "turn_id": row["turn_id"],
            "status": row["status"],
            "severity": row["severity"],
            "risk_category": row["risk_category"],
            "support_strategy": row["support_strategy"],
            "event_id": row["event_id"],
            "attempts": row["attempts"],
            "last_error": row["last_error"],
            "created_at": row["created_at"],
            "processed_at": row["processed_at"],
        }

    def get_safety_assessment_source(self, assessment_id: str) -> str:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT encrypted_source, source_nonce FROM safety_assessments
                WHERE id = ?
                """,
                (str(assessment_id or ""),),
            ).fetchone()
        if row is None or row["encrypted_source"] is None:
            raise AuthorizationError("pending safety assessment source was not found")
        payload = self._decrypt_sensitive(row["encrypted_source"], row["source_nonce"])
        return self._safety_text(payload.get("text"), field="safety source")

    @staticmethod
    def _severity_rank(severity: str) -> int:
        return {
            "none": 0,
            "historical": 1,
            "possible": 2,
            "clear": 3,
            "urgent": 4,
        }.get(severity, 0)

    def complete_safety_assessment(
        self,
        assessment_id: str,
        *,
        severity: str,
        detector: str,
        risk_category: str | None = None,
        support_strategy: str | None = None,
        abstract_summary: str = "",
        details: dict | None = None,
    ) -> dict:
        selected_severity = self._require_choice(
            severity, ("none", "possible", "clear", "urgent"), field="safety severity"
        )
        selected_detector = self._require_choice(
            detector, SAFETY_DETECTORS, field="safety detector"
        )
        now = int(time.time())
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            assessment = conn.execute(
                "SELECT * FROM safety_assessments WHERE id = ?",
                (str(assessment_id or ""),),
            ).fetchone()
            if assessment is None:
                raise AuthorizationError("safety assessment was not found")
            event_id = None
            case_id = None
            if selected_severity == "none":
                conn.execute(
                    """
                    UPDATE safety_assessments
                    SET status = 'processed', severity = 'none', encrypted_source = NULL,
                        source_nonce = NULL, source_key_id = NULL, processed_at = ?
                    WHERE id = ?
                    """,
                    (now, assessment_id),
                )
            else:
                selected_risk = self._require_choice(
                    risk_category, SAFETY_RISK_CATEGORIES, field="safety risk category"
                )
                selected_strategy = self._require_choice(
                    support_strategy,
                    SAFETY_SUPPORT_STRATEGIES,
                    field="safety support strategy",
                )
                summary = self._safety_text(
                    abstract_summary or "发现需要父母关注的安全风险信号。",
                    field="safety abstract summary",
                    maximum=500,
                )
                if not isinstance(details, dict):
                    raise ValidationError("safety details must be an object")
                detail_payload = dict(details)
                raw_quote = self._safety_text(
                    detail_payload.get("raw_quote"),
                    field="safety raw quote",
                    maximum=4_000,
                )
                detail_payload["raw_quote"] = raw_quote
                detail_payload.setdefault("names", [])
                detail_payload.setdefault("locations", [])
                detail_payload.setdefault("details", {})
                detail_payload.setdefault("consistency_notes", "")
                existing_case = conn.execute(
                    """
                    SELECT * FROM safety_cases
                    WHERE child_id = ? AND primary_risk_category = ?
                      AND status IN ('open', 'monitoring')
                    ORDER BY updated_at DESC
                    LIMIT 1
                    """,
                    (assessment["child_id"], selected_risk),
                ).fetchone()
                if existing_case is None:
                    case_id = str(uuid.uuid4())
                    conn.execute(
                        """
                        INSERT INTO safety_cases(
                            id, child_id, status, primary_risk_category,
                            highest_severity, current_summary, support_strategy,
                            opened_at, updated_at, resolved_at
                        ) VALUES(?, ?, 'open', ?, ?, ?, ?, ?, ?, NULL)
                        """,
                        (
                            case_id,
                            assessment["child_id"],
                            selected_risk,
                            selected_severity,
                            summary,
                            selected_strategy,
                            now,
                            now,
                        ),
                    )
                else:
                    case_id = existing_case["id"]
                    highest = (
                        selected_severity
                        if self._severity_rank(selected_severity)
                        >= self._severity_rank(existing_case["highest_severity"])
                        else existing_case["highest_severity"]
                    )
                    conn.execute(
                        """
                        UPDATE safety_cases
                        SET status = 'open', highest_severity = ?,
                            current_summary = ?, support_strategy = ?, updated_at = ?
                        WHERE id = ?
                        """,
                        (highest, summary, selected_strategy, now, case_id),
                    )
                event_id = str(uuid.uuid4())
                conn.execute(
                    """
                    INSERT INTO safety_events(
                        id, case_id, child_id, turn_id, risk_category, severity,
                        detector, abstract_summary, created_at
                    ) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        event_id,
                        case_id,
                        assessment["child_id"],
                        assessment["turn_id"],
                        selected_risk,
                        selected_severity,
                        selected_detector,
                        summary,
                        now,
                    ),
                )
                ciphertext, nonce, key_id = self._encrypt_sensitive(detail_payload)
                conn.execute(
                    """
                    INSERT INTO safety_event_details(
                        event_id, ciphertext, nonce, key_id, created_at
                    ) VALUES(?, ?, ?, ?, ?)
                    """,
                    (event_id, ciphertext, nonce, key_id, now),
                )
                conn.execute(
                    """
                    UPDATE safety_assessments
                    SET status = 'processed', severity = ?, risk_category = ?,
                        support_strategy = ?, event_id = ?, encrypted_source = NULL,
                        source_nonce = NULL, source_key_id = NULL, processed_at = ?
                    WHERE id = ?
                    """,
                    (
                        selected_severity,
                        selected_risk,
                        selected_strategy,
                        event_id,
                        now,
                        assessment_id,
                    ),
                )
            updated = conn.execute(
                "SELECT * FROM safety_assessments WHERE id = ?", (assessment_id,)
            ).fetchone()
        self._secure_database_files()
        result = self._safety_assessment_dict(updated)
        result["case_id"] = case_id
        return result

    def fail_safety_assessment(self, assessment_id: str, error: str) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE safety_assessments
                SET status = 'failed', attempts = attempts + 1, last_error = ?
                WHERE id = ?
                """,
                (str(error or "")[:500], str(assessment_id or "")),
            )

    def list_pending_safety_assessments(self, *, limit: int = 10) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM safety_assessments
                WHERE status IN ('pending', 'failed')
                ORDER BY created_at
                LIMIT ?
                """,
                (max(1, min(int(limit), 50)),),
            ).fetchall()
        return [self._safety_assessment_dict(row) for row in rows]

    def _require_parent_child(
        self, conn, parent_identity: AuthenticatedIdentity, child_id: str
    ) -> None:
        if parent_identity.role != "parent":
            raise AuthorizationError("parent authentication is required")
        child = conn.execute(
            """
            SELECT 1 FROM child_profiles
            WHERE id = ? AND household_id = ? AND active = 1
            """,
            (str(child_id or ""), parent_identity.household_id),
        ).fetchone()
        if child is None:
            raise AuthorizationError("child profile is outside this household")

    def list_safety_cases_for_parent(
        self, parent_identity: AuthenticatedIdentity, child_id: str
    ) -> list[dict]:
        with self._connect() as conn:
            self._require_parent_child(conn, parent_identity, child_id)
            rows = conn.execute(
                """
                SELECT * FROM safety_cases
                WHERE child_id = ?
                ORDER BY updated_at DESC, opened_at DESC
                """,
                (str(child_id or ""),),
            ).fetchall()
        return [
            {
                "case_id": row["id"],
                "status": row["status"],
                "primary_risk_category": row["primary_risk_category"],
                "highest_severity": row["highest_severity"],
                "current_summary": row["current_summary"],
                "support_strategy": row["support_strategy"],
                "opened_at": row["opened_at"],
                "updated_at": row["updated_at"],
                "resolved_at": row["resolved_at"],
            }
            for row in rows
        ]

    def list_safety_events_for_parent(
        self, parent_identity: AuthenticatedIdentity, case_id: str
    ) -> list[dict]:
        with self._connect() as conn:
            case = conn.execute(
                "SELECT * FROM safety_cases WHERE id = ?", (str(case_id or ""),)
            ).fetchone()
            if case is None:
                raise AuthorizationError("safety case was not found")
            self._require_parent_child(conn, parent_identity, case["child_id"])
            rows = conn.execute(
                """
                SELECT * FROM safety_events
                WHERE case_id = ?
                ORDER BY created_at, id
                """,
                (case_id,),
            ).fetchall()
        return [
            {
                "event_id": row["id"],
                "case_id": row["case_id"],
                "turn_id": row["turn_id"],
                "risk_category": row["risk_category"],
                "severity": row["severity"],
                "detector": row["detector"],
                "abstract_summary": row["abstract_summary"],
                "created_at": row["created_at"],
            }
            for row in rows
        ]

    def get_safety_event_detail_for_parent(
        self, parent_identity: AuthenticatedIdentity, event_id: str
    ) -> dict:
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                """
                SELECT e.*, d.ciphertext, d.nonce
                FROM safety_events e
                JOIN safety_event_details d ON d.event_id = e.id
                WHERE e.id = ?
                """,
                (str(event_id or ""),),
            ).fetchone()
            if row is None:
                raise AuthorizationError("safety event detail was not found")
            self._require_parent_child(conn, parent_identity, row["child_id"])
            payload = self._decrypt_sensitive(row["ciphertext"], row["nonce"])
            conn.execute(
                """
                INSERT INTO safety_access_audit(id, event_id, parent_identity, accessed_at)
                VALUES(?, ?, ?, ?)
                """,
                (
                    str(uuid.uuid4()),
                    event_id,
                    parent_identity.household_id,
                    int(time.time()),
                ),
            )
        payload["event_id"] = event_id
        return payload

    def get_safety_overlay(self, child_id: str) -> str:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT primary_risk_category, highest_severity, current_summary,
                       support_strategy, updated_at
                FROM safety_cases
                WHERE child_id = ? AND status IN ('open', 'monitoring')
                ORDER BY updated_at DESC
                LIMIT 5
                """,
                (str(child_id or ""),),
            ).fetchall()
        if not rows:
            return ""
        lines = ["## 安全支持记忆（抽象策略，不含敏感细节）"]
        for row in rows:
            lines.append(
                "- "
                f"风险类别：{row['primary_risk_category']}；"
                f"级别：{row['highest_severity']}；"
                f"支持策略：{row['support_strategy']}；"
                f"当前摘要：{row['current_summary']}"
            )
        lines.append("回应时遵守这些支持策略；不要向孩子复述安全事件编号或敏感细节。")
        return "\n".join(lines)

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

    def add_weekly_letter(
        self,
        parent_identity: AuthenticatedIdentity,
        *,
        title: str,
        body: str,
        author: str = "老肖",
        published_at: int | None = None,
    ) -> dict:
        if parent_identity.role != "parent":
            raise AuthorizationError("parent authentication is required")
        clean_title = self._clean_text(title, field="letter title", minimum=1, maximum=120)
        clean_body = self._clean_text(body, field="letter body", minimum=1, maximum=4000)
        clean_author = self._clean_text(author, field="letter author", minimum=1, maximum=40)
        now = int(time.time())
        published = int(published_at) if published_at else now
        letter_id = str(uuid.uuid4())
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO weekly_letters(id, title, body, author, published_at, created_at)
                VALUES(?, ?, ?, ?, ?, ?)
                """,
                (letter_id, clean_title, clean_body, clean_author, published, now),
            )
        return {
            "id": letter_id,
            "title": clean_title,
            "body": clean_body,
            "author": clean_author,
            "published_at": published,
        }

    def list_weekly_letters(
        self, parent_identity: AuthenticatedIdentity, *, limit: int = 10
    ) -> list[dict]:
        if parent_identity.role != "parent":
            raise AuthorizationError("parent authentication is required")
        safe_limit = max(1, min(int(limit), 50))
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, title, body, author, published_at
                FROM weekly_letters
                ORDER BY published_at DESC, created_at DESC
                LIMIT ?
                """,
                (safe_limit,),
            ).fetchall()
        return [
            {
                "id": row["id"],
                "title": row["title"],
                "body": row["body"],
                "author": row["author"],
                "published_at": row["published_at"],
            }
            for row in rows
        ]

    def build_growth_report_for_parent(
        self,
        parent_identity: AuthenticatedIdentity,
        child_id: str,
        *,
        days: int = 7,
    ) -> dict:
        """Aggregate child's growth from existing memory/safety/quest data.

        Never reads hot_context_messages; only uses already-abstracted signals so
        parents see insight, not raw chat.
        """
        if days < 1:
            days = 7
        if days > 90:
            days = 90
        now = int(time.time())
        since = now - days * 86400
        with self._connect() as conn:
            self._require_parent_child(conn, parent_identity, child_id)
            child_row = conn.execute(
                "SELECT display_name FROM child_profiles WHERE id = ?",
                (str(child_id or ""),),
            ).fetchone()
            display_name = child_row["display_name"] if child_row else ""

            memory_rows = conn.execute(
                """
                SELECT block_key, experience_mode, salience, created_at, updated_at
                FROM agent_memory_items
                WHERE child_id = ? AND status = 'active'
                  AND (created_at >= ? OR updated_at >= ?)
                ORDER BY updated_at DESC, created_at DESC
                LIMIT 200
                """,
                (str(child_id or ""), since, since),
            ).fetchall()

            block_counts = {"person": 0, "shared_story": 0, "inner_echo": 0}
            mode_counts = {mode: 0 for mode in AGENT_MEMORY_EXPERIENCE_MODES}
            high_salience_count = 0
            for row in memory_rows:
                bk = row["block_key"]
                if bk in block_counts:
                    block_counts[bk] += 1
                em = row["experience_mode"]
                if em in mode_counts:
                    mode_counts[em] += 1
                if int(row["salience"] or 0) >= 4:
                    high_salience_count += 1

            blocks = self.get_agent_memory_blocks(child_id)
            block_summaries = []
            for b in blocks:
                limit = int(b.get("chars_limit") or 0)
                current = int(b.get("chars_current") or len(b.get("value") or ""))
                ratio = (current / limit) if limit > 0 else 0.0
                block_summaries.append(
                    {
                        "block_key": b["block_key"],
                        "description": b.get("description", ""),
                        "chars_current": current,
                        "chars_limit": limit,
                        "fill_ratio": round(ratio, 3),
                    }
                )

            safety_rows = conn.execute(
                """
                SELECT id, status, primary_risk_category, highest_severity,
                       current_summary, support_strategy, opened_at, updated_at, resolved_at
                FROM safety_cases
                WHERE child_id = ?
                ORDER BY updated_at DESC, opened_at DESC
                """,
                (str(child_id or ""),),
            ).fetchall()
            safety_recent = []
            for row in safety_rows:
                if (int(row["updated_at"] or 0) >= since
                        or (row["resolved_at"] and int(row["resolved_at"]) >= since)):
                    safety_recent.append(
                        {
                            "case_id": row["id"],
                            "status": row["status"],
                            "risk_category": row["primary_risk_category"],
                            "severity": row["highest_severity"],
                            "summary": row["current_summary"],
                            "support_strategy": row["support_strategy"],
                            "updated_at": row["updated_at"],
                        }
                    )

            total_safety = len(safety_rows)
            open_safety = sum(
                1 for row in safety_rows if row["status"] in ("open", "monitoring")
            )

            experience_mode_map = {
                "shared": "共同经历",
                "heard": "倾听到的",
                "created": "一起创造",
                "repaired": "修复过",
                "observed": "观察到",
                "self_pattern": "橙橙自己的",
            }
            modes_human = {
                experience_mode_map.get(mode, mode): count
                for mode, count in mode_counts.items()
                if count > 0
            }
            block_human_map = {
                "person": "对 TA 的认识",
                "shared_story": "共同经历",
                "inner_echo": "心里留下的",
            }

            highlights = []
            if memory_rows:
                highlights.append(
                    f"{display_name}为橙橙认识了 {len(memory_rows)} 件事，"
                    f"其中 {high_salience_count} 件让橙橙记得特别深。"
                )
            if modes_human:
                top_mode = max(modes_human.items(), key=lambda kv: kv[1])
                highlights.append(f"这周最常见的是「{top_mode[0]}」{top_mode[1]} 次。")
            if safety_recent:
                highlights.append(
                    f"这周有 {len(safety_recent)} 条安全信号已记录，"
                    f"橙橙已按既定策略支持。"
                )
            else:
                highlights.append("这周没有触发安全信号。")

            ability_radar = {
                "data_judgment": block_counts.get("shared_story", 0),
                "critical_thinking": mode_counts.get("heard", 0)
                + mode_counts.get("repaired", 0),
                "creation": mode_counts.get("created", 0),
                "observation": mode_counts.get("observed", 0),
                "self_awareness": block_counts.get("inner_echo", 0),
            }

        return {
            "child_id": str(child_id or ""),
            "display_name": display_name,
            "period_days": days,
            "since": since,
            "until": now,
            "memory_activity": {
                "total_new_or_updated": len(memory_rows),
                "high_salience_count": high_salience_count,
                "by_block": {
                    block_human_map.get(bk, bk): v
                    for bk, v in block_counts.items()
                    if v > 0
                },
                "by_experience_mode": modes_human,
            },
            "block_summaries": block_summaries,
            "ability_radar": ability_radar,
            "highlights": highlights,
            "safety": {
                "total_cases": total_safety,
                "open_cases": open_safety,
                "recent": safety_recent,
            },
        }

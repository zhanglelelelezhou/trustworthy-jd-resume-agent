from __future__ import annotations

import base64
import json
import os
import secrets
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from pydantic import Field, model_validator

from .credential_store import CredentialVault
from .domain import AgentSession, StrictModel
from .errors import PersistenceError


SCHEMA_VERSION = 1
ENVELOPE_VERSION = 1
ENCRYPTION_ALGORITHM = "AES-256-GCM"


class PersistenceSettings(StrictModel):
    database_path: Path | None = None
    max_project_payload_bytes: int = Field(default=8 * 1024 * 1024, gt=0)
    max_project_events: int = Field(default=1_000, ge=1, le=100_000)
    sqlite_busy_timeout_ms: int = Field(default=5_000, ge=100, le=60_000)


class SaveProjectRequest(StrictModel):
    expected_state_version: int = Field(ge=1)
    project_id: str | None = None
    expected_save_version: int | None = Field(default=None, ge=1)
    recovery_limit_acknowledged: bool

    @model_validator(mode="after")
    def validate_existing_project_version(self) -> "SaveProjectRequest":
        if (self.project_id is None) != (self.expected_save_version is None):
            raise ValueError("更新已保存项目必须同时提供项目标识和保存版本。")
        if self.project_id is not None:
            _normalize_project_id(self.project_id)
        return self


class OpenSavedProjectRequest(StrictModel):
    expected_save_version: int = Field(ge=1)


class DeleteSavedProjectRequest(StrictModel):
    expected_save_version: int = Field(ge=1)
    confirm_delete: bool


class SavedProjectSummary(StrictModel):
    project_id: str
    source_session_id: str
    save_version: int = Field(ge=1)
    state_version: int = Field(ge=1)
    schema_version: int = Field(ge=1)
    key_status: Literal["available", "missing"]
    created_at: datetime
    updated_at: datetime


class SavedProjectResponse(StrictModel):
    project: SavedProjectSummary


class SavedProjectListResponse(StrictModel):
    projects: list[SavedProjectSummary]


class OpenSavedProjectResponse(StrictModel):
    project: SavedProjectSummary
    session: AgentSession


class DeleteSavedProjectResponse(StrictModel):
    project_id: str
    source_session_id: str
    key_destroyed: bool
    database_records_deleted: bool


def default_database_path() -> Path:
    if os.name == "nt":
        local_app_data = os.environ.get("LOCALAPPDATA")
        if not local_app_data:
            return Path.home() / "AppData" / "Local" / "JDResumeAgent" / "projects.sqlite3"
        return Path(local_app_data) / "JDResumeAgent" / "projects.sqlite3"
    data_home = os.environ.get("XDG_DATA_HOME")
    root = Path(data_home) if data_home else Path.home() / ".local" / "share"
    return root / "jd-resume-agent" / "projects.sqlite3"


def _normalize_project_id(project_id: str) -> str:
    try:
        return str(uuid.UUID(project_id))
    except (ValueError, AttributeError, TypeError) as exc:
        raise PersistenceError("project_id_invalid", "项目标识无效。", 422) from exc


def _encode(value: bytes) -> str:
    return base64.urlsafe_b64encode(value).decode("ascii").rstrip("=")


def _decode(value: object) -> bytes:
    if not isinstance(value, str) or not value:
        raise ValueError("invalid envelope encoding")
    padding = "=" * (-len(value) % 4)
    return base64.b64decode(value + padding, altchars=b"-_", validate=True)


class EncryptedProjectStore:
    def __init__(
        self,
        *,
        settings: PersistenceSettings | None = None,
        vault: CredentialVault | None = None,
    ) -> None:
        self.settings = settings or PersistenceSettings()
        self.database_path = self.settings.database_path or default_database_path()
        self.vault = vault or CredentialVault()
        self._lock = threading.RLock()

    def save_session(
        self,
        session: AgentSession,
        request: SaveProjectRequest,
    ) -> SavedProjectSummary:
        if not request.recovery_limit_acknowledged:
            raise PersistenceError(
                "local_recovery_acknowledgement_required",
                "保存前必须确认：操作系统凭据丢失或只复制数据库时，项目可能无法恢复。",
                422,
            )
        if request.expected_state_version != session.state_version:
            raise PersistenceError("stale_state", "会话状态已经变化，请重新保存。", 409)
        if session.materials is not None and not session.materials.synthetic:
            raise PersistenceError(
                "synthetic_only_boundary",
                "当前阶段仍只允许持久化合成学习材料。",
                409,
            )
        serialized = session.model_dump_json().encode("utf-8")
        if len(serialized) > self.settings.max_project_payload_bytes:
            raise PersistenceError(
                "project_payload_limit_exceeded",
                "项目状态超过本地保存大小上限。",
                413,
            )

        with self._lock:
            is_new = request.project_id is None
            project_id = str(uuid.uuid4()) if is_new else _normalize_project_id(request.project_id or "")
            data_key: bytes | None = None
            if is_new:
                data_key = self.vault.create_project_key(project_id)
            try:
                connection = self._connect(create=True)
                try:
                    self._ensure_schema(connection)
                    connection.execute("BEGIN IMMEDIATE")
                    row = connection.execute(
                        "SELECT project_id, source_session_id, save_version, created_at "
                        "FROM projects WHERE project_id = ?",
                        (project_id,),
                    ).fetchone()
                    if is_new:
                        if row is not None:
                            raise PersistenceError("project_id_collision", "项目标识发生冲突。", 409)
                        save_version = 1
                        created_at = datetime.now(timezone.utc)
                    else:
                        if row is None:
                            raise PersistenceError("saved_project_not_found", "已保存项目不存在。", 404)
                        if row["source_session_id"] != session.session_id:
                            raise PersistenceError(
                                "project_session_mismatch",
                                "当前会话不属于该已保存项目。",
                                409,
                            )
                        if row["save_version"] != request.expected_save_version:
                            raise PersistenceError(
                                "stale_saved_project",
                                "已保存项目版本已经变化，请重新载入。",
                                409,
                            )
                        save_version = int(row["save_version"]) + 1
                        created_at = datetime.fromisoformat(row["created_at"])
                    if data_key is None:
                        data_key = self.vault.get_project_key(project_id)
                    updated_at = datetime.now(timezone.utc)
                    event_id = str(uuid.uuid4())
                    projection_envelope = self._encrypt_payload(
                        data_key=data_key,
                        plaintext=serialized,
                        aad=self._aad(
                            project_id=project_id,
                            object_kind="projection",
                            save_version=save_version,
                            state_version=session.state_version,
                        ),
                    )
                    event_envelope = self._encrypt_payload(
                        data_key=data_key,
                        plaintext=serialized,
                        aad=self._aad(
                            project_id=project_id,
                            object_kind="save-event",
                            save_version=save_version,
                            state_version=session.state_version,
                            event_id=event_id,
                        ),
                    )
                    if is_new:
                        connection.execute(
                            "INSERT INTO projects (project_id, source_session_id, save_version, "
                            "state_version, schema_version, created_at, updated_at, projection_envelope) "
                            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                            (
                                project_id,
                                session.session_id,
                                save_version,
                                session.state_version,
                                SCHEMA_VERSION,
                                created_at.isoformat(),
                                updated_at.isoformat(),
                                projection_envelope,
                            ),
                        )
                    else:
                        connection.execute(
                            "UPDATE projects SET save_version = ?, state_version = ?, schema_version = ?, "
                            "updated_at = ?, projection_envelope = ? WHERE project_id = ?",
                            (
                                save_version,
                                session.state_version,
                                SCHEMA_VERSION,
                                updated_at.isoformat(),
                                projection_envelope,
                                project_id,
                            ),
                        )
                    connection.execute(
                        "INSERT INTO project_events (event_id, project_id, sequence, event_type, "
                        "state_version, created_at, payload_envelope) VALUES (?, ?, ?, ?, ?, ?, ?)",
                        (
                            event_id,
                            project_id,
                            save_version,
                            "session_saved",
                            session.state_version,
                            updated_at.isoformat(),
                            event_envelope,
                        ),
                    )
                    connection.commit()
                except Exception:
                    if connection.in_transaction:
                        connection.rollback()
                    raise
                finally:
                    connection.close()
            except Exception:
                if is_new:
                    try:
                        self.vault.delete_project_key(project_id)
                    except PersistenceError:
                        pass
                raise
            return SavedProjectSummary(
                project_id=project_id,
                source_session_id=session.session_id,
                save_version=save_version,
                state_version=session.state_version,
                schema_version=SCHEMA_VERSION,
                key_status="available",
                created_at=created_at,
                updated_at=updated_at,
            )

    def list_projects(self) -> list[SavedProjectSummary]:
        with self._lock:
            if not self.database_path.exists():
                return []
            connection = self._connect(create=False)
            try:
                self._ensure_schema(connection)
                rows = connection.execute(
                    "SELECT project_id, source_session_id, save_version, state_version, "
                    "schema_version, created_at, updated_at FROM projects ORDER BY updated_at DESC"
                ).fetchall()
            finally:
                connection.close()
            return [self._summary_from_row(row) for row in rows]

    def open_project(
        self,
        project_id: str,
        request: OpenSavedProjectRequest,
    ) -> tuple[SavedProjectSummary, AgentSession]:
        normalized = _normalize_project_id(project_id)
        with self._lock:
            if not self.database_path.exists():
                raise PersistenceError("saved_project_not_found", "已保存项目不存在。", 404)
            connection = self._connect(create=False)
            try:
                self._ensure_schema(connection)
                row = connection.execute(
                    "SELECT project_id, source_session_id, save_version, state_version, schema_version, "
                    "created_at, updated_at, projection_envelope FROM projects WHERE project_id = ?",
                    (normalized,),
                ).fetchone()
                events = connection.execute(
                    "SELECT event_id, sequence, event_type, state_version, payload_envelope "
                    "FROM project_events WHERE project_id = ? ORDER BY sequence",
                    (normalized,),
                ).fetchall()
            finally:
                connection.close()
            if row is None:
                raise PersistenceError("saved_project_not_found", "已保存项目不存在。", 404)
            if row["save_version"] != request.expected_save_version:
                raise PersistenceError(
                    "stale_saved_project",
                    "已保存项目版本已经变化，请刷新项目列表。",
                    409,
                )
            expected_sequences = list(range(1, int(row["save_version"]) + 1))
            actual_sequences = [int(event["sequence"]) for event in events]
            if (
                len(events) > self.settings.max_project_events
                or actual_sequences != expected_sequences
                or any(event["event_type"] != "session_saved" for event in events)
            ):
                raise PersistenceError(
                    "project_event_chain_invalid",
                    "项目追加事件链不完整或顺序冲突，需要人工恢复。",
                    409,
                )
            data_key = self.vault.get_project_key(normalized)
            plaintext = self._decrypt_payload(
                data_key=data_key,
                envelope=row["projection_envelope"],
                aad=self._aad(
                    project_id=normalized,
                    object_kind="projection",
                    save_version=int(row["save_version"]),
                    state_version=int(row["state_version"]),
                ),
            )
            latest_event_plaintext: bytes | None = None
            for event in events:
                event_plaintext = self._decrypt_payload(
                    data_key=data_key,
                    envelope=event["payload_envelope"],
                    aad=self._aad(
                        project_id=normalized,
                        object_kind="save-event",
                        save_version=int(event["sequence"]),
                        state_version=int(event["state_version"]),
                        event_id=str(event["event_id"]),
                    ),
                )
                latest_event_plaintext = event_plaintext
            if latest_event_plaintext != plaintext:
                raise PersistenceError(
                    "project_projection_event_mismatch",
                    "项目当前投影与最后追加事件不一致，需要人工恢复。",
                    409,
                )
            try:
                session = AgentSession.model_validate_json(plaintext)
            except Exception as exc:
                raise PersistenceError(
                    "saved_project_contract_invalid",
                    "解密后的项目没有通过领域结构校验，需要人工恢复。",
                    409,
                ) from exc
            if (
                session.session_id != row["source_session_id"]
                or session.state_version != row["state_version"]
            ):
                raise PersistenceError(
                    "saved_project_context_mismatch",
                    "项目元数据与认证载荷不一致，需要人工恢复。",
                    409,
                )
            return self._summary_from_row(row), session

    def delete_project(
        self,
        project_id: str,
        request: DeleteSavedProjectRequest,
    ) -> DeleteSavedProjectResponse:
        if not request.confirm_delete:
            raise PersistenceError(
                "delete_confirmation_required",
                "删除项目必须由用户明确确认。",
                422,
            )
        normalized = _normalize_project_id(project_id)
        with self._lock:
            if not self.database_path.exists():
                raise PersistenceError("saved_project_not_found", "已保存项目不存在。", 404)
            connection = self._connect(create=False)
            try:
                self._ensure_schema(connection)
                row = connection.execute(
                    "SELECT source_session_id, save_version FROM projects WHERE project_id = ?",
                    (normalized,),
                ).fetchone()
            finally:
                connection.close()
            if row is None:
                raise PersistenceError("saved_project_not_found", "已保存项目不存在。", 404)
            if row["save_version"] != request.expected_save_version:
                raise PersistenceError(
                    "stale_saved_project",
                    "已保存项目版本已经变化，删除已停止。",
                    409,
                )

            self.vault.delete_project_key(normalized)
            try:
                connection = self._connect(create=False)
                try:
                    self._ensure_schema(connection)
                    connection.execute("BEGIN IMMEDIATE")
                    connection.execute("DELETE FROM projects WHERE project_id = ?", (normalized,))
                    connection.commit()
                except Exception:
                    if connection.in_transaction:
                        connection.rollback()
                    raise
                finally:
                    connection.close()
            except Exception as exc:
                raise PersistenceError(
                    "project_delete_cleanup_pending",
                    "项目密钥已销毁，但数据库记录清理失败，需要人工清理。",
                    500,
                ) from exc
            return DeleteSavedProjectResponse(
                project_id=normalized,
                source_session_id=row["source_session_id"],
                key_destroyed=True,
                database_records_deleted=True,
            )

    def _summary_from_row(self, row: sqlite3.Row) -> SavedProjectSummary:
        project_id = str(row["project_id"])
        return SavedProjectSummary(
            project_id=project_id,
            source_session_id=row["source_session_id"],
            save_version=row["save_version"],
            state_version=row["state_version"],
            schema_version=row["schema_version"],
            key_status="available" if self.vault.has_project_key(project_id) else "missing",
            created_at=datetime.fromisoformat(row["created_at"]),
            updated_at=datetime.fromisoformat(row["updated_at"]),
        )

    def _connect(self, *, create: bool) -> sqlite3.Connection:
        path = self.database_path
        if path.exists() and path.is_symlink():
            raise PersistenceError(
                "database_path_unsafe",
                "本地数据库路径不能是符号链接。",
                503,
            )
        if create:
            path.parent.mkdir(parents=True, exist_ok=True)
            connection = sqlite3.connect(path, timeout=self.settings.sqlite_busy_timeout_ms / 1000)
        else:
            try:
                connection = sqlite3.connect(
                    f"file:{path.as_posix()}?mode=rw",
                    uri=True,
                    timeout=self.settings.sqlite_busy_timeout_ms / 1000,
                )
            except sqlite3.Error as exc:
                raise PersistenceError(
                    "database_open_failed",
                    "本地项目数据库无法打开，没有创建降级副本。",
                    503,
                ) from exc
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA secure_delete = ON")
        connection.execute("PRAGMA trusted_schema = OFF")
        connection.execute(f"PRAGMA busy_timeout = {self.settings.sqlite_busy_timeout_ms}")
        connection.execute("PRAGMA synchronous = FULL")
        return connection

    @staticmethod
    def _ensure_schema(connection: sqlite3.Connection) -> None:
        current_version = int(connection.execute("PRAGMA user_version").fetchone()[0])
        if current_version not in {0, SCHEMA_VERSION}:
            raise PersistenceError(
                "database_schema_unsupported",
                "本地数据库版本不兼容，需要人工迁移。",
                409,
            )
        if current_version == 0:
            try:
                connection.execute("BEGIN IMMEDIATE")
                connection.execute(
                    "CREATE TABLE projects ("
                    "project_id TEXT PRIMARY KEY, "
                    "source_session_id TEXT NOT NULL, "
                    "save_version INTEGER NOT NULL CHECK(save_version >= 1), "
                    "state_version INTEGER NOT NULL CHECK(state_version >= 1), "
                    "schema_version INTEGER NOT NULL, "
                    "created_at TEXT NOT NULL, "
                    "updated_at TEXT NOT NULL, "
                    "projection_envelope BLOB NOT NULL) STRICT"
                )
                connection.execute(
                    "CREATE TABLE project_events ("
                    "event_id TEXT PRIMARY KEY, "
                    "project_id TEXT NOT NULL REFERENCES projects(project_id) ON DELETE CASCADE, "
                    "sequence INTEGER NOT NULL CHECK(sequence >= 1), "
                    "event_type TEXT NOT NULL, "
                    "state_version INTEGER NOT NULL CHECK(state_version >= 1), "
                    "created_at TEXT NOT NULL, "
                    "payload_envelope BLOB NOT NULL, "
                    "UNIQUE(project_id, sequence)) STRICT"
                )
                connection.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
                connection.commit()
            except Exception as exc:
                if connection.in_transaction:
                    connection.rollback()
                if isinstance(exc, PersistenceError):
                    raise
                raise PersistenceError(
                    "database_migration_failed",
                    "本地数据库初始化失败，没有写入明文降级副本。",
                    503,
                ) from exc

    def _encrypt_payload(self, *, data_key: bytes, plaintext: bytes, aad: bytes) -> bytes:
        nonce = secrets.token_bytes(12)
        ciphertext = AESGCM(data_key).encrypt(nonce, plaintext, aad)
        return json.dumps(
            {
                "version": ENVELOPE_VERSION,
                "algorithm": ENCRYPTION_ALGORITHM,
                "nonce": _encode(nonce),
                "ciphertext": _encode(ciphertext),
            },
            separators=(",", ":"),
        ).encode("utf-8")

    def _decrypt_payload(self, *, data_key: bytes, envelope: bytes, aad: bytes) -> bytes:
        if len(envelope) > self.settings.max_project_payload_bytes * 2:
            raise PersistenceError(
                "encrypted_payload_limit_exceeded",
                "加密项目载荷超过资源上限。",
                413,
            )
        try:
            parsed = json.loads(bytes(envelope).decode("utf-8"))
            if set(parsed) != {"version", "algorithm", "nonce", "ciphertext"}:
                raise ValueError("unexpected envelope fields")
            if parsed["version"] != ENVELOPE_VERSION:
                raise PersistenceError(
                    "encryption_envelope_unsupported",
                    "加密信封版本不兼容，需要人工迁移。",
                    409,
                )
            if parsed["algorithm"] != ENCRYPTION_ALGORITHM:
                raise ValueError("unexpected encryption algorithm")
            nonce = _decode(parsed["nonce"])
            ciphertext = _decode(parsed["ciphertext"])
            if len(nonce) != 12 or len(ciphertext) > self.settings.max_project_payload_bytes + 16:
                raise ValueError("invalid encrypted payload size")
            return AESGCM(data_key).decrypt(nonce, ciphertext, aad)
        except PersistenceError:
            raise
        except (InvalidTag, UnicodeDecodeError, ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
            raise PersistenceError(
                "project_payload_authentication_failed",
                "项目密文、密钥或上下文无法通过完整性认证，需要人工恢复。",
                409,
            ) from exc

    @staticmethod
    def _aad(
        *,
        project_id: str,
        object_kind: str,
        save_version: int,
        state_version: int,
        event_id: str | None = None,
    ) -> bytes:
        base = (
            f"JDResumeAgent|schema:{SCHEMA_VERSION}|project:{project_id}|"
            f"object:{object_kind}|save:{save_version}|state:{state_version}"
        )
        if event_id is not None:
            base += f"|event:{event_id}"
        return base.encode("ascii")

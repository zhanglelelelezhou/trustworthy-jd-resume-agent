from __future__ import annotations

import base64
import hashlib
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
from cryptography.hazmat.primitives.hashes import SHA256
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from pydantic import Field, model_validator

from .credential_store import CredentialVault
from .domain import StrictModel
from .errors import PersistenceError


EVAL_STATE_DATABASE_SCHEMA_VERSION = 1
EVAL_STATE_SCHEMA_VERSION = "synthetic-six-step-state-v1"
EVAL_STATE_ARTIFACT_VERSION = "encrypted-eval-state-artifact-v1"
EVAL_STATE_ENCRYPTION_ALGORITHM = "AES-256-GCM"
EVAL_STATE_KEY_DERIVATION = "HKDF-SHA256"


class EvalStateArtifactSettings(StrictModel):
    database_path: Path | None = None
    max_plaintext_bytes: int = Field(default=2 * 1024 * 1024, gt=0)
    sqlite_busy_timeout_ms: int = Field(default=5_000, ge=100, le=60_000)


class SyntheticStateObject(StrictModel):
    object_id: str = Field(min_length=1, max_length=200)
    object_type: str = Field(min_length=1, max_length=100)
    synthetic_value: str = Field(min_length=1, max_length=20_000)


class SyntheticEvalNodeState(StrictModel):
    schema_version: Literal[EVAL_STATE_SCHEMA_VERSION] = EVAL_STATE_SCHEMA_VERSION
    synthetic_only: Literal[True] = True
    case_id: str = Field(min_length=1, max_length=200)
    completed_node_keys: list[str] = Field(min_length=1, max_length=22)
    next_node_keys: list[str] = Field(max_length=22)
    state_objects: list[SyntheticStateObject] = Field(min_length=1, max_length=100)
    cumulative_input_tokens: int = Field(default=0, ge=0)
    cumulative_output_tokens: int = Field(default=0, ge=0)
    cumulative_actual_cost_yuan: float = Field(default=0, ge=0)

    @model_validator(mode="after")
    def validate_unique_state(self) -> "SyntheticEvalNodeState":
        if len(self.completed_node_keys) != len(set(self.completed_node_keys)):
            raise ValueError("已完成节点不能重复。")
        if len(self.next_node_keys) != len(set(self.next_node_keys)):
            raise ValueError("下一节点不能重复。")
        object_ids = [item.object_id for item in self.state_objects]
        if len(object_ids) != len(set(object_ids)):
            raise ValueError("加密状态对象标识不能重复。")
        return self


class EvalStateArtifactBinding(StrictModel):
    artifact_id: str = Field(min_length=36, max_length=36)
    run_id: str = Field(min_length=1, max_length=200)
    shard_id: str = Field(min_length=1, max_length=200)
    case_id: str = Field(min_length=1, max_length=200)
    node_key: str = Field(min_length=1, max_length=200)
    node_order: int = Field(ge=1, le=22)
    plan_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    execution_envelope_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    component_manifest_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    provider_binding_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def validate_artifact_id(self) -> "EvalStateArtifactBinding":
        try:
            if str(uuid.UUID(self.artifact_id)) != self.artifact_id:
                raise ValueError("artifact id is not canonical")
        except (ValueError, TypeError, AttributeError) as exc:
            raise ValueError("恢复制品标识必须是规范 UUID。") from exc
        return self


class EvalStateArtifactReceipt(StrictModel):
    artifact_version: Literal[EVAL_STATE_ARTIFACT_VERSION] = (
        EVAL_STATE_ARTIFACT_VERSION
    )
    state_schema_version: Literal[EVAL_STATE_SCHEMA_VERSION] = (
        EVAL_STATE_SCHEMA_VERSION
    )
    encryption_algorithm: Literal[EVAL_STATE_ENCRYPTION_ALGORITHM] = (
        EVAL_STATE_ENCRYPTION_ALGORITHM
    )
    key_derivation: Literal[EVAL_STATE_KEY_DERIVATION] = (
        EVAL_STATE_KEY_DERIVATION
    )
    binding: EvalStateArtifactBinding
    state_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    artifact_envelope_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    plaintext_bytes: int = Field(gt=0)
    encrypted_envelope_bytes: int = Field(gt=0)
    created_at: datetime


def default_eval_state_artifact_path() -> Path:
    if os.name == "nt":
        local_app_data = os.environ.get("LOCALAPPDATA")
        if not local_app_data:
            return (
                Path.home()
                / "AppData"
                / "Local"
                / "JDResumeAgent"
                / "eval-state-artifacts.sqlite3"
            )
        return (
            Path(local_app_data)
            / "JDResumeAgent"
            / "eval-state-artifacts.sqlite3"
        )
    data_home = os.environ.get("XDG_DATA_HOME")
    root = Path(data_home) if data_home else Path.home() / ".local" / "share"
    return root / "jd-resume-agent" / "eval-state-artifacts.sqlite3"


class EncryptedEvalStateArtifactStore:
    """Separate encrypted state needed to resume synthetic end-to-end Eval nodes."""

    def __init__(
        self,
        *,
        settings: EvalStateArtifactSettings | None = None,
        vault: CredentialVault | None = None,
    ) -> None:
        self.settings = settings or EvalStateArtifactSettings()
        self.database_path = (
            self.settings.database_path or default_eval_state_artifact_path()
        )
        self.vault = vault or CredentialVault()
        self._lock = threading.RLock()

    def save_checkpoint(
        self,
        *,
        binding: EvalStateArtifactBinding,
        state: SyntheticEvalNodeState,
    ) -> EvalStateArtifactReceipt:
        if state.case_id != binding.case_id:
            raise PersistenceError(
                "eval_state_case_binding_mismatch",
                "合成恢复状态与制品案例绑定不一致。",
                409,
            )
        if binding.node_key not in state.completed_node_keys:
            raise PersistenceError(
                "eval_state_node_not_completed",
                "只有已经通过确定性门禁的节点才能建立恢复检查点。",
                409,
            )
        plaintext = _canonical_json(state.model_dump(mode="json")).encode("utf-8")
        if len(plaintext) > self.settings.max_plaintext_bytes:
            raise PersistenceError(
                "eval_state_payload_too_large",
                "合成恢复状态超过本地加密制品大小上限。",
                413,
            )
        state_sha256 = hashlib.sha256(plaintext).hexdigest()
        created_at = datetime.now(timezone.utc)
        aad = self._aad(binding=binding, state_sha256=state_sha256)
        data_key = self._derive_data_key(binding, create_master_key=True)
        nonce = secrets.token_bytes(12)
        ciphertext = AESGCM(data_key).encrypt(nonce, plaintext, aad)
        envelope = _canonical_json(
            {
                "algorithm": EVAL_STATE_ENCRYPTION_ALGORITHM,
                "ciphertext": _encode(ciphertext),
                "nonce": _encode(nonce),
                "version": EVAL_STATE_ARTIFACT_VERSION,
            }
        ).encode("utf-8")
        envelope_sha256 = hashlib.sha256(envelope).hexdigest()
        receipt = EvalStateArtifactReceipt(
            binding=binding,
            state_sha256=state_sha256,
            artifact_envelope_sha256=envelope_sha256,
            plaintext_bytes=len(plaintext),
            encrypted_envelope_bytes=len(envelope),
            created_at=created_at,
        )

        with self._lock:
            connection = self._connect(create=True)
            try:
                self._ensure_schema(connection)
                connection.execute("BEGIN IMMEDIATE")
                existing = connection.execute(
                    "SELECT receipt_json, encrypted_envelope FROM eval_state_artifacts "
                    "WHERE artifact_id = ?",
                    (binding.artifact_id,),
                ).fetchone()
                if existing is not None:
                    existing_receipt = EvalStateArtifactReceipt.model_validate_json(
                        existing["receipt_json"]
                    )
                    if (
                        existing_receipt.binding != binding
                        or existing_receipt.state_sha256 != state_sha256
                        or existing_receipt.artifact_envelope_sha256
                        != hashlib.sha256(existing["encrypted_envelope"]).hexdigest()
                    ):
                        raise PersistenceError(
                            "eval_state_artifact_immutable_conflict",
                            "同一恢复制品标识不能对应不同状态或绑定。",
                            409,
                        )
                    connection.rollback()
                    return existing_receipt
                connection.execute(
                    "INSERT INTO eval_state_artifacts (artifact_id, run_id, shard_id, "
                    "case_id, node_key, node_order, plan_sha256, execution_envelope_sha256, "
                    "component_manifest_sha256, provider_binding_sha256, state_sha256, "
                    "artifact_envelope_sha256, created_at, receipt_json, encrypted_envelope) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        binding.artifact_id,
                        binding.run_id,
                        binding.shard_id,
                        binding.case_id,
                        binding.node_key,
                        binding.node_order,
                        binding.plan_sha256,
                        binding.execution_envelope_sha256,
                        binding.component_manifest_sha256,
                        binding.provider_binding_sha256,
                        state_sha256,
                        envelope_sha256,
                        created_at.isoformat(),
                        receipt.model_dump_json(),
                        envelope,
                    ),
                )
                connection.commit()
            except Exception:
                if connection.in_transaction:
                    connection.rollback()
                raise
            finally:
                connection.close()
        return receipt

    def load_checkpoint(
        self,
        receipt: EvalStateArtifactReceipt,
    ) -> SyntheticEvalNodeState:
        with self._lock:
            connection = self._connect(create=False)
            try:
                self._ensure_schema(connection)
                row = connection.execute(
                    "SELECT * FROM eval_state_artifacts WHERE artifact_id = ?",
                    (receipt.binding.artifact_id,),
                ).fetchone()
            finally:
                connection.close()
        if row is None:
            raise PersistenceError(
                "eval_state_artifact_missing",
                "恢复账本引用的加密状态制品不存在，流程已暂停。",
                409,
            )
        if any(
            row[column] != value
            for column, value in self._binding_columns(receipt.binding).items()
        ):
            raise PersistenceError(
                "eval_state_binding_mismatch",
                "加密状态制品与计划、执行信封、Provider、案例或节点绑定不一致。",
                409,
            )
        envelope = bytes(row["encrypted_envelope"])
        if (
            row["state_sha256"] != receipt.state_sha256
            or row["artifact_envelope_sha256"]
            != receipt.artifact_envelope_sha256
            or hashlib.sha256(envelope).hexdigest()
            != receipt.artifact_envelope_sha256
        ):
            raise PersistenceError(
                "eval_state_artifact_hash_mismatch",
                "加密状态制品哈希与账本收据不一致，流程已暂停。",
                409,
            )
        try:
            parsed = json.loads(envelope.decode("utf-8"))
            if set(parsed) != {"algorithm", "ciphertext", "nonce", "version"}:
                raise ValueError("unexpected envelope fields")
            if (
                parsed["algorithm"] != EVAL_STATE_ENCRYPTION_ALGORITHM
                or parsed["version"] != EVAL_STATE_ARTIFACT_VERSION
            ):
                raise ValueError("unsupported envelope")
            nonce = _decode(parsed["nonce"])
            ciphertext = _decode(parsed["ciphertext"])
            if len(nonce) != 12:
                raise ValueError("invalid nonce")
            plaintext = AESGCM(
                self._derive_data_key(
                    receipt.binding,
                    create_master_key=False,
                )
            ).decrypt(
                nonce,
                ciphertext,
                self._aad(
                    binding=receipt.binding,
                    state_sha256=receipt.state_sha256,
                ),
            )
            if hashlib.sha256(plaintext).hexdigest() != receipt.state_sha256:
                raise ValueError("state hash mismatch")
            state = SyntheticEvalNodeState.model_validate_json(plaintext)
            if state.case_id != receipt.binding.case_id:
                raise ValueError("case binding mismatch")
            return state
        except PersistenceError:
            raise
        except (
            InvalidTag,
            UnicodeDecodeError,
            ValueError,
            TypeError,
            KeyError,
            json.JSONDecodeError,
        ) as exc:
            raise PersistenceError(
                "eval_state_artifact_authentication_failed",
                "加密状态制品、密钥或认证绑定无法通过验证，流程已暂停。",
                409,
            ) from exc

    def load_receipt(self, artifact_id: str) -> EvalStateArtifactReceipt:
        """Loads the public receipt needed to authenticate an encrypted checkpoint."""

        normalized = _normalize_uuid(artifact_id)
        with self._lock:
            connection = self._connect(create=False)
            try:
                self._ensure_schema(connection)
                row = connection.execute(
                    "SELECT receipt_json FROM eval_state_artifacts "
                    "WHERE artifact_id = ?",
                    (normalized,),
                ).fetchone()
            finally:
                connection.close()
        if row is None:
            raise PersistenceError(
                "eval_state_artifact_missing",
                "恢复账本引用的加密状态制品不存在，流程已暂停。",
                409,
            )
        try:
            receipt = EvalStateArtifactReceipt.model_validate_json(
                row["receipt_json"]
            )
        except (ValueError, TypeError) as exc:
            raise PersistenceError(
                "eval_state_receipt_invalid",
                "加密状态制品的认证收据无效，流程已暂停。",
                409,
            ) from exc
        if receipt.binding.artifact_id != normalized:
            raise PersistenceError(
                "eval_state_receipt_binding_mismatch",
                "加密状态制品标识与认证收据不一致，流程已暂停。",
                409,
            )
        return receipt

    def delete_artifact(self, artifact_id: str) -> bool:
        normalized = _normalize_uuid(artifact_id)
        with self._lock:
            connection = self._connect(create=False)
            try:
                self._ensure_schema(connection)
                connection.execute("BEGIN IMMEDIATE")
                deleted = connection.execute(
                    "DELETE FROM eval_state_artifacts WHERE artifact_id = ?",
                    (normalized,),
                ).rowcount
                connection.commit()
                return bool(deleted)
            except Exception:
                if connection.in_transaction:
                    connection.rollback()
                raise
            finally:
                connection.close()

    def _derive_data_key(
        self,
        binding: EvalStateArtifactBinding,
        *,
        create_master_key: bool,
    ) -> bytes:
        master_key = (
            self.vault.get_or_create_master_key()
            if create_master_key
            else self.vault.get_master_key()
        )
        return HKDF(
            algorithm=SHA256(),
            length=32,
            salt=bytes.fromhex(binding.execution_envelope_sha256),
            info=(
                f"{EVAL_STATE_ARTIFACT_VERSION}|artifact:{binding.artifact_id}"
            ).encode("ascii"),
        ).derive(master_key)

    @staticmethod
    def _aad(
        *,
        binding: EvalStateArtifactBinding,
        state_sha256: str,
    ) -> bytes:
        return _canonical_json(
            {
                "artifact_version": EVAL_STATE_ARTIFACT_VERSION,
                "binding": binding.model_dump(mode="json"),
                "state_schema_version": EVAL_STATE_SCHEMA_VERSION,
                "state_sha256": state_sha256,
            }
        ).encode("utf-8")

    @staticmethod
    def _binding_columns(binding: EvalStateArtifactBinding) -> dict[str, object]:
        return {
            "artifact_id": binding.artifact_id,
            "run_id": binding.run_id,
            "shard_id": binding.shard_id,
            "case_id": binding.case_id,
            "node_key": binding.node_key,
            "node_order": binding.node_order,
            "plan_sha256": binding.plan_sha256,
            "execution_envelope_sha256": binding.execution_envelope_sha256,
            "component_manifest_sha256": binding.component_manifest_sha256,
            "provider_binding_sha256": binding.provider_binding_sha256,
        }

    def _connect(self, *, create: bool) -> sqlite3.Connection:
        path = self.database_path
        if path.exists() and path.is_symlink():
            raise PersistenceError(
                "eval_state_database_path_unsafe",
                "加密 Eval 状态数据库路径不能是符号链接。",
                503,
            )
        if create:
            path.parent.mkdir(parents=True, exist_ok=True)
            connection = sqlite3.connect(
                path,
                timeout=self.settings.sqlite_busy_timeout_ms / 1000,
            )
        else:
            try:
                connection = sqlite3.connect(
                    f"file:{path.as_posix()}?mode=rw",
                    uri=True,
                    timeout=self.settings.sqlite_busy_timeout_ms / 1000,
                )
            except sqlite3.Error as exc:
                raise PersistenceError(
                    "eval_state_database_open_failed",
                    "加密 Eval 状态数据库无法打开，流程已暂停。",
                    503,
                ) from exc
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA trusted_schema = OFF")
        connection.execute("PRAGMA secure_delete = ON")
        connection.execute("PRAGMA synchronous = FULL")
        connection.execute(
            f"PRAGMA busy_timeout = {self.settings.sqlite_busy_timeout_ms}"
        )
        return connection

    @staticmethod
    def _ensure_schema(connection: sqlite3.Connection) -> None:
        current = int(connection.execute("PRAGMA user_version").fetchone()[0])
        if current not in {0, EVAL_STATE_DATABASE_SCHEMA_VERSION}:
            raise PersistenceError(
                "eval_state_database_schema_unsupported",
                "加密 Eval 状态数据库版本不兼容，需要人工迁移。",
                409,
            )
        if current == 0:
            try:
                connection.execute("BEGIN IMMEDIATE")
                connection.execute(
                    "CREATE TABLE eval_state_artifacts ("
                    "artifact_id TEXT PRIMARY KEY, run_id TEXT NOT NULL, "
                    "shard_id TEXT NOT NULL, case_id TEXT NOT NULL, "
                    "node_key TEXT NOT NULL, node_order INTEGER NOT NULL "
                    "CHECK(node_order BETWEEN 1 AND 22), plan_sha256 TEXT NOT NULL, "
                    "execution_envelope_sha256 TEXT NOT NULL, "
                    "component_manifest_sha256 TEXT NOT NULL, "
                    "provider_binding_sha256 TEXT NOT NULL, state_sha256 TEXT NOT NULL, "
                    "artifact_envelope_sha256 TEXT NOT NULL, created_at TEXT NOT NULL, "
                    "receipt_json TEXT NOT NULL, encrypted_envelope BLOB NOT NULL, "
                    "UNIQUE(run_id, case_id, node_order)) STRICT"
                )
                connection.execute(
                    f"PRAGMA user_version = {EVAL_STATE_DATABASE_SCHEMA_VERSION}"
                )
                connection.commit()
            except Exception as exc:
                if connection.in_transaction:
                    connection.rollback()
                if isinstance(exc, PersistenceError):
                    raise
                raise PersistenceError(
                    "eval_state_database_migration_failed",
                    "加密 Eval 状态数据库初始化失败，没有创建明文降级副本。",
                    503,
                ) from exc


def _canonical_json(value: object) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )


def _encode(value: bytes) -> str:
    return base64.urlsafe_b64encode(value).decode("ascii").rstrip("=")


def _decode(value: object) -> bytes:
    if not isinstance(value, str) or not value:
        raise ValueError("invalid base64 value")
    padding = "=" * (-len(value) % 4)
    return base64.b64decode(value + padding, altchars=b"-_", validate=True)


def _normalize_uuid(value: str) -> str:
    try:
        normalized = str(uuid.UUID(value))
    except (ValueError, TypeError, AttributeError) as exc:
        raise PersistenceError(
            "eval_state_artifact_id_invalid",
            "恢复制品标识无效。",
            422,
        ) from exc
    if normalized != value:
        raise PersistenceError(
            "eval_state_artifact_id_invalid",
            "恢复制品标识不是规范 UUID。",
            422,
        )
    return normalized

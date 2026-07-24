from __future__ import annotations

import hashlib
import json
import shutil
import sqlite3
import tempfile
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Literal

from pydantic import Field

from .credential_store import CredentialVault, InMemoryCredentialStore
from .domain import StrictModel
from .errors import AgentServiceError, PersistenceError
from .eval_ledger import EvalLedgerSettings, SqliteEvalLedger
from .eval_state_artifact import (
    EVAL_STATE_ARTIFACT_VERSION,
    EVAL_STATE_ENCRYPTION_ALGORITHM,
    EVAL_STATE_KEY_DERIVATION,
    EVAL_STATE_SCHEMA_VERSION,
    EncryptedEvalStateArtifactStore,
    EvalStateArtifactBinding,
    EvalStateArtifactReceipt,
    EvalStateArtifactSettings,
    SyntheticEvalNodeState,
    SyntheticStateObject,
)
from .six_step_execution import SyntheticSixStepExecutionEnvelopePreview


SIX_STEP_RECOVERY_DRILL_VERSION = "six-step-recovery-drill-v1"
SIX_STEP_NODE_CHECKPOINT_VERSION = "six-step-node-checkpoint-receipt-v1"
RECOVERY_DRILL_ACCOUNT_ID = "m4-5d-isolated-recovery-drill"
RECOVERY_DRILL_TOOL = "synthetic_six_step_orchestrator"
_PRIVATE_SYNTHETIC_MARKER = "SYNTHETIC_PRIVATE_STATE_MARKER_M4_5D"


class EvalNodeCheckpointLedgerReceipt(StrictModel):
    checkpoint_version: Literal[SIX_STEP_NODE_CHECKPOINT_VERSION] = (
        SIX_STEP_NODE_CHECKPOINT_VERSION
    )
    artifact_version: Literal[EVAL_STATE_ARTIFACT_VERSION] = (
        EVAL_STATE_ARTIFACT_VERSION
    )
    artifact_id: str = Field(min_length=36, max_length=36)
    artifact_envelope_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    state_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    execution_envelope_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    node_key: str = Field(min_length=1)
    node_order: int = Field(ge=1, le=22)
    accepted: Literal[True] = True
    cumulative_input_tokens: int = Field(ge=0)
    cumulative_output_tokens: int = Field(ge=0)
    cumulative_actual_cost_yuan: float = Field(ge=0)
    encrypted_state_content_included: Literal[False] = False


class RecoveryDrillCheck(StrictModel):
    check_id: str = Field(min_length=1)
    status: Literal["pass"] = "pass"
    observed_failure_code: str | None = None


class SyntheticSixStepRecoveryDrillResult(StrictModel):
    drill_version: Literal[SIX_STEP_RECOVERY_DRILL_VERSION] = (
        SIX_STEP_RECOVERY_DRILL_VERSION
    )
    checkpoint_version: Literal[SIX_STEP_NODE_CHECKPOINT_VERSION] = (
        SIX_STEP_NODE_CHECKPOINT_VERSION
    )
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
    execution_envelope_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    plan_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    selected_shard_id: str = Field(min_length=1)
    case_id: str = Field(min_length=1)
    checkpoint_node_key: str = Field(min_length=1)
    checkpoint_node_order: int = Field(ge=1, le=22)
    next_node_key: str = Field(min_length=1)
    artifact_id: str = Field(min_length=36, max_length=36)
    state_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    artifact_envelope_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    ledger_checkpoint_payload_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    check_count: Literal[10] = 10
    passed_check_count: Literal[10] = 10
    checks: list[RecoveryDrillCheck] = Field(min_length=10, max_length=10)
    encrypted_round_trip_verified: Literal[True] = True
    plaintext_absent_from_artifact_and_ledger_storage: Literal[True] = True
    ledger_contains_hash_receipt_only: Literal[True] = True
    cross_binding_rejected: Literal[True] = True
    ciphertext_tamper_rejected: Literal[True] = True
    missing_artifact_rejected: Literal[True] = True
    completed_node_recall_blocked: Literal[True] = True
    next_node_allowed: Literal[True] = True
    isolated_sqlite_hash_chain_verified: Literal[True] = True
    isolated_resources_deleted: Literal[True] = True
    production_eval_ledger_changed: Literal[False] = False
    production_state_artifact_store_changed: Literal[False] = False
    budget_reservation_created: Literal[False] = False
    network_called: Literal[False] = False
    model_called: Literal[False] = False
    actual_cost_yuan: Literal[0] = 0
    end_to_end_execution_enabled: Literal[False] = False


def run_synthetic_six_step_recovery_drill(
    execution_preview: SyntheticSixStepExecutionEnvelopePreview,
) -> SyntheticSixStepRecoveryDrillResult:
    envelope = execution_preview.envelope
    checkpoint_node = envelope.graph_nodes[0]
    next_node = envelope.graph_nodes[1]
    case_id = envelope.selected_shard.case_ids[0]
    run_id = f"m4-5d-{uuid.uuid4()}"
    artifact_id = str(uuid.uuid4())
    temporary_root = Path(tempfile.mkdtemp(prefix="jdresume-m4-5d-"))
    artifact_path = temporary_root / "encrypted-state.sqlite3"
    ledger_path = temporary_root / "checkpoint-ledger.sqlite3"
    checks: list[RecoveryDrillCheck] = []
    receipt: EvalStateArtifactReceipt | None = None
    ledger_payload_sha256 = ""

    try:
        vault = CredentialVault(InMemoryCredentialStore())
        artifact_store = EncryptedEvalStateArtifactStore(
            settings=EvalStateArtifactSettings(database_path=artifact_path),
            vault=vault,
        )
        isolated_ledger = SqliteEvalLedger(
            settings=EvalLedgerSettings(database_path=ledger_path),
            budget_account_id=RECOVERY_DRILL_ACCOUNT_ID,
        )
        binding = EvalStateArtifactBinding(
            artifact_id=artifact_id,
            run_id=run_id,
            shard_id=envelope.selected_shard.shard_id,
            case_id=case_id,
            node_key=checkpoint_node.node_key,
            node_order=checkpoint_node.order,
            plan_sha256=envelope.plan_sha256,
            execution_envelope_sha256=envelope.manifest_sha256,
            component_manifest_sha256=envelope.component_manifest_sha256,
            provider_binding_sha256=envelope.provider_binding_sha256,
        )
        state = SyntheticEvalNodeState(
            case_id=case_id,
            completed_node_keys=[checkpoint_node.node_key],
            next_node_keys=[next_node.node_key],
            state_objects=[
                SyntheticStateObject(
                    object_id="accepted-requirements-v1",
                    object_type="accepted_requirement_set",
                    synthetic_value=_PRIVATE_SYNTHETIC_MARKER,
                )
            ],
        )
        receipt = artifact_store.save_checkpoint(
            binding=binding,
            state=state,
        )
        ledger_receipt = EvalNodeCheckpointLedgerReceipt(
            artifact_id=artifact_id,
            artifact_envelope_sha256=receipt.artifact_envelope_sha256,
            state_sha256=receipt.state_sha256,
            execution_envelope_sha256=envelope.manifest_sha256,
            node_key=checkpoint_node.node_key,
            node_order=checkpoint_node.order,
            cumulative_input_tokens=state.cumulative_input_tokens,
            cumulative_output_tokens=state.cumulative_output_tokens,
            cumulative_actual_cost_yuan=state.cumulative_actual_cost_yuan,
        )
        ledger_payload = _canonical_json(ledger_receipt.model_dump(mode="json"))
        ledger_payload_sha256 = hashlib.sha256(
            ledger_payload.encode("utf-8")
        ).hexdigest()
        isolated_ledger.record_case_checkpoint(
            account_id=RECOVERY_DRILL_ACCOUNT_ID,
            provider_binding_sha256=envelope.provider_binding_sha256,
            wave_version=SIX_STEP_RECOVERY_DRILL_VERSION,
            plan_sha256=envelope.plan_sha256,
            tool=RECOVERY_DRILL_TOOL,
            case_id=case_id,
            attempt_id=run_id,
            result_json=ledger_payload,
        )
        projected = isolated_ledger.load_case_checkpoints(
            account_id=RECOVERY_DRILL_ACCOUNT_ID,
            provider_binding_sha256=envelope.provider_binding_sha256,
            wave_version=SIX_STEP_RECOVERY_DRILL_VERSION,
            plan_sha256=envelope.plan_sha256,
            tool=RECOVERY_DRILL_TOOL,
        )
        projected_receipt = EvalNodeCheckpointLedgerReceipt.model_validate_json(
            projected[case_id]
        )
        if projected_receipt.artifact_id != receipt.binding.artifact_id:
            raise AgentServiceError(
                "recovery_drill_ledger_artifact_mismatch",
                "恢复演练的账本引用没有指向预期加密制品。",
                500,
            )
        recovered = artifact_store.load_checkpoint(receipt)
        if recovered != state:
            raise AgentServiceError(
                "recovery_drill_round_trip_failed",
                "恢复演练无法还原完全一致的合成节点状态。",
                500,
            )
        checks.append(RecoveryDrillCheck(check_id="encrypted_round_trip"))

        marker = _PRIVATE_SYNTHETIC_MARKER.encode("utf-8")
        if marker in artifact_path.read_bytes() or marker in ledger_path.read_bytes():
            raise AgentServiceError(
                "recovery_drill_plaintext_leak",
                "恢复演练在本地 SQLite 中发现了合成私有状态明文。",
                500,
            )
        checks.append(RecoveryDrillCheck(check_id="plaintext_absent_from_storage"))

        if (
            projected_receipt.encrypted_state_content_included
            or _PRIVATE_SYNTHETIC_MARKER in projected[case_id]
        ):
            raise AgentServiceError(
                "recovery_drill_ledger_scope_failed",
                "恢复账本保存了超出哈希收据边界的状态内容。",
                500,
            )
        checks.append(RecoveryDrillCheck(check_id="ledger_hash_receipt_only"))

        if not isolated_ledger.verify_integrity():
            raise AgentServiceError(
                "recovery_drill_ledger_integrity_failed",
                "隔离检查点账本哈希链验证失败。",
                500,
            )
        checks.append(RecoveryDrillCheck(check_id="isolated_ledger_hash_chain"))

        changed_binding = receipt.binding.model_copy(
            update={"provider_binding_sha256": "f" * 64}
        )
        changed_receipt = receipt.model_copy(update={"binding": changed_binding})
        cross_binding_code = _expect_persistence_error(
            lambda: artifact_store.load_checkpoint(changed_receipt),
            "eval_state_binding_mismatch",
        )
        checks.append(
            RecoveryDrillCheck(
                check_id="cross_binding_rejected",
                observed_failure_code=cross_binding_code,
            )
        )

        completed_node_should_run = checkpoint_node.node_key not in set(
            recovered.completed_node_keys
        )
        if completed_node_should_run:
            raise AgentServiceError(
                "recovery_drill_duplicate_call_allowed",
                "恢复演练错误地允许重新调用已完成节点。",
                500,
            )
        checks.append(RecoveryDrillCheck(check_id="completed_node_recall_blocked"))

        next_node_should_run = (
            next_node.node_key in recovered.next_node_keys
            and next_node.node_key not in recovered.completed_node_keys
        )
        if not next_node_should_run:
            raise AgentServiceError(
                "recovery_drill_next_node_blocked",
                "恢复演练没有允许安全检查点之后的下一节点继续执行。",
                500,
            )
        checks.append(RecoveryDrillCheck(check_id="next_node_allowed"))

        connection = sqlite3.connect(artifact_path)
        try:
            row = connection.execute(
                "SELECT encrypted_envelope FROM eval_state_artifacts "
                "WHERE artifact_id = ?",
                (artifact_id,),
            ).fetchone()
            if row is None:
                raise AgentServiceError(
                    "recovery_drill_artifact_missing_early",
                    "恢复演练的加密制品在篡改测试前已经丢失。",
                    500,
                )
            tampered = bytearray(row[0])
            tampered[-2] ^= 1
            connection.execute(
                "UPDATE eval_state_artifacts SET encrypted_envelope = ? "
                "WHERE artifact_id = ?",
                (bytes(tampered), artifact_id),
            )
            connection.commit()
        finally:
            connection.close()
        tamper_code = _expect_persistence_error(
            lambda: artifact_store.load_checkpoint(receipt),
            "eval_state_artifact_hash_mismatch",
        )
        checks.append(
            RecoveryDrillCheck(
                check_id="ciphertext_tamper_rejected",
                observed_failure_code=tamper_code,
            )
        )

        if not artifact_store.delete_artifact(artifact_id):
            raise AgentServiceError(
                "recovery_drill_artifact_delete_failed",
                "恢复演练无法删除隔离加密制品。",
                500,
            )
        missing_code = _expect_persistence_error(
            lambda: artifact_store.load_checkpoint(receipt),
            "eval_state_artifact_missing",
        )
        checks.append(
            RecoveryDrillCheck(
                check_id="missing_artifact_rejected",
                observed_failure_code=missing_code,
            )
        )
    finally:
        shutil.rmtree(temporary_root, ignore_errors=False)

    if temporary_root.exists():
        raise AgentServiceError(
            "recovery_drill_cleanup_failed",
            "恢复演练的隔离临时资源没有完成清理。",
            500,
        )
    checks.append(RecoveryDrillCheck(check_id="isolated_resources_deleted"))
    if receipt is None or len(checks) != 10:
        raise AgentServiceError(
            "recovery_drill_incomplete",
            "本地恢复演练没有完成全部确定性检查。",
            500,
        )
    return SyntheticSixStepRecoveryDrillResult(
        execution_envelope_sha256=envelope.manifest_sha256,
        plan_sha256=envelope.plan_sha256,
        selected_shard_id=envelope.selected_shard.shard_id,
        case_id=case_id,
        checkpoint_node_key=checkpoint_node.node_key,
        checkpoint_node_order=checkpoint_node.order,
        next_node_key=next_node.node_key,
        artifact_id=artifact_id,
        state_sha256=receipt.state_sha256,
        artifact_envelope_sha256=receipt.artifact_envelope_sha256,
        ledger_checkpoint_payload_sha256=ledger_payload_sha256,
        checks=checks,
    )


def _expect_persistence_error(
    action: Callable[[], object],
    expected_code: str,
) -> str:
    try:
        action()
    except PersistenceError as exc:
        if exc.code != expected_code:
            raise AgentServiceError(
                "recovery_drill_wrong_failure_boundary",
                f"恢复演练预期失败码 {expected_code}，实际为 {exc.code}。",
                500,
            ) from exc
        return exc.code
    raise AgentServiceError(
        "recovery_drill_fail_open",
        f"恢复演练预期 {expected_code}，但危险输入被错误接受。",
        500,
    )


def _canonical_json(value: object) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )

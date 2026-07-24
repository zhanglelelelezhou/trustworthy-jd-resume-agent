from __future__ import annotations

import hashlib
import json
import threading
import uuid
from typing import Literal

from pydantic import Field

from .domain import StrictModel
from .errors import AgentServiceError, PersistenceError
from .eval_ledger import EvalLedgerProtocol
from .eval_state_artifact import (
    EncryptedEvalStateArtifactStore,
    EvalStateArtifactBinding,
    SyntheticEvalNodeState,
    SyntheticStateObject,
)
from .execution_control import NodeExecutionControl, NodeExecutionTokenPreview
from .single_case_execution_bootstrap import (
    SINGLE_CASE_LIVE_LEDGER_ACCOUNT_ID,
    SINGLE_CASE_LIVE_LEDGER_TOOL,
    SINGLE_CASE_LIVE_WAVE_VERSION,
    SingleCaseExecutionBootstrapPreview,
)
from .single_case_executor import SyntheticSingleCaseExecutor
from .single_case_six_step_preflight import (
    SELECTED_CASE_ID,
    MaterializedInitialNodeRequest,
)
from .single_node_canary_execution import SingleNodeCanaryRunResult
from .six_step_execution import SyntheticSixStepExecutionEnvelopePreview


SINGLE_CASE_CHECKPOINT_HANDOFF_VERSION = (
    "single-case-checkpoint-handoff-v1"
)
SINGLE_CASE_LIVE_EXECUTION_CONTROL_TOOL = (
    "synthetic_single_case_live_execution_control"
)


class CommitSingleCaseCheckpointHandoffRequest(StrictModel):
    bootstrap_manifest_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    source_artifact_id: str = Field(min_length=36, max_length=36)
    source_tool_case_id: str = Field(min_length=1, max_length=200)
    target_case_id: Literal[SELECTED_CASE_ID] = SELECTED_CASE_ID
    confirm_controlled_cross_case_rebinding: Literal[True]
    confirm_preserve_source_artifact: Literal[True]
    confirm_import_encrypted_checkpoint: Literal[True]
    confirm_issue_next_node_token_without_execution: Literal[True]


class SingleCaseCheckpointHandoffCheck(StrictModel):
    check_id: str = Field(min_length=1)
    status: Literal["pass"] = "pass"


class SingleCaseCheckpointHandoffResult(StrictModel):
    handoff_version: Literal[SINGLE_CASE_CHECKPOINT_HANDOFF_VERSION] = (
        SINGLE_CASE_CHECKPOINT_HANDOFF_VERSION
    )
    source_run_id: str = Field(min_length=1, max_length=200)
    target_run_id: str = Field(min_length=1, max_length=200)
    source_tool_case_id: str = Field(min_length=1, max_length=200)
    target_case_id: Literal[SELECTED_CASE_ID] = SELECTED_CASE_ID
    source_transaction_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    source_artifact_id: str = Field(min_length=36, max_length=36)
    source_receipt_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    source_state_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    source_output_object_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    target_artifact_id: str = Field(min_length=36, max_length=36)
    target_receipt_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    target_state_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    target_artifact_envelope_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    mapping_proof_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    handoff_manifest_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    completed_node_keys: list[Literal["extract_requirements"]] = Field(
        min_length=1,
        max_length=1,
    )
    next_node_order: Literal[2] = 2
    next_node_key: Literal["extract_evidence"] = "extract_evidence"
    next_tool: Literal["extract_resume_evidence"] = "extract_resume_evidence"
    next_request: MaterializedInitialNodeRequest
    cumulative_input_tokens: int = Field(gt=0)
    cumulative_output_tokens: int = Field(gt=0)
    cumulative_actual_cost_yuan: float = Field(gt=0)
    next_node_worst_case_cost_yuan: float = Field(gt=0)
    eval_budget_remaining_yuan: float = Field(ge=0)
    execution_confirmation: NodeExecutionTokenPreview
    check_count: Literal[20] = 20
    passed_check_count: Literal[20] = 20
    checks: list[SingleCaseCheckpointHandoffCheck] = Field(
        min_length=20,
        max_length=20,
    )
    source_result_plaintext_included: Literal[False] = False
    target_state_plaintext_included: Literal[False] = False
    source_artifact_preserved: Literal[True] = True
    target_artifact_new_identity_verified: Literal[True] = True
    checkpoint_rebound_and_encrypted: Literal[True] = True
    checkpoint_imported: Literal[True] = True
    checkpoint_import_idempotent: Literal[True] = True
    execution_token_issued: Literal[True] = True
    execution_intent_recorded: Literal[False] = False
    next_node_executed: Literal[False] = False
    budget_reservation_created: Literal[False] = False
    request_audit_written: Literal[False] = False
    network_called: Literal[False] = False
    model_called: Literal[False] = False
    actual_cost_yuan: Literal[0] = 0


class SingleCaseCheckpointHandoffService:
    """Rebinds one authenticated tool artifact into the fixed six-step run."""

    def __init__(
        self,
        *,
        execution_preview: SyntheticSixStepExecutionEnvelopePreview,
        artifact_store: EncryptedEvalStateArtifactStore,
        ledger: EvalLedgerProtocol,
    ) -> None:
        self.execution_preview = execution_preview
        self.artifact_store = artifact_store
        self.ledger = ledger
        self.executor = SyntheticSingleCaseExecutor(
            execution_preview=execution_preview,
            artifact_store=artifact_store,
            ledger=ledger,
            ledger_account_id=SINGLE_CASE_LIVE_LEDGER_ACCOUNT_ID,
            ledger_wave_version=SINGLE_CASE_LIVE_WAVE_VERSION,
            ledger_tool=SINGLE_CASE_LIVE_LEDGER_TOOL,
        )
        self.execution_control = NodeExecutionControl(
            execution_preview=execution_preview,
            ledger=ledger,
            artifact_store=artifact_store,
            ledger_account_id=SINGLE_CASE_LIVE_LEDGER_ACCOUNT_ID,
            ledger_wave_version=SINGLE_CASE_LIVE_WAVE_VERSION,
            ledger_tool=SINGLE_CASE_LIVE_EXECUTION_CONTROL_TOOL,
        )
        self._lock = threading.RLock()

    def commit(
        self,
        *,
        request: CommitSingleCaseCheckpointHandoffRequest,
        bootstrap: SingleCaseExecutionBootstrapPreview,
        source_result: SingleNodeCanaryRunResult | None,
    ) -> SingleCaseCheckpointHandoffResult:
        with self._lock:
            return self._commit_locked(
                request=request,
                bootstrap=bootstrap,
                source_result=source_result,
            )

    def _commit_locked(
        self,
        *,
        request: CommitSingleCaseCheckpointHandoffRequest,
        bootstrap: SingleCaseExecutionBootstrapPreview,
        source_result: SingleNodeCanaryRunResult | None,
    ) -> SingleCaseCheckpointHandoffResult:
        if (
            request.bootstrap_manifest_sha256
            != bootstrap.bootstrap_manifest_sha256
            or request.source_artifact_id != bootstrap.source_artifact_id
            or request.source_tool_case_id != bootstrap.source_tool_case_id
            or request.target_case_id != bootstrap.case_id
        ):
            raise AgentServiceError(
                "single_case_handoff_confirmation_stale",
                "页面确认的来源制品或接力清单已经变化，请重新生成只读预检。",
                409,
            )
        if (
            source_result is None
            or source_result.transaction_id != bootstrap.source_transaction_id
            or source_result.synthetic_case_id != bootstrap.source_tool_case_id
            or source_result.encrypted_result_artifact_id
            != bootstrap.source_artifact_id
        ):
            raise AgentServiceError(
                "single_case_handoff_source_result_changed",
                "首节点真实结果与已确认的接力来源不再一致。",
                409,
            )

        try:
            source_receipt = self.artifact_store.load_receipt(
                bootstrap.source_artifact_id
            )
            source_state = self.artifact_store.load_checkpoint(source_receipt)
        except PersistenceError as exc:
            raise AgentServiceError(
                "single_case_handoff_source_authentication_failed",
                "来源加密制品没有通过接力时的再次认证。",
                409,
            ) from exc
        source_receipt_sha256 = _sha256_json(
            source_receipt.model_dump(mode="json")
        )
        source_output_sha256 = _sha256_json(
            source_state.state_objects[0].model_dump(mode="json")
        )
        if (
            source_receipt_sha256 != bootstrap.source_receipt_sha256
            or source_receipt.state_sha256
            != bootstrap.source_artifact_state_sha256
            or source_receipt.artifact_envelope_sha256
            != bootstrap.source_artifact_envelope_sha256
            or source_output_sha256 != bootstrap.source_output_object_sha256
            or source_state.case_id != bootstrap.source_tool_case_id
            or source_state.completed_node_keys != ["extract_requirements"]
            or source_state.next_node_keys != ["extract_evidence"]
            or len(source_state.state_objects) != 1
        ):
            raise AgentServiceError(
                "single_case_handoff_source_projection_changed",
                "来源制品、状态路由或模型输出哈希已变化，不能继续接力。",
                409,
            )

        target_run_id = live_run_id_for_source_transaction(
            bootstrap.source_transaction_id
        )
        mapping_proof = {
            "bootstrap_manifest_sha256": bootstrap.bootstrap_manifest_sha256,
            "source_artifact_id": bootstrap.source_artifact_id,
            "source_receipt_sha256": source_receipt_sha256,
            "source_tool_case_id": bootstrap.source_tool_case_id,
            "source_transaction_id": bootstrap.source_transaction_id,
            "target_case_id": bootstrap.case_id,
            "target_run_id": target_run_id,
        }
        mapping_proof_sha256 = _sha256_json(mapping_proof)
        target_artifact_id = str(
            uuid.uuid5(
                uuid.NAMESPACE_URL,
                "jdresume-single-case-handoff:" + mapping_proof_sha256,
            )
        )
        provenance = SyntheticStateObject(
            object_id=f"handoff-provenance:{mapping_proof_sha256[:24]}",
            object_type="control_checkpoint_rebinding_provenance",
            synthetic_value=_canonical_json(mapping_proof),
        )
        target_state = SyntheticEvalNodeState(
            case_id=bootstrap.case_id,
            completed_node_keys=list(source_state.completed_node_keys),
            next_node_keys=list(source_state.next_node_keys),
            state_objects=[
                source_state.state_objects[0].model_copy(deep=True),
                provenance,
            ],
            cumulative_input_tokens=source_state.cumulative_input_tokens,
            cumulative_output_tokens=source_state.cumulative_output_tokens,
            cumulative_actual_cost_yuan=(
                source_state.cumulative_actual_cost_yuan
            ),
        )
        target_binding = EvalStateArtifactBinding(
            artifact_id=target_artifact_id,
            run_id=target_run_id,
            shard_id=self.execution_preview.envelope.selected_shard.shard_id,
            case_id=bootstrap.case_id,
            node_key="extract_requirements",
            node_order=1,
            plan_sha256=bootstrap.plan_sha256,
            execution_envelope_sha256=bootstrap.execution_envelope_sha256,
            component_manifest_sha256=bootstrap.component_manifest_sha256,
            provider_binding_sha256=bootstrap.provider_binding_sha256,
        )
        target_existed = self._artifact_exists(target_artifact_id)
        try:
            target_receipt = self.artifact_store.save_checkpoint(
                binding=target_binding,
                state=target_state,
            )
            snapshot = self.executor.adopt_authenticated_checkpoint(
                artifact_receipt=target_receipt
            )
            repeated_snapshot = self.executor.adopt_authenticated_checkpoint(
                artifact_receipt=target_receipt
            )
        except Exception:
            if not target_existed:
                self.artifact_store.delete_artifact(target_artifact_id)
            raise
        if snapshot != repeated_snapshot:
            raise AgentServiceError(
                "single_case_handoff_idempotency_failed",
                "重复导入同一接力制品没有恢复为同一检查点。",
                500,
            )
        execution_confirmation = self.execution_control.prepare_token(
            snapshot=snapshot
        )
        if (
            snapshot.run_id != target_run_id
            or snapshot.case_id != bootstrap.case_id
            or snapshot.completed_node_keys != ["extract_requirements"]
            or snapshot.next_node_keys != ["extract_evidence"]
            or snapshot.checkpoint.artifact_id != target_artifact_id
            or execution_confirmation.binding.run_id != target_run_id
            or execution_confirmation.binding.case_id != bootstrap.case_id
            or execution_confirmation.binding.node_key != "extract_evidence"
            or execution_confirmation.binding.node_order != 2
            or execution_confirmation.binding.node_tool
            != "extract_resume_evidence"
            or execution_confirmation.binding.checkpoint_artifact_id
            != target_artifact_id
        ):
            raise AgentServiceError(
                "single_case_handoff_target_binding_invalid",
                "正式检查点或下一节点令牌没有绑定预期的六步运行。",
                500,
            )

        target_receipt_sha256 = _sha256_json(
            target_receipt.model_dump(mode="json")
        )
        handoff_manifest_sha256 = _sha256_json(
            {
                "mapping_proof_sha256": mapping_proof_sha256,
                "target_artifact_envelope_sha256": (
                    target_receipt.artifact_envelope_sha256
                ),
                "target_artifact_id": target_artifact_id,
                "target_receipt_sha256": target_receipt_sha256,
                "target_state_sha256": target_receipt.state_sha256,
            }
        )
        check_ids = [
            "current_bootstrap_manifest_bound",
            "source_result_binding_reverified",
            "source_artifact_receipt_reloaded",
            "source_artifact_aead_reauthenticated",
            "source_state_route_reverified",
            "source_output_hash_preserved",
            "source_to_target_mapping_proof_created",
            "target_run_identity_deterministic",
            "target_artifact_identity_distinct",
            "target_state_case_rebound",
            "target_state_route_preserved",
            "encrypted_provenance_chain_embedded",
            "target_artifact_full_binding_verified",
            "target_artifact_aead_authenticated",
            "source_artifact_preserved",
            "formal_checkpoint_imported",
            "formal_checkpoint_import_idempotent",
            "unique_next_node_recovered",
            "next_node_token_full_binding_verified",
            "token_issued_without_intent_or_execution_side_effects",
        ]
        return SingleCaseCheckpointHandoffResult(
            source_run_id=bootstrap.run_id,
            target_run_id=target_run_id,
            source_tool_case_id=bootstrap.source_tool_case_id,
            source_transaction_id=bootstrap.source_transaction_id,
            source_artifact_id=bootstrap.source_artifact_id,
            source_receipt_sha256=source_receipt_sha256,
            source_state_sha256=source_receipt.state_sha256,
            source_output_object_sha256=source_output_sha256,
            target_artifact_id=target_artifact_id,
            target_receipt_sha256=target_receipt_sha256,
            target_state_sha256=target_receipt.state_sha256,
            target_artifact_envelope_sha256=(
                target_receipt.artifact_envelope_sha256
            ),
            mapping_proof_sha256=mapping_proof_sha256,
            handoff_manifest_sha256=handoff_manifest_sha256,
            completed_node_keys=["extract_requirements"],
            next_request=bootstrap.next_request,
            cumulative_input_tokens=snapshot.checkpoint.cumulative_input_tokens,
            cumulative_output_tokens=snapshot.checkpoint.cumulative_output_tokens,
            cumulative_actual_cost_yuan=(
                snapshot.checkpoint.cumulative_actual_cost_yuan
            ),
            next_node_worst_case_cost_yuan=(
                bootstrap.next_node_worst_case_cost_yuan
            ),
            eval_budget_remaining_yuan=bootstrap.eval_budget_remaining_yuan,
            execution_confirmation=execution_confirmation,
            checks=[
                SingleCaseCheckpointHandoffCheck(check_id=check_id)
                for check_id in check_ids
            ],
        )

    def _artifact_exists(self, artifact_id: str) -> bool:
        try:
            self.artifact_store.load_receipt(artifact_id)
            return True
        except PersistenceError as exc:
            if exc.code == "eval_state_artifact_missing":
                return False
            raise AgentServiceError(
                "single_case_handoff_target_receipt_invalid",
                "目标检查点标识已经存在，但其认证收据无效。",
                409,
            ) from exc


def _canonical_json(payload: object) -> str:
    return json.dumps(
        payload,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )


def _sha256_json(payload: object) -> str:
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


def live_run_id_for_source_transaction(source_transaction_id: str) -> str:
    return "m4-5l-v2-six-step-" + source_transaction_id[:24]

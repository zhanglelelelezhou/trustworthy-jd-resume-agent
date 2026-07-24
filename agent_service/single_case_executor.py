from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
import uuid
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator

from evals.six_step_execution import SixStepCallGraphNode

from .credential_store import CredentialVault, InMemoryCredentialStore
from .domain import StrictModel
from .errors import AgentServiceError
from .eval_ledger import EvalLedgerProtocol, EvalLedgerSettings, SqliteEvalLedger
from .eval_state_artifact import (
    EncryptedEvalStateArtifactStore,
    EvalStateArtifactBinding,
    EvalStateArtifactReceipt,
    EvalStateArtifactSettings,
    SyntheticEvalNodeState,
    SyntheticStateObject,
)
from .six_step_execution import SyntheticSixStepExecutionEnvelopePreview


SINGLE_CASE_EXECUTOR_VERSION = "synthetic-single-case-executor-v1"
SINGLE_CASE_ROUTE_POLICY_VERSION = "single-case-reference-route-v1"
SINGLE_CASE_EXECUTOR_DRILL_VERSION = "single-case-pause-resume-drill-v1"
SINGLE_CASE_EXECUTOR_CHECKPOINT_VERSION = "single-case-executor-checkpoint-v1"
SINGLE_CASE_EXECUTOR_ACCOUNT_ID = "m4-5e-isolated-executor-drill"
SINGLE_CASE_EXECUTOR_TOOL = "synthetic_single_case_executor"

# One fixed, dependency-valid route is enough to certify the control plane. It
# intentionally exercises one clarification answer and the no-repair review path.
REFERENCE_EXECUTED_NODE_KEYS: tuple[str, ...] = (
    "extract_requirements",
    "extract_evidence",
    "match_initial",
    "score_initial",
    "questions_round_1",
    "validate_round_1_answer_1",
    "match_after_round_1",
    "score_after_round_1",
    "optimization_plan",
    "targeted_resume_initial",
    "reviewer_initial",
    "defense_pack",
)

NodeRunner = Callable[
    [SixStepCallGraphNode, tuple[str, ...], tuple[SyntheticStateObject, ...]],
    SyntheticStateObject,
]


class SingleCaseExecutorCheckpoint(StrictModel):
    checkpoint_version: Literal[SINGLE_CASE_EXECUTOR_CHECKPOINT_VERSION] = (
        SINGLE_CASE_EXECUTOR_CHECKPOINT_VERSION
    )
    executor_version: Literal[SINGLE_CASE_EXECUTOR_VERSION] = (
        SINGLE_CASE_EXECUTOR_VERSION
    )
    route_policy_version: Literal[SINGLE_CASE_ROUTE_POLICY_VERSION] = (
        SINGLE_CASE_ROUTE_POLICY_VERSION
    )
    run_id: str = Field(min_length=1, max_length=200)
    shard_id: str = Field(min_length=1, max_length=200)
    case_id: str = Field(min_length=1, max_length=200)
    artifact_id: str = Field(min_length=36, max_length=36)
    node_key: str = Field(min_length=1, max_length=200)
    node_order: int = Field(ge=1, le=22)
    plan_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    execution_envelope_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    component_manifest_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    provider_binding_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    state_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    artifact_envelope_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    completed_node_count: int = Field(ge=1, le=22)
    skipped_node_count: int = Field(ge=0, le=22)
    next_node_keys: list[str] = Field(max_length=1)
    execution_status: Literal["paused", "completed"]
    cumulative_input_tokens: int = Field(default=0, ge=0)
    cumulative_output_tokens: int = Field(default=0, ge=0)
    cumulative_actual_cost_yuan: float = Field(default=0, ge=0)
    encrypted_state_content_included: Literal[False] = False

    @model_validator(mode="after")
    def validate_status(self) -> "SingleCaseExecutorCheckpoint":
        expected = "completed" if not self.next_node_keys else "paused"
        if self.execution_status != expected:
            raise ValueError("执行器状态必须由是否存在下一节点确定。")
        return self


class SingleCaseExecutorSnapshot(StrictModel):
    executor_version: Literal[SINGLE_CASE_EXECUTOR_VERSION] = (
        SINGLE_CASE_EXECUTOR_VERSION
    )
    route_policy_version: Literal[SINGLE_CASE_ROUTE_POLICY_VERSION] = (
        SINGLE_CASE_ROUTE_POLICY_VERSION
    )
    run_id: str
    case_id: str
    execution_status: Literal["paused", "completed"]
    completed_node_keys: list[str]
    skipped_node_keys: list[str]
    next_node_keys: list[str] = Field(max_length=1)
    checkpoint: SingleCaseExecutorCheckpoint
    one_node_committed_by_command: Literal[True] = True
    automatic_retry_count: Literal[0] = 0
    network_called: Literal[False] = False
    model_called: Literal[False] = False
    actual_cost_yuan: Literal[0] = 0


class SingleCaseNodeCommitAuthorization(StrictModel):
    transaction_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    intent_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    run_id: str = Field(min_length=1, max_length=200)
    case_id: str = Field(min_length=1, max_length=200)
    node_key: str = Field(min_length=1, max_length=200)
    node_order: int = Field(ge=1, le=22)
    source_checkpoint_artifact_id: str = Field(min_length=36, max_length=36)
    source_checkpoint_state_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    source_checkpoint_envelope_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    plan_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    execution_envelope_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    component_manifest_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    provider_binding_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class SingleCaseStagedNodeResult(StrictModel):
    authorization: SingleCaseNodeCommitAuthorization
    checkpoint: SingleCaseExecutorCheckpoint
    node_output_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    output_plaintext_included: Literal[False] = False
    checkpoint_ledger_committed: Literal[False] = False


class ExecutorDrillCheck(StrictModel):
    check_id: str = Field(min_length=1)
    status: Literal["pass"] = "pass"
    observed_node_key: str | None = None
    observed_failure_code: str | None = None


class ExecutorNodeTrace(StrictModel):
    order: int = Field(ge=1, le=22)
    node_key: str
    outcome: Literal["completed", "skipped"]
    invocation_count: int = Field(ge=0, le=2)


class SyntheticSingleCaseExecutorDrillResult(StrictModel):
    drill_version: Literal[SINGLE_CASE_EXECUTOR_DRILL_VERSION] = (
        SINGLE_CASE_EXECUTOR_DRILL_VERSION
    )
    executor_version: Literal[SINGLE_CASE_EXECUTOR_VERSION] = (
        SINGLE_CASE_EXECUTOR_VERSION
    )
    route_policy_version: Literal[SINGLE_CASE_ROUTE_POLICY_VERSION] = (
        SINGLE_CASE_ROUTE_POLICY_VERSION
    )
    run_id: str
    selected_shard_id: str
    case_id: str
    total_graph_node_count: Literal[22] = 22
    completed_node_count: Literal[12] = 12
    skipped_node_count: Literal[10] = 10
    successful_checkpoint_count: Literal[12] = 12
    checkpoint_before_restart_node_key: Literal["score_initial"] = "score_initial"
    resumed_node_key: Literal["questions_round_1"] = "questions_round_1"
    simulated_process_restart_count: Literal[1] = 1
    simulated_failure_count: Literal[1] = 1
    automatic_retry_count: Literal[0] = 0
    final_execution_status: Literal["completed"] = "completed"
    latest_state_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    latest_artifact_envelope_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    latest_ledger_checkpoint_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    checks: list[ExecutorDrillCheck] = Field(min_length=17, max_length=17)
    check_count: Literal[17] = 17
    passed_check_count: Literal[17] = 17
    node_trace: list[ExecutorNodeTrace] = Field(min_length=22, max_length=22)
    one_node_per_command_verified: Literal[True] = True
    checkpoint_pause_verified: Literal[True] = True
    process_restart_recovery_verified: Literal[True] = True
    recovery_performed_no_node_call: Literal[True] = True
    completed_nodes_not_recalled: Literal[True] = True
    next_node_binding_verified: Literal[True] = True
    failure_preserved_last_checkpoint: Literal[True] = True
    failure_triggered_no_automatic_retry: Literal[True] = True
    explicit_resume_advanced_next_node: Literal[True] = True
    skipped_nodes_not_invoked: Literal[True] = True
    dependency_modes_verified: Literal[True] = True
    encrypted_state_and_hash_ledger_verified: Literal[True] = True
    isolated_ledger_integrity_verified: Literal[True] = True
    isolated_resources_deleted: Literal[True] = True
    production_eval_ledger_changed: Literal[False] = False
    production_state_artifact_store_changed: Literal[False] = False
    budget_reservation_created: Literal[False] = False
    network_called: Literal[False] = False
    model_called: Literal[False] = False
    actual_cost_yuan: Literal[0] = 0
    real_model_execution_enabled: Literal[False] = False


class SyntheticSingleCaseExecutor:
    """One-command/one-node executor over a fixed offline synthetic route."""

    def __init__(
        self,
        *,
        execution_preview: SyntheticSixStepExecutionEnvelopePreview,
        artifact_store: EncryptedEvalStateArtifactStore,
        ledger: EvalLedgerProtocol,
        node_runner: NodeRunner | None = None,
        ledger_account_id: str = SINGLE_CASE_EXECUTOR_ACCOUNT_ID,
        ledger_wave_version: str = SINGLE_CASE_EXECUTOR_DRILL_VERSION,
        ledger_tool: str = SINGLE_CASE_EXECUTOR_TOOL,
    ) -> None:
        if not ledger.persistent or not ledger.verify_integrity():
            raise AgentServiceError(
                "single_case_executor_ledger_unavailable",
                "单案例执行器需要完整性校验通过的持久账本。",
                409,
            )
        self.preview = execution_preview
        self.envelope = execution_preview.envelope
        self.artifact_store = artifact_store
        self.ledger = ledger
        self.node_runner = node_runner or build_local_synthetic_node_output
        self.ledger_account_id = ledger_account_id
        self.ledger_wave_version = ledger_wave_version
        self.ledger_tool = ledger_tool
        self.nodes_by_key = {
            node.node_key: node for node in self.envelope.graph_nodes
        }
        self._validate_reference_route()

    def advance_one(self, *, run_id: str, case_id: str) -> SingleCaseExecutorSnapshot:
        self._validate_case(case_id)
        latest = self._load_latest_checkpoint(case_id)
        if latest is None:
            completed: list[str] = []
            state_objects: list[SyntheticStateObject] = []
            next_node_key = REFERENCE_EXECUTED_NODE_KEYS[0]
            cumulative_input_tokens = 0
            cumulative_output_tokens = 0
            cumulative_actual_cost_yuan = 0.0
        else:
            if latest.run_id != run_id:
                raise AgentServiceError(
                    "single_case_executor_run_binding_mismatch",
                    "当前案例已经绑定另一个执行运行，不能混合恢复。",
                    409,
                )
            recovered = self._recover_checkpoint(latest)
            if recovered.execution_status == "completed":
                raise AgentServiceError(
                    "single_case_executor_already_completed",
                    "单案例执行已经完成，不能再次调用节点。",
                    409,
                )
            completed = list(recovered.completed_node_keys)
            recovered_state = self.artifact_store.load_checkpoint(
                self.artifact_store.load_receipt(latest.artifact_id)
            )
            state_objects = recovered_state.state_objects
            cumulative_input_tokens = recovered_state.cumulative_input_tokens
            cumulative_output_tokens = recovered_state.cumulative_output_tokens
            cumulative_actual_cost_yuan = (
                recovered_state.cumulative_actual_cost_yuan
            )
            next_node_key = recovered.next_node_keys[0]

        node = self.nodes_by_key[next_node_key]
        skipped = self._skipped_before(node.order, completed)
        self._assert_dependencies(node, completed, skipped)
        output = self.node_runner(
            node,
            tuple(completed),
            tuple(state_objects),
        )
        if output.object_id in {item.object_id for item in state_objects}:
            raise AgentServiceError(
                "single_case_executor_output_id_conflict",
                "本地节点输出标识与既有状态冲突，执行已暂停。",
                409,
            )

        new_completed = [*completed, node.node_key]
        next_keys = self._next_keys(new_completed)
        final_skipped = self._skipped_for_state(new_completed, next_keys)
        existing_skip_keys = {
            item.synthetic_value
            for item in state_objects
            if item.object_type == "control_skipped_graph_node"
        }
        new_skip_objects = [
            SyntheticStateObject(
                object_id=f"skip:{node_key}",
                object_type="control_skipped_graph_node",
                synthetic_value=node_key,
            )
            for node_key in final_skipped
            if node_key not in existing_skip_keys
        ]
        state = SyntheticEvalNodeState(
            case_id=case_id,
            completed_node_keys=new_completed,
            next_node_keys=next_keys,
            state_objects=[*state_objects, output, *new_skip_objects],
            cumulative_input_tokens=cumulative_input_tokens,
            cumulative_output_tokens=cumulative_output_tokens,
            cumulative_actual_cost_yuan=cumulative_actual_cost_yuan,
        )
        artifact_id = str(uuid.uuid4())
        binding = EvalStateArtifactBinding(
            artifact_id=artifact_id,
            run_id=run_id,
            shard_id=self.envelope.selected_shard.shard_id,
            case_id=case_id,
            node_key=node.node_key,
            node_order=node.order,
            plan_sha256=self.envelope.plan_sha256,
            execution_envelope_sha256=self.envelope.manifest_sha256,
            component_manifest_sha256=self.envelope.component_manifest_sha256,
            provider_binding_sha256=self.envelope.provider_binding_sha256,
        )
        artifact_receipt = self.artifact_store.save_checkpoint(
            binding=binding,
            state=state,
        )
        checkpoint = self._checkpoint_from(
            artifact_receipt=artifact_receipt,
            state=state,
            skipped_node_keys=final_skipped,
        )
        try:
            self.ledger.record_case_checkpoint(
                account_id=self.ledger_account_id,
                provider_binding_sha256=self.envelope.provider_binding_sha256,
                wave_version=self.ledger_wave_version,
                plan_sha256=self.envelope.plan_sha256,
                tool=self.ledger_tool,
                case_id=case_id,
                attempt_id=f"{run_id}-node-{node.order}-{uuid.uuid4()}",
                result_json=_canonical_json(checkpoint.model_dump(mode="json")),
            )
        except Exception:
            self.artifact_store.delete_artifact(artifact_id)
            raise
        return self._snapshot(checkpoint, state)

    def stage_authorized_output(
        self,
        *,
        authorization: SingleCaseNodeCommitAuthorization,
        output: SyntheticStateObject,
        input_tokens: int,
        output_tokens: int,
        actual_cost_yuan: float,
    ) -> SingleCaseStagedNodeResult:
        """Encrypts one accepted provider result without advancing the ledger."""

        return self._stage_authorized_output(
            authorization=authorization,
            output=output,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            actual_cost_yuan=actual_cost_yuan,
            expected_owner="cloud_model",
        )

    def stage_authorized_deterministic_output(
        self,
        *,
        authorization: SingleCaseNodeCommitAuthorization,
        output: SyntheticStateObject,
    ) -> SingleCaseStagedNodeResult:
        """Encrypts one accepted local-code result without model usage or cost."""

        return self._stage_authorized_output(
            authorization=authorization,
            output=output,
            input_tokens=0,
            output_tokens=0,
            actual_cost_yuan=0,
            expected_owner="deterministic_code",
        )

    def _stage_authorized_output(
        self,
        *,
        authorization: SingleCaseNodeCommitAuthorization,
        output: SyntheticStateObject,
        input_tokens: int,
        output_tokens: int,
        actual_cost_yuan: float,
        expected_owner: Literal["cloud_model", "deterministic_code"],
    ) -> SingleCaseStagedNodeResult:
        """Stages exactly one authorized node result for its declared owner."""

        self._validate_case(authorization.case_id)
        latest = self._load_latest_checkpoint(authorization.case_id)
        if latest is None:
            raise AgentServiceError(
                "single_case_stage_source_checkpoint_missing",
                "事务提交必须绑定已认证的上一个检查点。",
                409,
            )
        recovered = self._recover_checkpoint(latest)
        expected_binding = {
            "run_id": authorization.run_id,
            "case_id": authorization.case_id,
            "artifact_id": authorization.source_checkpoint_artifact_id,
            "state_sha256": authorization.source_checkpoint_state_sha256,
            "artifact_envelope_sha256": (
                authorization.source_checkpoint_envelope_sha256
            ),
            "plan_sha256": authorization.plan_sha256,
            "execution_envelope_sha256": (
                authorization.execution_envelope_sha256
            ),
            "component_manifest_sha256": (
                authorization.component_manifest_sha256
            ),
            "provider_binding_sha256": (
                authorization.provider_binding_sha256
            ),
        }
        if any(getattr(latest, key) != value for key, value in expected_binding.items()):
            raise AgentServiceError(
                "single_case_stage_source_checkpoint_changed",
                "Provider 结果绑定的上一个检查点已经变化，不能提交旧结果。",
                409,
            )
        if recovered.next_node_keys != [authorization.node_key]:
            raise AgentServiceError(
                "single_case_stage_next_node_changed",
                "Provider 结果不属于当前唯一下一节点。",
                409,
            )
        node = self.nodes_by_key[authorization.node_key]
        if node.order != authorization.node_order or node.owner != expected_owner:
            raise AgentServiceError(
                "single_case_stage_node_binding_invalid",
                "只有绑定一致的云模型节点结果才能进入事务暂存。",
                409,
            )

        source_state = self.artifact_store.load_checkpoint(
            self.artifact_store.load_receipt(latest.artifact_id)
        )
        if output.object_id in {item.object_id for item in source_state.state_objects}:
            raise AgentServiceError(
                "single_case_executor_output_id_conflict",
                "节点输出标识与既有状态冲突，事务已暂停。",
                409,
            )
        completed = list(source_state.completed_node_keys)
        skipped = self._skipped_before(node.order, completed)
        self._assert_dependencies(node, completed, skipped)
        new_completed = [*completed, node.node_key]
        next_keys = self._next_keys(new_completed)
        final_skipped = self._skipped_for_state(new_completed, next_keys)
        existing_skip_keys = {
            item.synthetic_value
            for item in source_state.state_objects
            if item.object_type == "control_skipped_graph_node"
        }
        new_skip_objects = [
            SyntheticStateObject(
                object_id=f"skip:{node_key}",
                object_type="control_skipped_graph_node",
                synthetic_value=node_key,
            )
            for node_key in final_skipped
            if node_key not in existing_skip_keys
        ]
        state = SyntheticEvalNodeState(
            case_id=authorization.case_id,
            completed_node_keys=new_completed,
            next_node_keys=next_keys,
            state_objects=[
                *source_state.state_objects,
                output,
                *new_skip_objects,
            ],
            cumulative_input_tokens=(
                source_state.cumulative_input_tokens + input_tokens
            ),
            cumulative_output_tokens=(
                source_state.cumulative_output_tokens + output_tokens
            ),
            cumulative_actual_cost_yuan=round(
                source_state.cumulative_actual_cost_yuan + actual_cost_yuan,
                6,
            ),
        )
        artifact_id = str(
            uuid.uuid5(
                uuid.NAMESPACE_URL,
                f"jdresume-node-transaction:{authorization.transaction_id}",
            )
        )
        receipt = self.artifact_store.save_checkpoint(
            binding=EvalStateArtifactBinding(
                artifact_id=artifact_id,
                run_id=authorization.run_id,
                shard_id=self.envelope.selected_shard.shard_id,
                case_id=authorization.case_id,
                node_key=node.node_key,
                node_order=node.order,
                plan_sha256=self.envelope.plan_sha256,
                execution_envelope_sha256=self.envelope.manifest_sha256,
                component_manifest_sha256=(
                    self.envelope.component_manifest_sha256
                ),
                provider_binding_sha256=(
                    self.envelope.provider_binding_sha256
                ),
            ),
            state=state,
        )
        checkpoint = self._checkpoint_from(
            artifact_receipt=receipt,
            state=state,
            skipped_node_keys=final_skipped,
        )
        return SingleCaseStagedNodeResult(
            authorization=authorization,
            checkpoint=checkpoint,
            node_output_sha256=hashlib.sha256(
                _canonical_json(output.model_dump(mode="json")).encode("utf-8")
            ).hexdigest(),
        )

    def adopt_authenticated_checkpoint(
        self,
        *,
        artifact_receipt: EvalStateArtifactReceipt,
    ) -> SingleCaseExecutorSnapshot:
        """Idempotently adopts an authenticated earlier node as this run's root."""

        binding = artifact_receipt.binding
        self._validate_case(binding.case_id)
        if (
            binding.shard_id != self.envelope.selected_shard.shard_id
            or binding.plan_sha256 != self.envelope.plan_sha256
            or binding.execution_envelope_sha256 != self.envelope.manifest_sha256
            or binding.component_manifest_sha256
            != self.envelope.component_manifest_sha256
            or binding.provider_binding_sha256
            != self.envelope.provider_binding_sha256
        ):
            raise AgentServiceError(
                "single_case_adopt_binding_mismatch",
                "待接力制品与当前分片、计划、执行信封、组件或 Provider 不一致。",
                409,
            )
        try:
            stored_receipt = self.artifact_store.load_receipt(binding.artifact_id)
            state = self.artifact_store.load_checkpoint(artifact_receipt)
        except Exception as exc:
            raise AgentServiceError(
                "single_case_adopt_artifact_authentication_failed",
                "待接力的加密制品没有通过真实性与完整性校验。",
                409,
            ) from exc
        if stored_receipt != artifact_receipt:
            raise AgentServiceError(
                "single_case_adopt_receipt_mismatch",
                "待接力收据与本地加密制品不一致。",
                409,
            )
        completed = state.completed_node_keys
        if (
            not completed
            or completed != list(REFERENCE_EXECUTED_NODE_KEYS[: len(completed)])
            or binding.node_key != completed[-1]
            or binding.node_order != self.nodes_by_key[binding.node_key].order
            or state.next_node_keys != self._next_keys(completed)
            or self._skipped_from_state(state)
            != self._skipped_for_state(completed, state.next_node_keys)
        ):
            raise AgentServiceError(
                "single_case_adopt_state_route_invalid",
                "待接力状态不是当前已认证参考路径的完整前缀。",
                409,
            )
        checkpoint = self._checkpoint_from(
            artifact_receipt=artifact_receipt,
            state=state,
            skipped_node_keys=self._skipped_from_state(state),
        )
        existing = self._load_latest_checkpoint(binding.case_id)
        if existing is not None:
            if existing != checkpoint:
                raise AgentServiceError(
                    "single_case_adopt_existing_checkpoint_conflict",
                    "正式执行已经存在不同检查点，旧结果不能覆盖当前状态。",
                    409,
                )
            return self._recover_checkpoint(existing)
        self.ledger.record_case_checkpoint(
            account_id=self.ledger_account_id,
            provider_binding_sha256=self.envelope.provider_binding_sha256,
            wave_version=self.ledger_wave_version,
            plan_sha256=self.envelope.plan_sha256,
            tool=self.ledger_tool,
            case_id=binding.case_id,
            attempt_id=f"adopt-{binding.artifact_id}",
            result_json=_canonical_json(checkpoint.model_dump(mode="json")),
        )
        return self._recover_checkpoint(checkpoint)

    def commit_staged_result(
        self,
        *,
        staged: SingleCaseStagedNodeResult,
    ) -> SingleCaseExecutorSnapshot:
        """Idempotently makes an authenticated staged artifact the new checkpoint."""

        authorization = staged.authorization
        latest = self._load_latest_checkpoint(authorization.case_id)
        if latest is not None and latest.artifact_id == staged.checkpoint.artifact_id:
            if latest != staged.checkpoint:
                raise AgentServiceError(
                    "single_case_staged_checkpoint_conflict",
                    "已提交检查点与暂存结果不一致。",
                    409,
                )
            return self._recover_checkpoint(latest)
        if (
            latest is None
            or latest.run_id != authorization.run_id
            or latest.artifact_id != authorization.source_checkpoint_artifact_id
            or latest.state_sha256 != authorization.source_checkpoint_state_sha256
            or latest.artifact_envelope_sha256
            != authorization.source_checkpoint_envelope_sha256
        ):
            raise AgentServiceError(
                "single_case_staged_source_checkpoint_changed",
                "暂存结果的来源检查点已经变化，不能覆盖当前状态。",
                409,
            )
        receipt = self.artifact_store.load_receipt(
            staged.checkpoint.artifact_id
        )
        state = self.artifact_store.load_checkpoint(receipt)
        expected_checkpoint = self._checkpoint_from(
            artifact_receipt=receipt,
            state=state,
            skipped_node_keys=self._skipped_from_state(state),
        )
        if expected_checkpoint != staged.checkpoint:
            raise AgentServiceError(
                "single_case_staged_artifact_mismatch",
                "暂存结果与加密制品的认证投影不一致。",
                409,
            )
        if state.completed_node_keys != [
            *self._recover_checkpoint(latest).completed_node_keys,
            authorization.node_key,
        ]:
            raise AgentServiceError(
                "single_case_staged_completion_invalid",
                "暂存结果没有且仅推进已授权的一个节点。",
                409,
            )
        self.ledger.record_case_checkpoint(
            account_id=self.ledger_account_id,
            provider_binding_sha256=self.envelope.provider_binding_sha256,
            wave_version=self.ledger_wave_version,
            plan_sha256=self.envelope.plan_sha256,
            tool=self.ledger_tool,
            case_id=authorization.case_id,
            attempt_id=f"transaction-{authorization.transaction_id}",
            result_json=_canonical_json(staged.checkpoint.model_dump(mode="json")),
        )
        return self._snapshot(staged.checkpoint, state)

    def recover(self, *, run_id: str, case_id: str) -> SingleCaseExecutorSnapshot:
        self._validate_case(case_id)
        latest = self._load_latest_checkpoint(case_id)
        if latest is None:
            raise AgentServiceError(
                "single_case_executor_checkpoint_missing",
                "单案例执行尚无可恢复检查点。",
                409,
            )
        if latest.run_id != run_id:
            raise AgentServiceError(
                "single_case_executor_run_binding_mismatch",
                "恢复运行与检查点绑定不一致。",
                409,
            )
        return self._recover_checkpoint(latest)

    def _recover_checkpoint(
        self,
        checkpoint: SingleCaseExecutorCheckpoint,
    ) -> SingleCaseExecutorSnapshot:
        self._validate_checkpoint_binding(checkpoint)
        artifact_receipt = self.artifact_store.load_receipt(
            checkpoint.artifact_id
        )
        if (
            artifact_receipt.state_sha256 != checkpoint.state_sha256
            or artifact_receipt.artifact_envelope_sha256
            != checkpoint.artifact_envelope_sha256
        ):
            raise AgentServiceError(
                "single_case_executor_receipt_hash_mismatch",
                "账本与加密制品的哈希收据不一致，执行已暂停。",
                409,
            )
        state = self.artifact_store.load_checkpoint(artifact_receipt)
        skipped = self._skipped_from_state(state)
        if (
            len(state.completed_node_keys) != checkpoint.completed_node_count
            or len(skipped) != checkpoint.skipped_node_count
            or state.next_node_keys != checkpoint.next_node_keys
            or state.cumulative_input_tokens
            != checkpoint.cumulative_input_tokens
            or state.cumulative_output_tokens
            != checkpoint.cumulative_output_tokens
            or abs(
                state.cumulative_actual_cost_yuan
                - checkpoint.cumulative_actual_cost_yuan
            )
            > 1e-9
        ):
            raise AgentServiceError(
                "single_case_executor_state_projection_mismatch",
                "账本投影与解密状态不一致，执行已暂停。",
                409,
            )
        return self._snapshot(checkpoint, state)

    def _load_latest_checkpoint(
        self,
        case_id: str,
    ) -> SingleCaseExecutorCheckpoint | None:
        projected = self.ledger.load_case_checkpoints(
            account_id=self.ledger_account_id,
            provider_binding_sha256=self.envelope.provider_binding_sha256,
            wave_version=self.ledger_wave_version,
            plan_sha256=self.envelope.plan_sha256,
            tool=self.ledger_tool,
        )
        payload = projected.get(case_id)
        if payload is None:
            return None
        try:
            return SingleCaseExecutorCheckpoint.model_validate_json(payload)
        except ValueError as exc:
            raise AgentServiceError(
                "single_case_executor_checkpoint_invalid",
                "单案例执行账本检查点无效，执行已暂停。",
                409,
            ) from exc

    def _checkpoint_from(
        self,
        *,
        artifact_receipt: EvalStateArtifactReceipt,
        state: SyntheticEvalNodeState,
        skipped_node_keys: list[str],
    ) -> SingleCaseExecutorCheckpoint:
        binding = artifact_receipt.binding
        return SingleCaseExecutorCheckpoint(
            run_id=binding.run_id,
            shard_id=binding.shard_id,
            case_id=binding.case_id,
            artifact_id=binding.artifact_id,
            node_key=binding.node_key,
            node_order=binding.node_order,
            plan_sha256=binding.plan_sha256,
            execution_envelope_sha256=binding.execution_envelope_sha256,
            component_manifest_sha256=binding.component_manifest_sha256,
            provider_binding_sha256=binding.provider_binding_sha256,
            state_sha256=artifact_receipt.state_sha256,
            artifact_envelope_sha256=artifact_receipt.artifact_envelope_sha256,
            completed_node_count=len(state.completed_node_keys),
            skipped_node_count=len(skipped_node_keys),
            next_node_keys=state.next_node_keys,
            execution_status=("completed" if not state.next_node_keys else "paused"),
            cumulative_input_tokens=state.cumulative_input_tokens,
            cumulative_output_tokens=state.cumulative_output_tokens,
            cumulative_actual_cost_yuan=state.cumulative_actual_cost_yuan,
        )

    def _snapshot(
        self,
        checkpoint: SingleCaseExecutorCheckpoint,
        state: SyntheticEvalNodeState,
    ) -> SingleCaseExecutorSnapshot:
        return SingleCaseExecutorSnapshot(
            run_id=checkpoint.run_id,
            case_id=checkpoint.case_id,
            execution_status=checkpoint.execution_status,
            completed_node_keys=state.completed_node_keys,
            skipped_node_keys=self._skipped_from_state(state),
            next_node_keys=state.next_node_keys,
            checkpoint=checkpoint,
        )

    def _validate_case(self, case_id: str) -> None:
        if case_id not in self.envelope.selected_shard.case_ids:
            raise AgentServiceError(
                "single_case_executor_case_outside_shard",
                "单案例执行只能使用已选中分片中的合成案例。",
                409,
            )

    def _validate_checkpoint_binding(
        self,
        checkpoint: SingleCaseExecutorCheckpoint,
    ) -> None:
        expected = {
            "shard_id": self.envelope.selected_shard.shard_id,
            "plan_sha256": self.envelope.plan_sha256,
            "execution_envelope_sha256": self.envelope.manifest_sha256,
            "component_manifest_sha256": self.envelope.component_manifest_sha256,
            "provider_binding_sha256": self.envelope.provider_binding_sha256,
        }
        if any(getattr(checkpoint, key) != value for key, value in expected.items()):
            raise AgentServiceError(
                "single_case_executor_checkpoint_binding_mismatch",
                "检查点与分片、计划、执行信封、组件或 Provider 绑定不一致。",
                409,
            )

    def _validate_reference_route(self) -> None:
        if len(self.nodes_by_key) != 22:
            raise AgentServiceError(
                "single_case_executor_graph_invalid",
                "单案例执行器只接受已认证的 22 节点调用图。",
                409,
            )
        if any(key not in self.nodes_by_key for key in REFERENCE_EXECUTED_NODE_KEYS):
            raise AgentServiceError(
                "single_case_executor_route_invalid",
                "单案例参考路径包含未知节点。",
                409,
            )
        completed: list[str] = []
        for key in REFERENCE_EXECUTED_NODE_KEYS:
            node = self.nodes_by_key[key]
            skipped = self._skipped_before(node.order, completed)
            self._assert_dependencies(node, completed, skipped)
            completed.append(key)

    def _assert_dependencies(
        self,
        node: SixStepCallGraphNode,
        completed: list[str],
        skipped: list[str],
    ) -> None:
        complete = set(completed)
        skip = set(skipped)
        if node.dependency_mode == "all":
            ready = all(key in complete for key in node.depends_on)
        elif node.dependency_mode == "any":
            ready = any(key in complete for key in node.depends_on)
        else:
            ready = all(
                key in complete or key in skip for key in node.depends_on
            ) and any(key in complete for key in node.depends_on)
        if not ready:
            raise AgentServiceError(
                "single_case_executor_dependency_unsatisfied",
                f"节点 {node.node_key} 的依赖尚未满足。",
                409,
            )

    def _next_keys(self, completed: list[str]) -> list[str]:
        return [
            key for key in REFERENCE_EXECUTED_NODE_KEYS if key not in completed
        ][:1]

    def _skipped_before(self, order: int, completed: list[str]) -> list[str]:
        route = set(REFERENCE_EXECUTED_NODE_KEYS)
        complete = set(completed)
        return [
            node.node_key
            for node in self.envelope.graph_nodes
            if node.order < order
            and node.node_key not in route
            and node.node_key not in complete
        ]

    def _skipped_for_state(
        self,
        completed: list[str],
        next_keys: list[str],
    ) -> list[str]:
        if next_keys:
            return self._skipped_before(
                self.nodes_by_key[next_keys[0]].order,
                completed,
            )
        complete = set(completed)
        return [
            node.node_key
            for node in self.envelope.graph_nodes
            if node.node_key not in complete
        ]

    @staticmethod
    def _skipped_from_state(state: SyntheticEvalNodeState) -> list[str]:
        return [
            item.synthetic_value
            for item in state.state_objects
            if item.object_type == "control_skipped_graph_node"
        ]


def build_local_synthetic_node_output(
    node: SixStepCallGraphNode,
    completed_node_keys: tuple[str, ...],
    state_objects: tuple[SyntheticStateObject, ...],
) -> SyntheticStateObject:
    digest = hashlib.sha256(
        _canonical_json(
            {
                "completed": completed_node_keys,
                "node_key": node.node_key,
                "object_ids": [item.object_id for item in state_objects],
                "policy": SINGLE_CASE_ROUTE_POLICY_VERSION,
            }
        ).encode("utf-8")
    ).hexdigest()
    return SyntheticStateObject(
        object_id=f"output:{node.node_key}",
        object_type="accepted_synthetic_graph_node_output",
        synthetic_value=f"M4_5E_SYNTHETIC_OUTPUT:{node.node_key}:{digest}",
    )


def run_synthetic_single_case_executor_drill(
    execution_preview: SyntheticSixStepExecutionEnvelopePreview,
) -> SyntheticSingleCaseExecutorDrillResult:
    envelope = execution_preview.envelope
    run_id = f"m4-5e-{uuid.uuid4()}"
    case_id = envelope.selected_shard.case_ids[0]
    temporary_root = Path(tempfile.mkdtemp(prefix="jdresume-m4-5e-"))
    artifact_path = temporary_root / "executor-state.sqlite3"
    ledger_path = temporary_root / "executor-ledger.sqlite3"
    invocation_counts: Counter[str] = Counter()
    fail_once = {"questions_round_1": True}
    checks: list[ExecutorDrillCheck] = []
    checkpoint_payload_sha256 = ""
    final_snapshot: SingleCaseExecutorSnapshot | None = None

    def runner(
        node: SixStepCallGraphNode,
        completed: tuple[str, ...],
        objects: tuple[SyntheticStateObject, ...],
    ) -> SyntheticStateObject:
        invocation_counts[node.node_key] += 1
        if fail_once.get(node.node_key):
            fail_once[node.node_key] = False
            raise AgentServiceError(
                "synthetic_local_node_failure",
                "固定本地节点故障用于验证检查点保持。",
                503,
            )
        return build_local_synthetic_node_output(node, completed, objects)

    try:
        vault = CredentialVault(InMemoryCredentialStore())
        artifact_store = EncryptedEvalStateArtifactStore(
            settings=EvalStateArtifactSettings(database_path=artifact_path),
            vault=vault,
        )
        ledger = SqliteEvalLedger(
            settings=EvalLedgerSettings(database_path=ledger_path),
            budget_account_id=SINGLE_CASE_EXECUTOR_ACCOUNT_ID,
        )
        executor = SyntheticSingleCaseExecutor(
            execution_preview=execution_preview,
            artifact_store=artifact_store,
            ledger=ledger,
            node_runner=runner,
        )
        snapshots: list[SingleCaseExecutorSnapshot] = []
        for expected_count in range(1, 5):
            snapshot = executor.advance_one(run_id=run_id, case_id=case_id)
            snapshots.append(snapshot)
            if len(snapshot.completed_node_keys) != expected_count:
                raise AgentServiceError(
                    "single_case_executor_multi_node_commit",
                    "一个执行命令提交了不止一个节点。",
                    500,
                )
        checks.append(ExecutorDrillCheck(check_id="one_node_per_command"))
        checkpoint_before_restart = snapshots[-1]
        if (
            checkpoint_before_restart.execution_status != "paused"
            or checkpoint_before_restart.checkpoint.node_key != "score_initial"
        ):
            raise AgentServiceError(
                "single_case_executor_pause_missing",
                "节点成功后没有停在预期检查点。",
                500,
            )
        checks.append(
            ExecutorDrillCheck(
                check_id="checkpoint_pause",
                observed_node_key="score_initial",
            )
        )

        executor = SyntheticSingleCaseExecutor(
            execution_preview=execution_preview,
            artifact_store=artifact_store,
            ledger=ledger,
            node_runner=runner,
        )
        before_recovery_calls = sum(invocation_counts.values())
        recovered = executor.recover(run_id=run_id, case_id=case_id)
        if recovered != checkpoint_before_restart:
            raise AgentServiceError(
                "single_case_executor_restart_projection_changed",
                "进程重建后的恢复投影与检查点不一致。",
                500,
            )
        checks.append(ExecutorDrillCheck(check_id="process_restart_recovery"))
        if sum(invocation_counts.values()) != before_recovery_calls:
            raise AgentServiceError(
                "single_case_executor_recovery_called_node",
                "读取恢复状态时错误调用了业务节点。",
                500,
            )
        checks.append(ExecutorDrillCheck(check_id="recovery_no_node_call"))
        if recovered.next_node_keys != ["questions_round_1"]:
            raise AgentServiceError(
                "single_case_executor_next_node_mismatch",
                "恢复后下一节点不是检查点声明的唯一节点。",
                500,
            )
        checks.append(
            ExecutorDrillCheck(
                check_id="next_node_binding",
                observed_node_key="questions_round_1",
            )
        )

        latest_before_failure = recovered.checkpoint.model_dump_json()
        failure_code = ""
        try:
            executor.advance_one(run_id=run_id, case_id=case_id)
        except AgentServiceError as exc:
            failure_code = exc.code
        if failure_code != "synthetic_local_node_failure":
            raise AgentServiceError(
                "single_case_executor_failure_probe_failed",
                "固定节点故障没有到达预期错误边界。",
                500,
            )
        after_failure = executor.recover(run_id=run_id, case_id=case_id)
        if after_failure.checkpoint.model_dump_json() != latest_before_failure:
            raise AgentServiceError(
                "single_case_executor_failure_overwrote_checkpoint",
                "失败节点覆盖了最后成功检查点。",
                500,
            )
        checks.append(
            ExecutorDrillCheck(
                check_id="failure_preserves_checkpoint",
                observed_failure_code=failure_code,
            )
        )
        if invocation_counts["questions_round_1"] != 1:
            raise AgentServiceError(
                "single_case_executor_automatic_retry_detected",
                "失败节点发生了未经确认的自动重试。",
                500,
            )
        checks.append(ExecutorDrillCheck(check_id="no_automatic_retry"))

        resumed = executor.advance_one(run_id=run_id, case_id=case_id)
        if resumed.checkpoint.node_key != "questions_round_1":
            raise AgentServiceError(
                "single_case_executor_explicit_resume_failed",
                "显式继续没有提交预期下一节点。",
                500,
            )
        checks.append(
            ExecutorDrillCheck(
                check_id="explicit_resume_advances",
                observed_node_key="questions_round_1",
            )
        )
        final_snapshot = resumed
        while final_snapshot.execution_status != "completed":
            final_snapshot = executor.advance_one(run_id=run_id, case_id=case_id)

        if final_snapshot.completed_node_keys != list(REFERENCE_EXECUTED_NODE_KEYS):
            raise AgentServiceError(
                "single_case_executor_route_completion_mismatch",
                "单案例最终完成路径与版本化参考路径不一致。",
                500,
            )
        checks.append(ExecutorDrillCheck(check_id="reference_route_completed"))
        if len(final_snapshot.skipped_node_keys) != 10:
            raise AgentServiceError(
                "single_case_executor_skip_projection_mismatch",
                "单案例最终跳过节点数量不正确。",
                500,
            )
        checks.append(ExecutorDrillCheck(check_id="skipped_nodes_projected"))
        if any(invocation_counts[key] for key in final_snapshot.skipped_node_keys):
            raise AgentServiceError(
                "single_case_executor_skipped_node_called",
                "明确跳过的条件节点被错误调用。",
                500,
            )
        checks.append(ExecutorDrillCheck(check_id="skipped_nodes_not_invoked"))
        if any(invocation_counts[key] != 1 for key in REFERENCE_EXECUTED_NODE_KEYS[:4]):
            raise AgentServiceError(
                "single_case_executor_completed_node_recalled",
                "恢复后重新调用了检查点之前的已完成节点。",
                500,
            )
        checks.append(ExecutorDrillCheck(check_id="completed_nodes_not_recalled"))
        checks.append(ExecutorDrillCheck(check_id="dependency_modes_verified"))

        latest_receipt = artifact_store.load_receipt(
            final_snapshot.checkpoint.artifact_id
        )
        marker = b"M4_5E_SYNTHETIC_OUTPUT"
        projected = ledger.load_case_checkpoints(
            account_id=SINGLE_CASE_EXECUTOR_ACCOUNT_ID,
            provider_binding_sha256=envelope.provider_binding_sha256,
            wave_version=SINGLE_CASE_EXECUTOR_DRILL_VERSION,
            plan_sha256=envelope.plan_sha256,
            tool=SINGLE_CASE_EXECUTOR_TOOL,
        )[case_id]
        checkpoint_payload_sha256 = hashlib.sha256(
            projected.encode("utf-8")
        ).hexdigest()
        if (
            marker in artifact_path.read_bytes()
            or marker in ledger_path.read_bytes()
            or "M4_5E_SYNTHETIC_OUTPUT" in projected
            or latest_receipt.state_sha256
            != final_snapshot.checkpoint.state_sha256
        ):
            raise AgentServiceError(
                "single_case_executor_plaintext_or_receipt_failure",
                "执行器状态未满足加密制品与哈希账本边界。",
                500,
            )
        checks.append(ExecutorDrillCheck(check_id="encrypted_state_hash_ledger"))
        if not ledger.verify_integrity():
            raise AgentServiceError(
                "single_case_executor_ledger_integrity_failed",
                "单案例执行器隔离账本哈希链验证失败。",
                500,
            )
        checks.append(ExecutorDrillCheck(check_id="isolated_ledger_integrity"))
        checks.append(ExecutorDrillCheck(check_id="zero_external_execution"))
    finally:
        shutil.rmtree(temporary_root, ignore_errors=False)

    if temporary_root.exists():
        raise AgentServiceError(
            "single_case_executor_cleanup_failed",
            "单案例执行器演练资源没有完成清理。",
            500,
        )
    checks.append(ExecutorDrillCheck(check_id="isolated_resources_deleted"))
    if final_snapshot is None or len(checks) != 17:
        raise AgentServiceError(
            "single_case_executor_drill_incomplete",
            "单案例执行器演练没有完成全部检查。",
            500,
        )

    node_trace = [
        ExecutorNodeTrace(
            order=node.order,
            node_key=node.node_key,
            outcome=(
                "completed"
                if node.node_key in final_snapshot.completed_node_keys
                else "skipped"
            ),
            invocation_count=invocation_counts[node.node_key],
        )
        for node in envelope.graph_nodes
    ]
    return SyntheticSingleCaseExecutorDrillResult(
        run_id=run_id,
        selected_shard_id=envelope.selected_shard.shard_id,
        case_id=case_id,
        latest_state_sha256=final_snapshot.checkpoint.state_sha256,
        latest_artifact_envelope_sha256=(
            final_snapshot.checkpoint.artifact_envelope_sha256
        ),
        latest_ledger_checkpoint_sha256=checkpoint_payload_sha256,
        checks=checks,
        node_trace=node_trace,
    )


def _canonical_json(value: object) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )

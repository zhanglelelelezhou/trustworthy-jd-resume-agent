from __future__ import annotations

import hashlib
import json
from typing import Literal

from pydantic import Field

from .domain import StrictModel
from .errors import AgentServiceError, PersistenceError
from .eval_state_artifact import EncryptedEvalStateArtifactStore
from .extract_requirements_eval import build_extract_requirements_calibration_cases
from .single_case_executor import (
    REFERENCE_EXECUTED_NODE_KEYS,
    SINGLE_CASE_EXECUTOR_VERSION,
)
from .single_case_six_step_preflight import (
    SELECTED_CASE_ID,
    MaterializedInitialNodeRequest,
    SingleCaseSixStepLivePreflight,
)
from .single_node_canary_execution import (
    SINGLE_NODE_CANARY_EXECUTION_RUN_ID,
    SingleNodeCanaryRunResult,
)
from .six_step_execution import SyntheticSixStepExecutionEnvelopePreview


SINGLE_CASE_EXECUTION_BOOTSTRAP_VERSION = (
    "single-case-live-execution-bootstrap-v1"
)
SINGLE_CASE_LIVE_LEDGER_ACCOUNT_ID = "synthetic-six-step"
SINGLE_CASE_LIVE_WAVE_VERSION = "single-case-six-step-live-v2"
SINGLE_CASE_LIVE_LEDGER_TOOL = "synthetic_single_case_live_executor"


class SingleCaseBootstrapCheck(StrictModel):
    check_id: str = Field(min_length=1)
    status: Literal["pass"] = "pass"


class SingleCaseExecutionBootstrapPreview(StrictModel):
    preview_version: Literal[SINGLE_CASE_EXECUTION_BOOTSTRAP_VERSION] = (
        SINGLE_CASE_EXECUTION_BOOTSTRAP_VERSION
    )
    executor_version: Literal[SINGLE_CASE_EXECUTOR_VERSION] = (
        SINGLE_CASE_EXECUTOR_VERSION
    )
    run_id: Literal[SINGLE_NODE_CANARY_EXECUTION_RUN_ID] = (
        SINGLE_NODE_CANARY_EXECUTION_RUN_ID
    )
    case_id: Literal[SELECTED_CASE_ID] = SELECTED_CASE_ID
    source_tool_case_id: str = Field(min_length=1)
    source_transaction_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    source_artifact_id: str = Field(min_length=36, max_length=36)
    source_artifact_state_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    source_artifact_envelope_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    source_receipt_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    source_output_object_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    plan_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    execution_envelope_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    component_manifest_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    provider_binding_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    completed_node_count: Literal[1] = 1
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
    check_count: Literal[21] = 21
    passed_check_count: Literal[21] = 21
    checks: list[SingleCaseBootstrapCheck] = Field(min_length=21, max_length=21)
    bootstrap_manifest_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    source_result_plaintext_included: Literal[False] = False
    source_artifact_authenticated: Literal[True] = True
    source_checkpoint_ready_for_controlled_rebinding: Literal[True] = True
    direct_cross_case_adoption_forbidden: Literal[True] = True
    one_node_per_future_command: Literal[True] = True
    downstream_prompt_materialization_deferred: Literal[True] = True
    checkpoint_import_performed: Literal[False] = False
    execution_token_issued: Literal[False] = False
    execution_endpoint_available: Literal[False] = False
    budget_reservation_created: Literal[False] = False
    request_audit_written: Literal[False] = False
    network_called: Literal[False] = False
    model_called: Literal[False] = False
    actual_cost_yuan: Literal[0] = 0


def build_single_case_execution_bootstrap_preview(
    *,
    execution_preview: SyntheticSixStepExecutionEnvelopePreview,
    preflight: SingleCaseSixStepLivePreflight,
    single_node_canary_result: SingleNodeCanaryRunResult | None,
    artifact_store: EncryptedEvalStateArtifactStore,
) -> SingleCaseExecutionBootstrapPreview:
    result = single_node_canary_result
    if (
        result is None
        or result.status != "completed"
        or result.eval_gate != "pass"
        or not result.provider_result_durably_staged
        or not result.encrypted_result_artifact_id
    ):
        raise AgentServiceError(
            "single_case_bootstrap_source_not_ready",
            "首节点真实结果尚未通过并完成加密暂存，不能建立六步执行检查点。",
            409,
        )
    if (
        preflight.passed_check_count != preflight.check_count
        or preflight.execution_envelope_sha256 == ""
        or preflight.single_node_canary_transaction_id != result.transaction_id
    ):
        raise AgentServiceError(
            "single_case_bootstrap_preflight_binding_changed",
            "六步预检未通过，或与首节点真实结果的事务绑定已变化。",
            409,
        )
    source_case = next(
        (
            item
            for item in build_extract_requirements_calibration_cases()
            if item.case_id == result.synthetic_case_id
        ),
        None,
    )
    if (
        source_case is None
        or source_case.role_key != preflight.fixture.role_key
        or source_case.job_description != preflight.fixture.job_description
    ):
        raise AgentServiceError(
            "single_case_bootstrap_source_case_mapping_invalid",
            "首节点工具案例不能通过角色与精确材料映射到当前六步场景。",
            409,
        )
    try:
        receipt = artifact_store.load_receipt(result.encrypted_result_artifact_id)
        state = artifact_store.load_checkpoint(receipt)
    except PersistenceError as exc:
        raise AgentServiceError(
            "single_case_bootstrap_artifact_authentication_failed",
            "首节点加密制品没有通过收据、哈希或解密认证。",
            409,
        ) from exc
    binding = receipt.binding
    expected_binding = {
        "run_id": SINGLE_NODE_CANARY_EXECUTION_RUN_ID,
        "shard_id": execution_preview.envelope.selected_shard.shard_id,
        "case_id": result.synthetic_case_id,
        "node_key": "extract_requirements",
        "node_order": 1,
        "plan_sha256": preflight.plan_sha256,
        "execution_envelope_sha256": preflight.execution_envelope_sha256,
        "component_manifest_sha256": preflight.component_manifest_sha256,
        "provider_binding_sha256": preflight.provider_binding_sha256,
    }
    if any(getattr(binding, key) != value for key, value in expected_binding.items()):
        raise AgentServiceError(
            "single_case_bootstrap_artifact_binding_changed",
            "首节点加密制品与当前案例、计划、组件或 Provider 绑定不一致。",
            409,
        )
    if (
        state.case_id != result.synthetic_case_id
        or state.completed_node_keys != [REFERENCE_EXECUTED_NODE_KEYS[0]]
        or state.next_node_keys != [REFERENCE_EXECUTED_NODE_KEYS[1]]
        or len(state.state_objects) != 1
        or state.state_objects[0].object_type
        != "staged_single_node_provider_output"
    ):
        raise AgentServiceError(
            "single_case_bootstrap_state_route_invalid",
            "首节点加密状态不是六步参考路径所需的唯一合法前缀。",
            409,
        )
    if (
        result.input_tokens is None
        or result.output_tokens is None
        or result.actual_cost_yuan is None
        or state.cumulative_input_tokens != result.input_tokens
        or state.cumulative_output_tokens != result.output_tokens
        or abs(state.cumulative_actual_cost_yuan - result.actual_cost_yuan) > 1e-9
    ):
        raise AgentServiceError(
            "single_case_bootstrap_usage_projection_mismatch",
            "首节点结果、预算结算与加密状态中的累计用量不一致。",
            409,
        )
    if len(preflight.materialized_initial_requests) != 2:
        raise AgentServiceError(
            "single_case_bootstrap_next_request_missing",
            "六步预检没有提供唯一的下一节点精确请求。",
            409,
        )
    first_request, next_request = preflight.materialized_initial_requests
    if (
        first_request.payload_sha256 != result.payload_sha256
        or next_request.node_order != 2
        or next_request.node_key != "extract_evidence"
        or next_request.tool != "extract_resume_evidence"
        or preflight.node_preflights[1].node_key != next_request.node_key
        or preflight.node_preflights[1].context_resolution != "materialized_now"
    ):
        raise AgentServiceError(
            "single_case_bootstrap_next_request_binding_changed",
            "下一节点请求与已通过的首节点、调用图或 Context 合同不一致。",
            409,
        )
    if next_request.materialized_worst_case_cost_yuan > (
        preflight.eval_budget_remaining_yuan + 1e-9
    ):
        raise AgentServiceError(
            "model_budget_exceeded",
            "下一节点费用上限超过当前 Eval 剩余预算。",
            409,
        )

    receipt_json = receipt.model_dump(mode="json")
    source_receipt_sha256 = _sha256_json(receipt_json)
    source_output_object_sha256 = _sha256_json(
        state.state_objects[0].model_dump(mode="json")
    )
    unsigned = {
        "case_id": SELECTED_CASE_ID,
        "next_request_sha256": next_request.payload_sha256,
        "preview_version": SINGLE_CASE_EXECUTION_BOOTSTRAP_VERSION,
        "source_artifact_id": binding.artifact_id,
        "source_receipt_sha256": source_receipt_sha256,
        "source_state_sha256": receipt.state_sha256,
        "source_transaction_id": result.transaction_id,
        "source_tool_case_id": result.synthetic_case_id,
    }
    checks = [
        "single_node_result_completed_and_eval_passed",
        "single_node_result_encrypted_before_handoff",
        "single_case_preflight_passed",
        "source_transaction_bound_to_preflight",
        "source_artifact_receipt_loaded",
        "source_artifact_aead_authenticated",
        "source_run_binding_verified",
        "source_shard_and_case_binding_verified",
        "source_tool_case_to_six_step_case_mapping_verified",
        "source_plan_binding_verified",
        "source_component_binding_verified",
        "source_provider_binding_verified",
        "source_node_order_verified",
        "source_state_route_prefix_verified",
        "source_state_object_count_and_type_verified",
        "source_usage_and_cost_projection_verified",
        "first_payload_continuity_verified",
        "unique_next_node_verified",
        "next_node_context_isolated",
        "next_request_exactly_materialized",
        "next_node_budget_ceiling_available",
    ]
    return SingleCaseExecutionBootstrapPreview(
        source_transaction_id=result.transaction_id,
        source_tool_case_id=result.synthetic_case_id,
        source_artifact_id=binding.artifact_id,
        source_artifact_state_sha256=receipt.state_sha256,
        source_artifact_envelope_sha256=receipt.artifact_envelope_sha256,
        source_receipt_sha256=source_receipt_sha256,
        source_output_object_sha256=source_output_object_sha256,
        plan_sha256=preflight.plan_sha256,
        execution_envelope_sha256=preflight.execution_envelope_sha256,
        component_manifest_sha256=preflight.component_manifest_sha256,
        provider_binding_sha256=preflight.provider_binding_sha256,
        completed_node_keys=["extract_requirements"],
        next_request=next_request,
        cumulative_input_tokens=state.cumulative_input_tokens,
        cumulative_output_tokens=state.cumulative_output_tokens,
        cumulative_actual_cost_yuan=state.cumulative_actual_cost_yuan,
        next_node_worst_case_cost_yuan=(
            next_request.materialized_worst_case_cost_yuan
        ),
        eval_budget_remaining_yuan=preflight.eval_budget_remaining_yuan,
        checks=[SingleCaseBootstrapCheck(check_id=item) for item in checks],
        bootstrap_manifest_sha256=_sha256_json(unsigned),
    )


def _sha256_json(value: object) -> str:
    payload = json.dumps(
        value,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()

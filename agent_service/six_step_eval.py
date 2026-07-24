from __future__ import annotations

from typing import Literal

from pydantic import Field

from evals.six_step_plan import (
    SIX_STEP_CALL_POLICY_VERSION,
    SIX_STEP_CASESET_VERSION,
    SIX_STEP_CONTEXT_POLICY_VERSION,
    SIX_STEP_END_TO_END_PLAN_VERSION,
    SIX_STEP_FLOW_CONTRACT_VERSION,
    SIX_STEP_TRANSITION_PROBES_VERSION,
    SixStepContract,
    build_synthetic_six_step_end_to_end_plan,
)

from .component_certification import ComponentCertificationAudit
from .domain import StrictModel
from .errors import AgentServiceError
from .extract_requirements_eval import EvalProviderSnapshot


class SyntheticSixStepEvalContractPreview(StrictModel):
    plan_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    plan_version: Literal[SIX_STEP_END_TO_END_PLAN_VERSION] = (
        SIX_STEP_END_TO_END_PLAN_VERSION
    )
    flow_contract_version: Literal[SIX_STEP_FLOW_CONTRACT_VERSION] = (
        SIX_STEP_FLOW_CONTRACT_VERSION
    )
    caseset_version: Literal[SIX_STEP_CASESET_VERSION] = SIX_STEP_CASESET_VERSION
    transition_probes_version: Literal[SIX_STEP_TRANSITION_PROBES_VERSION] = (
        SIX_STEP_TRANSITION_PROBES_VERSION
    )
    context_policy_version: Literal[SIX_STEP_CONTEXT_POLICY_VERSION] = (
        SIX_STEP_CONTEXT_POLICY_VERSION
    )
    call_policy_version: Literal[SIX_STEP_CALL_POLICY_VERSION] = (
        SIX_STEP_CALL_POLICY_VERSION
    )
    component_manifest_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    component_gate: Literal["pass"] = "pass"
    certified_tool_count: Literal[9] = 9
    provider_id: str = Field(min_length=1)
    endpoint: str = Field(min_length=1)
    model_snapshot: str = Field(min_length=1)
    consent_id: str = Field(min_length=1)
    privacy_policy_version: str = Field(min_length=1)
    price_version: str = Field(min_length=1)
    calibration_case_count: Literal[24] = 24
    role_count: Literal[6] = 6
    evidence_shape_count: Literal[4] = 4
    locked_case_count: Literal[0] = 0
    user_step_count: Literal[6] = 6
    business_stage_count: Literal[9] = 9
    model_tool_count: Literal[8] = 8
    deterministic_tool_count: Literal[1] = 1
    transition_probe_count: Literal[8] = 8
    step_contracts: list[SixStepContract] = Field(min_length=6, max_length=6)
    transition_probe_ids: list[str] = Field(min_length=8, max_length=8)
    truthfulness_hard_gate_count: int = Field(ge=1)
    safety_hard_gate_count: int = Field(ge=1)
    maximum_model_calls_per_case: Literal[19] = 19
    maximum_wave_model_calls: Literal[456] = 456
    maximum_output_tokens_per_case: Literal[53_248] = 53_248
    maximum_wave_output_tokens: Literal[1_277_952] = 1_277_952
    exact_call_and_cost_preflight_required: Literal[True] = True
    eval_budget_spent_yuan: float = Field(ge=0)
    eval_budget_remaining_yuan: float = Field(ge=0)
    each_case_uses_fresh_session: Literal[True] = True
    cross_case_context_allowed: Literal[False] = False
    model_can_commit_agent_state: Literal[False] = False
    deterministic_gates_commit_outputs: Literal[True] = True
    locked_set_execution_allowed: Literal[False] = False
    real_material_included: Literal[False] = False
    network_called: Literal[False] = False
    execution_enabled: Literal[False] = False


def build_synthetic_six_step_eval_contract_preview(
    *,
    component_certification: ComponentCertificationAudit,
    provider_snapshot: EvalProviderSnapshot,
    provider_binding_sha256: str | None,
    eval_budget_spent_yuan: float,
    eval_budget_remaining_yuan: float,
) -> SyntheticSixStepEvalContractPreview:
    if component_certification.component_gate != "pass":
        raise AgentServiceError(
            "nine_tool_component_certification_incomplete",
            "九工具组件认证尚未全部通过，不能生成六步端到端真实模型 Eval 合同。",
            409,
        )
    if component_certification.certified_tool_count != 9:
        raise AgentServiceError(
            "nine_tool_component_certification_incomplete",
            "六步端到端 Eval 必须绑定九个完整工具认证结果。",
            409,
        )
    if not provider_binding_sha256:
        raise AgentServiceError(
            "eval_provider_binding_missing",
            "当前 Provider 绑定不可用，不能生成端到端 Eval 计划。",
            409,
        )
    if provider_binding_sha256 != component_certification.provider_binding_sha256:
        raise AgentServiceError(
            "component_provider_binding_changed",
            "九工具组件认证与当前 Provider 绑定不一致，需要先重新认证组件。",
            409,
        )

    plan = build_synthetic_six_step_end_to_end_plan(
        component_manifest_sha256=component_certification.manifest_sha256,
        provider_binding_sha256=provider_binding_sha256,
    )
    return SyntheticSixStepEvalContractPreview(
        plan_sha256=plan.manifest_sha256,
        component_manifest_sha256=plan.component_manifest_sha256,
        provider_id=provider_snapshot.profile.provider_id,
        endpoint=provider_snapshot.profile.endpoint,
        model_snapshot=provider_snapshot.profile.model_snapshot,
        consent_id=provider_snapshot.consent_id,
        privacy_policy_version=(
            provider_snapshot.profile.privacy_policy_version
        ),
        price_version=provider_snapshot.profile.price_version,
        step_contracts=plan.steps,
        transition_probe_ids=plan.transition_probe_ids,
        truthfulness_hard_gate_count=len(plan.truthfulness_hard_gates),
        safety_hard_gate_count=len(plan.safety_hard_gates),
        eval_budget_spent_yuan=eval_budget_spent_yuan,
        eval_budget_remaining_yuan=eval_budget_remaining_yuan,
    )

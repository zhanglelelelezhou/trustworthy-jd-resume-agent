from __future__ import annotations

from typing import Literal

from pydantic import Field

from evals.six_step_execution import (
    SyntheticSixStepExecutionEnvelope,
    build_synthetic_six_step_execution_envelope,
)
from evals.six_step_plan import build_synthetic_six_step_end_to_end_plan

from .component_certification import ComponentCertificationAudit
from .domain import StrictModel
from .errors import AgentServiceError
from .extract_requirements_eval import EvalProviderSnapshot
from .privacy_gateway import BudgetAccount


SELECTED_SYNTHETIC_ROLE_SHARD = "agent_application"


class SyntheticSixStepExecutionEnvelopePreview(StrictModel):
    envelope: SyntheticSixStepExecutionEnvelope
    provider_id: str = Field(min_length=1)
    endpoint: str = Field(min_length=1)
    model_snapshot: str = Field(min_length=1)
    consent_id: str = Field(min_length=1)
    privacy_policy_version: str = Field(min_length=1)
    eval_budget_hard_limit_yuan: float = Field(gt=0)
    eval_budget_spent_yuan: float = Field(ge=0)
    eval_budget_preexisting_reserved_yuan: float = Field(ge=0)
    eval_budget_remaining_yuan: float = Field(ge=0)
    selected_shard_fits_remaining_budget: Literal[True] = True
    eval_ledger_persistent: Literal[True] = True
    eval_ledger_integrity_verified: Literal[True] = True
    encrypted_synthetic_state_artifact_required: Literal[True] = True
    preview_created_budget_reservation: Literal[False] = False
    network_called: Literal[False] = False
    execution_enabled: Literal[False] = False


def build_synthetic_six_step_execution_envelope_preview(
    *,
    component_certification: ComponentCertificationAudit,
    provider_snapshot: EvalProviderSnapshot,
    provider_binding_sha256: str | None,
    budget: BudgetAccount,
    eval_ledger_persistent: bool,
    eval_ledger_integrity_verified: bool,
    selected_role_key: str = SELECTED_SYNTHETIC_ROLE_SHARD,
) -> SyntheticSixStepExecutionEnvelopePreview:
    if (
        component_certification.component_gate != "pass"
        or component_certification.certified_tool_count != 9
    ):
        raise AgentServiceError(
            "nine_tool_component_certification_incomplete",
            "九工具组件认证尚未全部通过，不能生成六步端到端执行信封。",
            409,
        )
    if not eval_ledger_persistent or not eval_ledger_integrity_verified:
        raise AgentServiceError(
            "eval_ledger_not_recoverable",
            "端到端 Eval 必须使用完整性校验通过的持久账本，才能安全断点恢复。",
            409,
        )
    if not provider_binding_sha256:
        raise AgentServiceError(
            "eval_provider_binding_missing",
            "当前 Provider 绑定不可用，不能生成端到端执行信封。",
            409,
        )
    if provider_binding_sha256 != component_certification.provider_binding_sha256:
        raise AgentServiceError(
            "component_provider_binding_changed",
            "九工具认证与当前 Provider 绑定不一致，需要先重新认证组件。",
            409,
        )

    plan = build_synthetic_six_step_end_to_end_plan(
        component_manifest_sha256=component_certification.manifest_sha256,
        provider_binding_sha256=provider_binding_sha256,
    )
    policy = provider_snapshot.profile.gateway_policy()
    envelope = build_synthetic_six_step_execution_envelope(
        plan=plan,
        selected_role_key=selected_role_key,
        price_version=policy.price_version,
        input_price_yuan_per_1k_tokens=(
            policy.input_price_yuan_per_1k_tokens
        ),
        output_price_yuan_per_1k_tokens=(
            policy.output_price_yuan_per_1k_tokens
        ),
        gateway_request_overhead_tokens=policy.request_overhead_tokens,
    )
    remaining = max(
        0.0,
        budget.hard_limit_yuan - budget.spent_yuan - budget.reserved_yuan,
    )
    if envelope.selected_shard_worst_case_cost_yuan > remaining + 1e-9:
        raise AgentServiceError(
            "model_budget_exceeded",
            "选中分片的最坏费用上限超过剩余 Eval 硬预算，执行信封已关闭失败。",
            409,
        )

    return SyntheticSixStepExecutionEnvelopePreview(
        envelope=envelope,
        provider_id=provider_snapshot.profile.provider_id,
        endpoint=provider_snapshot.profile.endpoint,
        model_snapshot=provider_snapshot.profile.model_snapshot,
        consent_id=provider_snapshot.consent_id,
        privacy_policy_version=(
            provider_snapshot.profile.privacy_policy_version
        ),
        eval_budget_hard_limit_yuan=budget.hard_limit_yuan,
        eval_budget_spent_yuan=budget.spent_yuan,
        eval_budget_preexisting_reserved_yuan=budget.reserved_yuan,
        eval_budget_remaining_yuan=remaining,
    )

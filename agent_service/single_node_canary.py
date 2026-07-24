from __future__ import annotations

import hashlib
import json
import secrets
from datetime import datetime, timedelta, timezone
from typing import Literal

from pydantic import Field

from .domain import BusinessStage, StrictModel
from .errors import AgentServiceError
from .extract_requirements_eval import (
    EXTRACT_REQUIREMENTS_EVAL_TOOL,
    EXTRACT_REQUIREMENTS_OUTPUT_CONTRACT,
    EXTRACT_REQUIREMENTS_PROMPT_BUNDLE_VERSION,
    EvalProviderSnapshot,
    build_extract_requirements_calibration_cases,
)
from .outbound_preflight import inspect_outbound_request_read_only
from .privacy_gateway import (
    BudgetAccount,
    GatewayCallRequest,
    ModelExecutionKind,
    OutboundField,
    PrivacyDataClass,
    ProviderConsentRecord,
)
from .six_step_execution import SyntheticSixStepExecutionEnvelopePreview


SINGLE_NODE_CANARY_PREVIEW_VERSION = "single-node-canary-preview-v1"
SINGLE_NODE_CANARY_CONFIRMATION_VERSION = "single-node-canary-confirmation-v1"
SINGLE_NODE_CANARY_TTL_SECONDS = 600
SINGLE_NODE_CANARY_SESSION_ID = "m4-5h-single-node-canary"


class SingleNodeCanaryPreflightCheck(StrictModel):
    check_id: str = Field(min_length=1)
    status: Literal["pass"] = "pass"


class SingleNodeCanaryPreview(StrictModel):
    preview_version: Literal[SINGLE_NODE_CANARY_PREVIEW_VERSION] = (
        SINGLE_NODE_CANARY_PREVIEW_VERSION
    )
    confirmation_version: Literal[SINGLE_NODE_CANARY_CONFIRMATION_VERSION] = (
        SINGLE_NODE_CANARY_CONFIRMATION_VERSION
    )
    confirmation_token: str = Field(pattern=r"^[0-9a-f]{64}$")
    confirmation_token_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    confirmation_plan_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    confirmation_token_ttl_seconds: Literal[600] = SINGLE_NODE_CANARY_TTL_SECONDS
    expires_at: datetime
    node_key: Literal["extract_requirements"] = "extract_requirements"
    node_order: Literal[1] = 1
    tool: Literal["extract_job_requirements"] = "extract_job_requirements"
    node_owner: Literal["cloud_model"] = "cloud_model"
    role_key: Literal["agent_application"] = "agent_application"
    synthetic_case_id: str = Field(min_length=1)
    scenario_case_ids: list[str] = Field(min_length=1)
    prompt_bundle_version: Literal[
        EXTRACT_REQUIREMENTS_PROMPT_BUNDLE_VERSION
    ] = EXTRACT_REQUIREMENTS_PROMPT_BUNDLE_VERSION
    provider_id: str = Field(min_length=1)
    endpoint: str = Field(min_length=1)
    model_snapshot: str = Field(min_length=1)
    consent_id: str = Field(min_length=1)
    privacy_policy_version: str = Field(min_length=1)
    price_version: str = Field(min_length=1)
    configuration_version: int = Field(ge=1)
    plan_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    execution_envelope_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    component_manifest_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    provider_binding_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    materialized_job_description: str = Field(min_length=20)
    materialized_output_contract: str = Field(min_length=20)
    materialized_payload: str = Field(min_length=20)
    output_contract_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    payload_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    payload_utf8_bytes: int = Field(gt=0)
    estimated_input_tokens: int = Field(gt=0)
    budgeted_input_tokens: int = Field(gt=0)
    maximum_output_tokens: int = Field(gt=0)
    worst_case_reservation_yuan: float = Field(gt=0)
    actual_cost_known_before_provider_usage: Literal[False] = False
    eval_budget_spent_yuan: float = Field(ge=0)
    eval_budget_preexisting_reserved_yuan: float = Field(ge=0)
    eval_budget_remaining_yuan: float = Field(ge=0)
    fits_remaining_budget: Literal[True] = True
    field_names: list[str] = Field(min_length=1)
    source_refs: list[str] = Field(min_length=1)
    data_classes: list[PrivacyDataClass] = Field(min_length=1)
    check_count: Literal[20] = 20
    passed_check_count: Literal[20] = 20
    checks: list[SingleNodeCanaryPreflightCheck] = Field(
        min_length=20,
        max_length=20,
    )
    materialized_prompt_user_visible: Literal[True] = True
    provider_binding_verified: Literal[True] = True
    tool_field_scope_verified: Literal[True] = True
    minimum_context_verified: Literal[True] = True
    source_boundary_verified: Literal[True] = True
    consent_verified: Literal[True] = True
    state_version_verified: Literal[True] = True
    credential_scan_verified: Literal[True] = True
    direct_identity_scan_verified: Literal[True] = True
    reserved_placeholder_scan_verified: Literal[True] = True
    pricing_tier_verified: Literal[True] = True
    token_bound_to_payload_plan_provider_consent_and_cost: Literal[True] = True
    token_single_use_required: Literal[True] = True
    raw_confirmation_token_persisted: Literal[False] = False
    request_audit_written: Literal[False] = False
    budget_reservation_created: Literal[False] = False
    canary_result_state_commit_enabled: Literal[False] = False
    execution_endpoint_available: Literal[False] = False
    real_material_included: Literal[False] = False
    locked_set_included: Literal[False] = False
    network_called: Literal[False] = False
    model_called: Literal[False] = False
    actual_cost_yuan: Literal[0] = 0


def build_single_node_canary_preview(
    *,
    execution_preview: SyntheticSixStepExecutionEnvelopePreview,
    provider_snapshot: EvalProviderSnapshot,
    consent: ProviderConsentRecord | None,
    budget: BudgetAccount,
    now: datetime | None = None,
) -> SingleNodeCanaryPreview:
    envelope = execution_preview.envelope
    if envelope.selected_shard.role_key != "agent_application":
        raise AgentServiceError(
            "single_node_canary_role_binding_invalid",
            "首个单节点金丝雀只允许使用已认证的 Agent 应用岗位分片。",
            409,
        )
    node = envelope.graph_nodes[0]
    if (
        node.node_key != "extract_requirements"
        or node.order != 1
        or node.tool != EXTRACT_REQUIREMENTS_EVAL_TOOL
        or node.owner != "cloud_model"
    ):
        raise AgentServiceError(
            "single_node_canary_graph_binding_invalid",
            "首个调用图节点与已认证岗位要求提取工具不一致。",
            409,
        )
    snapshot = provider_snapshot
    if (
        snapshot.profile.provider_id != execution_preview.provider_id
        or snapshot.profile.endpoint != execution_preview.endpoint
        or snapshot.profile.model_snapshot != execution_preview.model_snapshot
        or snapshot.consent_id != execution_preview.consent_id
    ):
        raise AgentServiceError(
            "single_node_canary_provider_binding_changed",
            "金丝雀预检与六步执行信封的 Provider 或授权绑定不一致。",
            409,
        )
    case = next(
        item
        for item in build_extract_requirements_calibration_cases()
        if item.role_key == "agent_application"
    )
    issued_at = now or datetime.now(timezone.utc)
    confirmation_token = secrets.token_hex(32)
    token_sha256 = hashlib.sha256(
        confirmation_token.encode("ascii")
    ).hexdigest()
    request = GatewayCallRequest(
        call_id=f"single-node-canary-{token_sha256[:24]}",
        session_id=SINGLE_NODE_CANARY_SESSION_ID,
        tool=EXTRACT_REQUIREMENTS_EVAL_TOOL,
        stage=BusinessStage.MATERIALS,
        input_state_version=snapshot.configuration_version,
        provider_id=snapshot.profile.provider_id,
        endpoint=snapshot.profile.endpoint,
        model_snapshot=snapshot.profile.model_snapshot,
        purpose="model_eval_runner",
        fields=[
            OutboundField(
                name="job_description",
                value=case.job_description,
                data_class=PrivacyDataClass.JOB_SENSITIVE,
                source_refs=[
                    f"synthetic-eval:{case.case_id}",
                    *[
                        f"scenario:{scenario_id}"
                        for scenario_id in case.scenario_case_ids
                    ],
                ],
            )
        ],
        output_contract=EXTRACT_REQUIREMENTS_OUTPUT_CONTRACT,
        max_output_tokens=node.maximum_output_tokens,
        consent_id=snapshot.consent_id,
        execution_kind=ModelExecutionKind.MODEL_EVAL,
        budget_account_ids=[budget.account_id],
        synthetic_material=True,
    )
    preflight = inspect_outbound_request_read_only(
        request=request,
        policy=snapshot.profile.gateway_policy(),
        consent=consent,
        current_state_version=snapshot.configuration_version,
    )
    remaining = max(
        0.0,
        budget.hard_limit_yuan - budget.spent_yuan - budget.reserved_yuan,
    )
    if preflight.worst_case_cost_yuan > remaining + 1e-9:
        raise AgentServiceError(
            "model_budget_exceeded",
            "单节点金丝雀最坏费用上限超过当前 Eval 剩余预算。",
            409,
        )
    output_contract_sha256 = hashlib.sha256(
        EXTRACT_REQUIREMENTS_OUTPUT_CONTRACT.encode("utf-8")
    ).hexdigest()
    binding = {
        "component_manifest_sha256": envelope.component_manifest_sha256,
        "configuration_version": snapshot.configuration_version,
        "confirmation_token_sha256": token_sha256,
        "confirmation_version": SINGLE_NODE_CANARY_CONFIRMATION_VERSION,
        "consent_id": snapshot.consent_id,
        "execution_envelope_sha256": envelope.manifest_sha256,
        "maximum_output_tokens": node.maximum_output_tokens,
        "model_snapshot": snapshot.profile.model_snapshot,
        "node_key": node.node_key,
        "node_order": node.order,
        "output_contract_sha256": output_contract_sha256,
        "payload_sha256": preflight.payload_sha256,
        "plan_sha256": envelope.plan_sha256,
        "price_version": snapshot.profile.price_version,
        "provider_binding_sha256": envelope.provider_binding_sha256,
        "synthetic_case_id": case.case_id,
        "tool": node.tool,
        "worst_case_reservation_yuan": preflight.worst_case_cost_yuan,
    }
    confirmation_plan_sha256 = hashlib.sha256(
        json.dumps(
            binding,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()
    check_ids = [
        "nine_tool_component_gate",
        "six_step_execution_envelope_binding",
        "first_graph_node_binding",
        "current_prompt_bundle_binding",
        "synthetic_calibration_case_only",
        "locked_set_excluded",
        "provider_endpoint_model_binding",
        "consent_privacy_version_binding",
        "tool_field_allowlist",
        "minimum_context_only",
        "source_refs_complete",
        "credential_scan",
        "direct_identity_scan",
        "reserved_placeholder_scan",
        "canonical_payload_materialized",
        "pricing_tier_certified",
        "remaining_budget_sufficient",
        "confirmation_token_full_binding",
        "no_budget_or_audit_side_effect",
        "execution_endpoint_closed",
    ]
    return SingleNodeCanaryPreview(
        confirmation_token=confirmation_token,
        confirmation_token_sha256=token_sha256,
        confirmation_plan_sha256=confirmation_plan_sha256,
        expires_at=issued_at + timedelta(seconds=SINGLE_NODE_CANARY_TTL_SECONDS),
        synthetic_case_id=case.case_id,
        scenario_case_ids=case.scenario_case_ids,
        provider_id=snapshot.profile.provider_id,
        endpoint=snapshot.profile.endpoint,
        model_snapshot=snapshot.profile.model_snapshot,
        consent_id=snapshot.consent_id,
        privacy_policy_version=snapshot.profile.privacy_policy_version,
        price_version=snapshot.profile.price_version,
        configuration_version=snapshot.configuration_version,
        plan_sha256=envelope.plan_sha256,
        execution_envelope_sha256=envelope.manifest_sha256,
        component_manifest_sha256=envelope.component_manifest_sha256,
        provider_binding_sha256=envelope.provider_binding_sha256,
        materialized_job_description=case.job_description,
        materialized_output_contract=EXTRACT_REQUIREMENTS_OUTPUT_CONTRACT,
        materialized_payload=preflight.materialized_payload,
        output_contract_sha256=output_contract_sha256,
        payload_sha256=preflight.payload_sha256,
        payload_utf8_bytes=preflight.payload_utf8_bytes,
        estimated_input_tokens=preflight.estimated_input_tokens,
        budgeted_input_tokens=preflight.budgeted_input_tokens,
        maximum_output_tokens=preflight.maximum_output_tokens,
        worst_case_reservation_yuan=preflight.worst_case_cost_yuan,
        eval_budget_spent_yuan=budget.spent_yuan,
        eval_budget_preexisting_reserved_yuan=budget.reserved_yuan,
        eval_budget_remaining_yuan=remaining,
        field_names=preflight.field_names,
        source_refs=preflight.source_refs,
        data_classes=preflight.data_classes,
        checks=[
            SingleNodeCanaryPreflightCheck(check_id=check_id)
            for check_id in check_ids
        ],
    )

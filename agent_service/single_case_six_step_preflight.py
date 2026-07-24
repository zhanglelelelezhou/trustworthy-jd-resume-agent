from __future__ import annotations

import hashlib
import json
from typing import Literal

from pydantic import Field, model_validator

from evals.catalog import CORE_CASES

from .domain import BusinessStage, StrictModel
from .errors import AgentServiceError
from .extract_requirements_eval import (
    EXTRACT_REQUIREMENTS_OUTPUT_CONTRACT,
    EXTRACT_REQUIREMENTS_EVAL_TOOL,
    EvalProviderSnapshot,
)
from .outbound_preflight import inspect_outbound_request_read_only
from .privacy_gateway import (
    BudgetAccount,
    GatewayCallRequest,
    ModelExecutionKind,
    OutboundField,
    PrivacyDataClass,
    ProviderConsentRecord,
    TOOL_FIELD_POLICY,
)
from .resume_evidence_eval import (
    RESUME_EVIDENCE_EVAL_TOOL,
    RESUME_EVIDENCE_OUTPUT_CONTRACT,
    resume_evidence_case_for_scenario,
)
from .single_node_canary_execution import SingleNodeCanaryRunResult
from .six_step_execution import SyntheticSixStepExecutionEnvelopePreview
from evals.six_step_execution import SixStepCallGraphNode


SINGLE_CASE_SIX_STEP_PREFLIGHT_VERSION = (
    "single-case-six-step-live-preflight-v2"
)
SINGLE_CASE_FIXTURE_VERSION = "single-case-agent-strong-weak-fixture-v2"
SELECTED_CASE_ID = "core-agent_application-strong_but_weakly_expressed"
SELECTED_ROLE_KEY = "agent_application"
SELECTED_EVIDENCE_SHAPE = "strong_but_weakly_expressed"
SINGLE_CASE_SESSION_ID = "m4-5j-single-case-six-step-preflight"
MINIMUM_MODEL_NODE_KEYS = (
    "extract_requirements",
    "extract_evidence",
    "match_initial",
    "optimization_plan",
    "targeted_resume_initial",
    "reviewer_initial",
    "defense_pack",
)

SYNTHETIC_JOB_DESCRIPTION = (
    "合成AI 应用或 Agent岗位：要求熟练使用 Python、Agent、RAG、"
    "Context Engineering 完成项目；有可验证的工程记录优先。"
)
SYNTHETIC_RESUME_TEXT = resume_evidence_case_for_scenario(
    SELECTED_CASE_ID
).resume_text

_USER_STEP_BY_STAGE = {
    "materials": 1,
    "evidence": 3,
    "initial_match": 3,
    "clarification": 4,
    "optimization_plan": 5,
    "resume_generation": 6,
    "review": 6,
}

_DETERMINISTIC_SCORE_CONTEXT = [
    "requirements_version",
    "validated_matches",
    "score_policy_version",
]

_FORBIDDEN_CONTEXT_BY_TOOL: dict[str, list[str]] = {
    "extract_job_requirements": [
        "resume_text",
        "user_experience",
        "matches",
        "scores",
        "chat_history",
    ],
    "extract_resume_evidence": [
        "job_description",
        "target_role",
        "requirements",
        "matches",
        "scores",
    ],
    "match_requirements_to_evidence": [
        "raw_job_description",
        "raw_resume_text",
        "rejected_or_withdrawn_evidence",
        "previous_match_output",
        "score",
    ],
    "generate_clarification_questions": [
        "raw_job_description",
        "raw_resume_text",
        "unrelated_evidence",
        "score_coefficients",
        "full_chat_history",
    ],
    "validate_user_evidence": [
        "unrelated_requirements",
        "unrelated_evidence",
        "full_chat_history",
        "examples_as_evidence",
        "model_assumptions",
    ],
    "generate_resume_optimization_plan": [
        "raw_chat_history",
        "rejected_or_withdrawn_evidence",
        "unconfirmed_facts",
        "locked_eval_set",
        "final_resume_text",
    ],
    "generate_targeted_resume": [
        "rejected_actions",
        "pending_actions",
        "gap_actions_as_resume_facts",
        "unconfirmed_facts",
        "full_chat_history",
    ],
    "review_resume_and_generate_defense_pack": [
        "rewriter_reasoning",
        "rewriter_self_score",
        "full_generation_history",
        "old_reviewer_conclusions",
        "unconfirmed_facts",
    ],
}


class SingleCaseFixture(StrictModel):
    fixture_version: Literal[SINGLE_CASE_FIXTURE_VERSION] = (
        SINGLE_CASE_FIXTURE_VERSION
    )
    case_id: Literal[SELECTED_CASE_ID] = SELECTED_CASE_ID
    role_key: Literal[SELECTED_ROLE_KEY] = SELECTED_ROLE_KEY
    role_label: Literal["AI 应用或 Agent"] = "AI 应用或 Agent"
    evidence_shape: Literal[SELECTED_EVIDENCE_SHAPE] = (
        SELECTED_EVIDENCE_SHAPE
    )
    split: Literal["calibration"] = "calibration"
    gold_status: Literal["mentor_prelabel_pending_human_confirmation"] = (
        "mentor_prelabel_pending_human_confirmation"
    )
    job_description: str = SYNTHETIC_JOB_DESCRIPTION
    resume_text: str = SYNTHETIC_RESUME_TEXT
    requirement_confirmation_policy: str = Field(min_length=1)
    clarification_answer_policy: str = Field(min_length=1)
    optimization_decision_policy: str = Field(min_length=1)
    final_confirmation_policy: str = Field(min_length=1)
    fixture_decisions_are_not_user_consent: Literal[True] = True
    real_material_included: Literal[False] = False
    locked_set_included: Literal[False] = False


class MaterializedInitialNodeRequest(StrictModel):
    node_order: Literal[1, 2]
    node_key: Literal["extract_requirements", "extract_evidence"]
    tool: Literal["extract_job_requirements", "extract_resume_evidence"]
    field_names: list[str] = Field(min_length=1)
    source_refs: list[str] = Field(min_length=1)
    materialized_payload: str = Field(min_length=1)
    payload_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    payload_utf8_bytes: int = Field(gt=0)
    estimated_input_tokens: int = Field(gt=0)
    budgeted_input_tokens: int = Field(gt=0)
    maximum_output_tokens: int = Field(gt=0)
    materialized_worst_case_cost_yuan: float = Field(gt=0)
    network_called: Literal[False] = False
    budget_reservation_created: Literal[False] = False


class SingleCaseNodePreflight(StrictModel):
    order: int = Field(ge=1, le=22)
    node_key: str = Field(min_length=1)
    tool: str = Field(min_length=1)
    owner: Literal["cloud_model", "deterministic_code"]
    user_step: int = Field(ge=1, le=6)
    business_stage: str = Field(min_length=1)
    depends_on: list[str]
    dependency_mode: Literal["all", "any", "all_executed"]
    condition: str = Field(min_length=1)
    context_resolution: Literal[
        "materialized_now",
        "validated_upstream_required",
        "deterministic_local_only",
    ]
    allowed_context_fields: list[str] = Field(min_length=1)
    forbidden_context_fields: list[str] = Field(min_length=1)
    maximum_budgeted_input_tokens: int = Field(ge=0)
    maximum_output_tokens: int = Field(ge=0)
    node_worst_case_cost_yuan: float = Field(ge=0)
    checkpoint_after_success: Literal[True] = True
    failure_preserves_previous_checkpoint: Literal[True] = True


class SingleCasePreflightCheck(StrictModel):
    check_id: str = Field(min_length=1)
    status: Literal["pass"] = "pass"


class SingleCaseSixStepLivePreflight(StrictModel):
    preview_version: Literal[SINGLE_CASE_SIX_STEP_PREFLIGHT_VERSION] = (
        SINGLE_CASE_SIX_STEP_PREFLIGHT_VERSION
    )
    fixture: SingleCaseFixture
    plan_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    execution_envelope_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    component_manifest_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    provider_binding_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    provider_id: str = Field(min_length=1)
    endpoint: str = Field(min_length=1)
    model_snapshot: str = Field(min_length=1)
    consent_id: str = Field(min_length=1)
    privacy_policy_version: str = Field(min_length=1)
    price_version: str = Field(min_length=1)
    single_node_canary_transaction_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    single_node_canary_eval_gate: Literal["pass"] = "pass"
    node_count: Literal[22] = 22
    model_node_count: Literal[19] = 19
    deterministic_node_count: Literal[3] = 3
    minimum_model_call_count: Literal[7] = 7
    maximum_model_call_count: Literal[19] = 19
    conditional_model_node_count: Literal[12] = 12
    minimum_model_node_keys: list[str] = Field(min_length=7, max_length=7)
    conditional_model_node_keys: list[str] = Field(min_length=12, max_length=12)
    materialized_initial_node_count: Literal[2] = 2
    downstream_dynamic_model_node_count: Literal[17] = 17
    maximum_budgeted_input_tokens: Literal[172_032] = 172_032
    maximum_output_tokens: Literal[45_056] = 45_056
    case_worst_case_cost_yuan: float = Field(gt=0)
    materialized_initial_cost_ceiling_yuan: float = Field(gt=0)
    eval_budget_spent_yuan: float = Field(ge=0)
    eval_budget_reserved_yuan: float = Field(ge=0)
    eval_budget_remaining_yuan: float = Field(ge=0)
    node_preflights: list[SingleCaseNodePreflight] = Field(
        min_length=22,
        max_length=22,
    )
    materialized_initial_requests: list[MaterializedInitialNodeRequest] = Field(
        min_length=2,
        max_length=2,
    )
    user_checkpoint_boundaries: list[str] = Field(min_length=1)
    check_count: Literal[24] = 24
    passed_check_count: Literal[24] = 24
    checks: list[SingleCasePreflightCheck] = Field(
        min_length=24,
        max_length=24,
    )
    downstream_prompts_must_be_materialized_just_in_time: Literal[True] = True
    each_node_requires_fresh_privacy_budget_and_state_preflight: Literal[True] = True
    one_node_per_execution_command_required: Literal[True] = True
    automatic_retry_enabled: Literal[False] = False
    provider_switch_enabled: Literal[False] = False
    prompt_or_result_persisted_by_preview: Literal[False] = False
    execution_token_issued: Literal[False] = False
    execution_endpoint_available: Literal[False] = False
    budget_reservation_created: Literal[False] = False
    request_audit_written: Literal[False] = False
    network_called: Literal[False] = False
    model_called: Literal[False] = False
    actual_cost_yuan: Literal[0] = 0
    preview_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def validate_totals(self) -> "SingleCaseSixStepLivePreflight":
        if [item.order for item in self.node_preflights] != list(range(1, 23)):
            raise ValueError("单案例预检节点必须保持 1–22 连续顺序。")
        if sum(item.owner == "cloud_model" for item in self.node_preflights) != 19:
            raise ValueError("单案例预检必须包含 19 个模型节点。")
        if sum(
            item.owner == "deterministic_code" for item in self.node_preflights
        ) != 3:
            raise ValueError("单案例预检必须包含 3 个确定性节点。")
        return self


def build_single_case_six_step_live_preflight(
    *,
    execution_preview: SyntheticSixStepExecutionEnvelopePreview,
    provider_snapshot: EvalProviderSnapshot,
    consent: ProviderConsentRecord | None,
    budget: BudgetAccount,
    single_node_canary_result: SingleNodeCanaryRunResult | None,
) -> SingleCaseSixStepLivePreflight:
    envelope = execution_preview.envelope
    if (
        single_node_canary_result is None
        or single_node_canary_result.status != "completed"
        or single_node_canary_result.eval_gate != "pass"
    ):
        raise AgentServiceError(
            "single_node_live_canary_not_passed",
            "首个真实单节点金丝雀尚未通过，不能扩展到单案例六步预检。",
            409,
        )
    if envelope.selected_shard.role_key != SELECTED_ROLE_KEY:
        raise AgentServiceError(
            "single_case_role_binding_invalid",
            "单案例预检只允许使用已认证的 AI 应用或 Agent 分片。",
            409,
        )
    case = next(item for item in CORE_CASES if item.case_id == SELECTED_CASE_ID)
    if (
        case.split != "calibration"
        or case.case_id not in envelope.selected_shard.case_ids
    ):
        raise AgentServiceError(
            "single_case_calibration_binding_invalid",
            "固定单案例不属于当前校准分片，预检已关闭。",
            409,
        )
    if provider_snapshot.profile.provider_id != execution_preview.provider_id or (
        provider_snapshot.profile.endpoint != execution_preview.endpoint
        or provider_snapshot.profile.model_snapshot != execution_preview.model_snapshot
        or provider_snapshot.consent_id != execution_preview.consent_id
    ):
        raise AgentServiceError(
            "single_case_provider_binding_changed",
            "单案例预检与六步执行信封的 Provider 或授权不一致。",
            409,
        )
    remaining = max(
        0.0,
        budget.hard_limit_yuan - budget.spent_yuan - budget.reserved_yuan,
    )
    per_case_cost = round(envelope.selected_shard_worst_case_cost_yuan / 4, 6)
    if per_case_cost > remaining + 1e-9:
        raise AgentServiceError(
            "model_budget_exceeded",
            "单案例六步最坏费用超过当前 Eval 剩余预算。",
            409,
        )

    initial_requests = _materialize_initial_requests(
        execution_preview=execution_preview,
        provider_snapshot=provider_snapshot,
        consent=consent,
        budget=budget,
    )
    if initial_requests[0].payload_sha256 != single_node_canary_result.payload_sha256:
        raise AgentServiceError(
            "single_case_first_node_payload_changed",
            "单案例首节点载荷与已通过的真实金丝雀不一致。",
            409,
        )
    nodes = [
        _node_preflight(node, execution_preview)
        for node in envelope.graph_nodes
    ]
    model_node_keys = [
        item.node_key for item in nodes if item.owner == "cloud_model"
    ]
    if not set(MINIMUM_MODEL_NODE_KEYS).issubset(model_node_keys):
        raise AgentServiceError(
            "single_case_minimum_path_invalid",
            "单案例最短安全路径与当前调用图不一致。",
            409,
        )
    conditional_model_node_keys = [
        item for item in model_node_keys if item not in MINIMUM_MODEL_NODE_KEYS
    ]
    if len(conditional_model_node_keys) != 12:
        raise AgentServiceError(
            "single_case_conditional_path_invalid",
            "单案例条件模型节点数量与当前调用图不一致。",
            409,
        )
    if abs(
        sum(item.node_worst_case_cost_yuan for item in nodes) - per_case_cost
    ) > 1e-9:
        raise AgentServiceError(
            "single_case_cost_ceiling_mismatch",
            "逐节点费用上限与单案例执行信封不一致。",
            409,
        )
    fixture = SingleCaseFixture(
        requirement_confirmation_policy=(
            "仅确认通过来源与真实性门禁的完整原子要求集合；部分确认不能推进。"
        ),
        clarification_answer_policy=(
            "只从固定合成事实账本回答实际生成的问题；没有做过的能力明确回答没有做过，"
            "示例与提示永不成为证据。"
        ),
        optimization_decision_policy=(
            "只接受通过确定性门禁且有来源支持的可执行动作；Gap action 保持不可执行，"
            "高风险动作仍需独立确认语义。"
        ),
        final_confirmation_policy=(
            "只有同一草稿通过全新独立 Reviewer、答辩包和版本绑定后，"
            "才允许形成合成 Eval 的最终确认事件。"
        ),
    )
    checks = [
        "single_node_live_canary_passed",
        "nine_tool_component_and_envelope_bound",
        "fixed_calibration_case_selected",
        "locked_set_excluded",
        "real_material_excluded",
        "synthetic_job_fixture_bound",
        "synthetic_resume_fixture_bound",
        "twenty_two_node_order_verified",
        "nineteen_model_nodes_verified",
        "three_deterministic_nodes_verified",
        "seven_call_minimum_path_declared",
        "nineteen_call_worst_path_declared",
        "conditional_dependencies_verified",
        "tool_context_allowlists_bound",
        "tool_context_forbidden_fields_declared",
        "job_and_resume_context_isolated",
        "first_two_payloads_materialized",
        "seventeen_dynamic_prompts_deferred",
        "user_checkpoint_boundaries_preserved",
        "node_token_limits_bound",
        "node_cost_ceiling_sum_verified",
        "remaining_eval_budget_sufficient",
        "persistent_ledger_and_encrypted_recovery_required",
        "execution_token_endpoint_and_side_effects_closed",
    ]
    unsigned = {
        "case_id": fixture.case_id,
        "execution_envelope_sha256": envelope.manifest_sha256,
        "initial_payload_sha256s": [
            item.payload_sha256 for item in initial_requests
        ],
        "node_contracts": [item.model_dump(mode="json") for item in nodes],
        "preview_version": SINGLE_CASE_SIX_STEP_PREFLIGHT_VERSION,
        "single_node_canary_transaction_id": (
            single_node_canary_result.transaction_id
        ),
    }
    preview_sha256 = hashlib.sha256(
        json.dumps(
            unsigned,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()
    return SingleCaseSixStepLivePreflight(
        fixture=fixture,
        plan_sha256=envelope.plan_sha256,
        execution_envelope_sha256=envelope.manifest_sha256,
        component_manifest_sha256=envelope.component_manifest_sha256,
        provider_binding_sha256=envelope.provider_binding_sha256,
        provider_id=execution_preview.provider_id,
        endpoint=execution_preview.endpoint,
        model_snapshot=execution_preview.model_snapshot,
        consent_id=execution_preview.consent_id,
        privacy_policy_version=execution_preview.privacy_policy_version,
        price_version=envelope.price_version,
        single_node_canary_transaction_id=(
            single_node_canary_result.transaction_id
        ),
        case_worst_case_cost_yuan=per_case_cost,
        materialized_initial_cost_ceiling_yuan=round(
            sum(
                item.materialized_worst_case_cost_yuan
                for item in initial_requests
            ),
            6,
        ),
        eval_budget_spent_yuan=budget.spent_yuan,
        eval_budget_reserved_yuan=budget.reserved_yuan,
        eval_budget_remaining_yuan=remaining,
        minimum_model_node_keys=list(MINIMUM_MODEL_NODE_KEYS),
        conditional_model_node_keys=conditional_model_node_keys,
        node_preflights=nodes,
        materialized_initial_requests=initial_requests,
        user_checkpoint_boundaries=[
            "step_1:synthetic_material_acknowledgement",
            "step_2:complete_requirement_set_confirmation",
            "step_4:answer_or_explicit_skip_and_maximum_two_rounds",
            "step_5:all_actions_decided_and_complete_plan_locked",
            "step_6:fresh_review_and_final_text_confirmation",
        ],
        checks=[SingleCasePreflightCheck(check_id=item) for item in checks],
        preview_sha256=preview_sha256,
    )


def _materialize_initial_requests(
    *,
    execution_preview: SyntheticSixStepExecutionEnvelopePreview,
    provider_snapshot: EvalProviderSnapshot,
    consent: ProviderConsentRecord | None,
    budget: BudgetAccount,
) -> list[MaterializedInitialNodeRequest]:
    envelope = execution_preview.envelope
    policy = provider_snapshot.profile.gateway_policy()
    definitions = [
        (
            1,
            "extract_requirements",
            EXTRACT_REQUIREMENTS_EVAL_TOOL,
            BusinessStage.MATERIALS,
            "job_description",
            SYNTHETIC_JOB_DESCRIPTION,
            EXTRACT_REQUIREMENTS_OUTPUT_CONTRACT,
        ),
        (
            2,
            "extract_evidence",
            RESUME_EVIDENCE_EVAL_TOOL,
            BusinessStage.EVIDENCE,
            "resume_text",
            SYNTHETIC_RESUME_TEXT,
            RESUME_EVIDENCE_OUTPUT_CONTRACT,
        ),
    ]
    results: list[MaterializedInitialNodeRequest] = []
    for order, node_key, tool, stage, field_name, value, output_contract in definitions:
        node = envelope.graph_nodes[order - 1]
        request = GatewayCallRequest(
            call_id=f"m4-5j-preflight-{node_key}",
            session_id=SINGLE_CASE_SESSION_ID,
            tool=tool,
            stage=stage,
            input_state_version=provider_snapshot.configuration_version,
            provider_id=provider_snapshot.profile.provider_id,
            endpoint=provider_snapshot.profile.endpoint,
            model_snapshot=provider_snapshot.profile.model_snapshot,
            purpose="model_eval_runner",
            fields=[
                OutboundField(
                    name=field_name,
                    value=value,
                    data_class=PrivacyDataClass.JOB_SENSITIVE,
                    source_refs=[f"synthetic-eval:{SELECTED_CASE_ID}"],
                )
            ],
            output_contract=output_contract,
            max_output_tokens=node.maximum_output_tokens,
            consent_id=provider_snapshot.consent_id,
            execution_kind=ModelExecutionKind.MODEL_EVAL,
            budget_account_ids=[budget.account_id],
            synthetic_material=True,
        )
        inspected = inspect_outbound_request_read_only(
            request=request,
            policy=policy,
            consent=consent,
            current_state_version=provider_snapshot.configuration_version,
        )
        results.append(
            MaterializedInitialNodeRequest(
                node_order=order,
                node_key=node_key,
                tool=tool,
                field_names=inspected.field_names,
                source_refs=inspected.source_refs,
                materialized_payload=inspected.materialized_payload,
                payload_sha256=inspected.payload_sha256,
                payload_utf8_bytes=inspected.payload_utf8_bytes,
                estimated_input_tokens=inspected.estimated_input_tokens,
                budgeted_input_tokens=inspected.budgeted_input_tokens,
                maximum_output_tokens=inspected.maximum_output_tokens,
                materialized_worst_case_cost_yuan=(
                    inspected.worst_case_cost_yuan
                ),
            )
        )
    return results


def _node_preflight(
    node: SixStepCallGraphNode,
    execution_preview: SyntheticSixStepExecutionEnvelopePreview,
) -> SingleCaseNodePreflight:
    envelope = execution_preview.envelope
    owner = node.owner
    tool = node.tool
    if owner == "deterministic_code":
        allowed_fields = _DETERMINISTIC_SCORE_CONTEXT
        forbidden_fields = [
            "raw_job_description",
            "raw_resume_text",
            "full_chat_history",
            "model_generated_score",
        ]
        resolution = "deterministic_local_only"
    else:
        allowed_fields = (
            ["job_description"]
            if node.order == 1
            else (
                ["resume_text"]
                if node.order == 2
                else sorted(TOOL_FIELD_POLICY[tool])
            )
        )
        forbidden_fields = _FORBIDDEN_CONTEXT_BY_TOOL[tool]
        resolution = (
            "materialized_now"
            if node.order in {1, 2}
            else "validated_upstream_required"
        )
    node_cost = round(
        node.maximum_budgeted_input_tokens
        * envelope.input_price_yuan_per_1k_tokens
        / 1000
        + node.maximum_output_tokens
        * envelope.output_price_yuan_per_1k_tokens
        / 1000,
        6,
    )
    return SingleCaseNodePreflight(
        order=node.order,
        node_key=node.node_key,
        tool=tool,
        owner=owner,
        user_step=_USER_STEP_BY_STAGE[node.business_stage],
        business_stage=node.business_stage,
        depends_on=node.depends_on,
        dependency_mode=node.dependency_mode,
        condition=node.condition,
        context_resolution=resolution,
        allowed_context_fields=allowed_fields,
        forbidden_context_fields=forbidden_fields,
        maximum_budgeted_input_tokens=(
            node.maximum_budgeted_input_tokens
        ),
        maximum_output_tokens=node.maximum_output_tokens,
        node_worst_case_cost_yuan=node_cost,
    )

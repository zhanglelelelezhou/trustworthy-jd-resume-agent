from __future__ import annotations

import hashlib
import json
from typing import Literal

from pydantic import Field, model_validator

from agent_service.domain import StrictModel

from .catalog import CORE_CASES, role_profile
from .six_step_plan import SyntheticSixStepEndToEndPlan


SIX_STEP_EXECUTION_ENVELOPE_VERSION = "six-step-execution-envelope-v1"
SIX_STEP_GRAPH_VERSION = "six-step-conditional-call-graph-v1"
SIX_STEP_NODE_LIMITS_VERSION = "six-step-node-token-limits-v1"
SIX_STEP_CONFIRMATION_CONTRACT_VERSION = "six-step-one-time-confirmation-v1"
SIX_STEP_RECOVERY_CONTRACT_VERSION = "six-step-node-recovery-v1"
SIX_STEP_SHARD_POLICY_VERSION = "six-step-role-shards-v1"

MODEL_INPUT_LIMITS: dict[str, int] = {
    "extract_job_requirements": 4_096,
    "extract_resume_evidence": 8_192,
    "match_requirements_to_evidence": 8_192,
    "generate_clarification_questions": 8_192,
    "validate_user_evidence": 6_144,
    "generate_resume_optimization_plan": 8_192,
    "generate_targeted_resume": 12_288,
    "review_resume_and_generate_defense_pack": 16_384,
}

MODEL_OUTPUT_LIMITS: dict[str, int] = {
    "extract_job_requirements": 2_048,
    "extract_resume_evidence": 1_024,
    "match_requirements_to_evidence": 1_024,
    "generate_clarification_questions": 1_536,
    "validate_user_evidence": 2_048,
    "generate_resume_optimization_plan": 3_072,
    "generate_targeted_resume": 4_096,
    "review_resume_and_generate_defense_pack": 4_096,
}


class SixStepCallGraphNode(StrictModel):
    order: int = Field(ge=1, le=22)
    node_key: str = Field(min_length=1)
    tool: str = Field(min_length=1)
    owner: Literal["cloud_model", "deterministic_code"]
    business_stage: str = Field(min_length=1)
    depends_on: list[str]
    dependency_mode: Literal["all", "any", "all_executed"] = "all"
    condition: str = Field(min_length=1)
    maximum_budgeted_input_tokens: int = Field(ge=0)
    maximum_output_tokens: int = Field(ge=0)
    checkpoint_after_success: Literal[True] = True
    failure_preserves_previous_checkpoint: Literal[True] = True

    @model_validator(mode="after")
    def validate_owner_limits(self) -> "SixStepCallGraphNode":
        if self.owner == "deterministic_code" and (
            self.maximum_budgeted_input_tokens != 0
            or self.maximum_output_tokens != 0
        ):
            raise ValueError("确定性节点不能声明模型 Token 上限。")
        if self.owner == "cloud_model" and (
            self.maximum_budgeted_input_tokens <= 0
            or self.maximum_output_tokens <= 0
        ):
            raise ValueError("模型节点必须声明正数输入和输出 Token 上限。")
        if self.dependency_mode == "any" and len(self.depends_on) < 2:
            raise ValueError("any 依赖必须至少声明两个候选上游节点。")
        return self


class SixStepRoleShard(StrictModel):
    shard_id: str = Field(min_length=1)
    role_key: str = Field(min_length=1)
    role_label: str = Field(min_length=1)
    case_ids: list[str] = Field(min_length=4, max_length=4)
    case_count: Literal[4] = 4
    maximum_model_calls: Literal[76] = 76
    maximum_output_tokens: Literal[180_224] = 180_224
    worst_case_cost_yuan: float = Field(gt=0)


class SixStepConfirmationContract(StrictModel):
    version: Literal[SIX_STEP_CONFIRMATION_CONTRACT_VERSION] = (
        SIX_STEP_CONFIRMATION_CONTRACT_VERSION
    )
    token_ttl_seconds: Literal[600] = 600
    token_single_use: Literal[True] = True
    token_bound_to_plan_envelope_provider_and_consent: Literal[True] = True
    required_confirmations: list[str] = Field(min_length=1)
    one_time_token_issued: Literal[False] = False


class SixStepRecoveryContract(StrictModel):
    version: Literal[SIX_STEP_RECOVERY_CONTRACT_VERSION] = (
        SIX_STEP_RECOVERY_CONTRACT_VERSION
    )
    checkpoint_granularity: Literal["accepted_graph_node"] = (
        "accepted_graph_node"
    )
    append_only_ledger_records_hashes_cost_and_status: Literal[True] = True
    encrypted_state_artifact_required_for_resume: Literal[True] = True
    ledger_must_not_store_prompt_raw_response_or_resume_text: Literal[True] = True
    resume_requires_matching_plan_envelope_provider_and_state_hashes: Literal[
        True
    ] = True
    missing_or_corrupt_state_pauses_without_automatic_rebilling: Literal[True] = (
        True
    )
    completed_node_must_not_be_recalled: Literal[True] = True


class SyntheticSixStepExecutionEnvelope(StrictModel):
    envelope_version: Literal[SIX_STEP_EXECUTION_ENVELOPE_VERSION] = (
        SIX_STEP_EXECUTION_ENVELOPE_VERSION
    )
    graph_version: Literal[SIX_STEP_GRAPH_VERSION] = SIX_STEP_GRAPH_VERSION
    node_limits_version: Literal[SIX_STEP_NODE_LIMITS_VERSION] = (
        SIX_STEP_NODE_LIMITS_VERSION
    )
    shard_policy_version: Literal[SIX_STEP_SHARD_POLICY_VERSION] = (
        SIX_STEP_SHARD_POLICY_VERSION
    )
    plan_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    component_manifest_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    provider_binding_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    price_version: str = Field(min_length=1)
    input_price_yuan_per_1k_tokens: float = Field(gt=0)
    output_price_yuan_per_1k_tokens: float = Field(gt=0)
    gateway_request_overhead_tokens: int = Field(ge=0)
    input_ceiling_includes_gateway_overhead: Literal[True] = True
    selected_shard: SixStepRoleShard
    all_role_shards: list[SixStepRoleShard] = Field(min_length=6, max_length=6)
    graph_nodes: list[SixStepCallGraphNode] = Field(min_length=22, max_length=22)
    model_node_count_per_case: Literal[19] = 19
    deterministic_node_count_per_case: Literal[3] = 3
    maximum_budgeted_input_tokens_per_case: Literal[172_032] = 172_032
    maximum_output_tokens_per_case: Literal[45_056] = 45_056
    maximum_model_calls_selected_shard: Literal[76] = 76
    maximum_budgeted_input_tokens_selected_shard: Literal[688_128] = 688_128
    maximum_output_tokens_selected_shard: Literal[180_224] = 180_224
    selected_shard_worst_case_cost_yuan: float = Field(gt=0)
    full_calibration_worst_case_cost_yuan: float = Field(gt=0)
    confirmation_contract: SixStepConfirmationContract
    recovery_contract: SixStepRecoveryContract
    prompt_materialized_node_count: Literal[0] = 0
    actual_token_count_known_before_execution: Literal[False] = False
    exact_cost_known_before_provider_usage: Literal[False] = False
    node_cost_ceiling_exact_for_versioned_limits: Literal[True] = True
    budget_reservation_created: Literal[False] = False
    network_execution_enabled: Literal[False] = False
    execution_enabled: Literal[False] = False
    manifest_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def validate_envelope(self) -> "SyntheticSixStepExecutionEnvelope":
        if [node.order for node in self.graph_nodes] != list(range(1, 23)):
            raise ValueError("端到端调用图节点必须按 1–22 连续排序。")
        node_keys = [node.node_key for node in self.graph_nodes]
        if len(node_keys) != len(set(node_keys)):
            raise ValueError("端到端调用图节点键不能重复。")
        known = set(node_keys)
        if any(
            dependency not in known
            for node in self.graph_nodes
            for dependency in node.depends_on
        ):
            raise ValueError("调用图依赖必须引用同一图中的节点。")
        order_by_key = {node.node_key: node.order for node in self.graph_nodes}
        if any(
            order_by_key[dependency] >= node.order
            for node in self.graph_nodes
            for dependency in node.depends_on
        ):
            raise ValueError("调用图节点只能依赖已经完成的上游节点。")
        model_nodes = [node for node in self.graph_nodes if node.owner == "cloud_model"]
        deterministic_nodes = [
            node for node in self.graph_nodes if node.owner == "deterministic_code"
        ]
        if len(model_nodes) != 19 or len(deterministic_nodes) != 3:
            raise ValueError("单案例调用图必须包含 19 个模型节点和 3 个确定性节点。")
        if sum(node.maximum_budgeted_input_tokens for node in model_nodes) != 172_032:
            raise ValueError("单案例输入 Token 硬上限与节点明细不一致。")
        if sum(node.maximum_output_tokens for node in model_nodes) != 45_056:
            raise ValueError("单案例输出 Token 硬上限与节点明细不一致。")
        if self.selected_shard not in self.all_role_shards:
            raise ValueError("选中分片必须来自六个岗位分片清单。")
        return self


def _model_node(
    order: int,
    node_key: str,
    tool: str,
    stage: str,
    depends_on: list[str],
    condition: str,
    dependency_mode: Literal["all", "any", "all_executed"] = "all",
) -> SixStepCallGraphNode:
    return SixStepCallGraphNode(
        order=order,
        node_key=node_key,
        tool=tool,
        owner="cloud_model",
        business_stage=stage,
        depends_on=depends_on,
        dependency_mode=dependency_mode,
        condition=condition,
        maximum_budgeted_input_tokens=MODEL_INPUT_LIMITS[tool],
        maximum_output_tokens=MODEL_OUTPUT_LIMITS[tool],
    )


def _score_node(
    order: int,
    node_key: str,
    depends_on: list[str],
) -> SixStepCallGraphNode:
    return SixStepCallGraphNode(
        order=order,
        node_key=node_key,
        tool="calculate_match_score",
        owner="deterministic_code",
        business_stage="initial_match" if order == 4 else "clarification",
        depends_on=depends_on,
        condition="对应匹配节点已经通过确定性门禁并提交",
        maximum_budgeted_input_tokens=0,
        maximum_output_tokens=0,
    )


def build_six_step_call_graph() -> list[SixStepCallGraphNode]:
    return [
        _model_node(1, "extract_requirements", "extract_job_requirements", "materials", [], "始终执行"),
        _model_node(2, "extract_evidence", "extract_resume_evidence", "evidence", [], "始终执行"),
        _model_node(3, "match_initial", "match_requirements_to_evidence", "initial_match", ["extract_requirements", "extract_evidence"], "要求集合已完整确认"),
        _score_node(4, "score_initial", ["match_initial"]),
        _model_node(5, "questions_round_1", "generate_clarification_questions", "clarification", ["score_initial"], "存在达到信息增益阈值的可澄清缺口"),
        _model_node(6, "validate_round_1_answer_1", "validate_user_evidence", "clarification", ["questions_round_1"], "第一轮生成第 1 个问题且合成回答已提交"),
        _model_node(7, "validate_round_1_answer_2", "validate_user_evidence", "clarification", ["questions_round_1"], "第一轮生成第 2 个问题且合成回答已提交"),
        _model_node(8, "validate_round_1_answer_3", "validate_user_evidence", "clarification", ["questions_round_1"], "第一轮生成第 3 个问题且合成回答已提交"),
        _model_node(9, "match_after_round_1", "match_requirements_to_evidence", "clarification", ["validate_round_1_answer_1", "validate_round_1_answer_2", "validate_round_1_answer_3"], "第一轮实际生成问题对应的验证节点已经全部完成", "all_executed"),
        _score_node(10, "score_after_round_1", ["match_after_round_1"]),
        _model_node(11, "questions_round_2", "generate_clarification_questions", "clarification", ["score_after_round_1"], "停止条件未满足且第二轮仍有高信息增益缺口"),
        _model_node(12, "validate_round_2_answer_1", "validate_user_evidence", "clarification", ["questions_round_2"], "第二轮生成第 1 个问题且合成回答已提交"),
        _model_node(13, "validate_round_2_answer_2", "validate_user_evidence", "clarification", ["questions_round_2"], "第二轮生成第 2 个问题且合成回答已提交"),
        _model_node(14, "validate_round_2_answer_3", "validate_user_evidence", "clarification", ["questions_round_2"], "第二轮生成第 3 个问题且合成回答已提交"),
        _model_node(15, "match_after_round_2", "match_requirements_to_evidence", "clarification", ["validate_round_2_answer_1", "validate_round_2_answer_2", "validate_round_2_answer_3"], "第二轮实际生成问题对应的验证节点已经全部完成", "all_executed"),
        _score_node(16, "score_after_round_2", ["match_after_round_2"]),
        _model_node(17, "optimization_plan", "generate_resume_optimization_plan", "optimization_plan", ["score_initial", "score_after_round_1", "score_after_round_2"], "采用当前已完成的最新评分；澄清已完成、跳过或按停止策略终止", "any"),
        _model_node(18, "targeted_resume_initial", "generate_targeted_resume", "resume_generation", ["optimization_plan"], "全部方案决定完成且完整方案版本已锁定"),
        _model_node(19, "reviewer_initial", "review_resume_and_generate_defense_pack", "review", ["targeted_resume_initial"], "初稿通过四层确定性门禁"),
        _model_node(20, "targeted_resume_repair", "generate_targeted_resume", "resume_generation", ["reviewer_initial"], "Reviewer 仅发现符合单次返修政策的问题"),
        _model_node(21, "reviewer_after_repair", "review_resume_and_generate_defense_pack", "review", ["targeted_resume_repair"], "已经消费唯一返修额度并形成新草稿"),
        _model_node(22, "defense_pack", "review_resume_and_generate_defense_pack", "review", ["reviewer_initial", "reviewer_after_repair"], "采用当前草稿对应的最新独立 Reviewer 结果，且该 Reviewer 门禁已通过", "any"),
    ]


def _cost(
    *,
    input_tokens: int,
    output_tokens: int,
    input_price_yuan_per_1k_tokens: float,
    output_price_yuan_per_1k_tokens: float,
) -> float:
    return round(
        input_tokens * input_price_yuan_per_1k_tokens / 1000
        + output_tokens * output_price_yuan_per_1k_tokens / 1000,
        6,
    )


def _role_shards(
    *,
    per_case_cost_yuan: float,
) -> list[SixStepRoleShard]:
    shards: list[SixStepRoleShard] = []
    role_keys = tuple(dict.fromkeys(case.role_key for case in CORE_CASES))
    for role_key in role_keys:
        case_ids = [
            case.case_id
            for case in CORE_CASES
            if case.split == "calibration" and case.role_key == role_key
        ]
        profile = role_profile(role_key)
        shards.append(
            SixStepRoleShard(
                shard_id=f"six-step-calibration-{role_key}-v1",
                role_key=role_key,
                role_label=profile.label,
                case_ids=case_ids,
                worst_case_cost_yuan=round(per_case_cost_yuan * len(case_ids), 6),
            )
        )
    return shards


def _unsigned_envelope_payload(
    *,
    plan: SyntheticSixStepEndToEndPlan,
    selected_role_key: str,
    price_version: str,
    input_price_yuan_per_1k_tokens: float,
    output_price_yuan_per_1k_tokens: float,
    gateway_request_overhead_tokens: int,
) -> dict[str, object]:
    nodes = build_six_step_call_graph()
    model_nodes = [node for node in nodes if node.owner == "cloud_model"]
    input_tokens_per_case = sum(
        node.maximum_budgeted_input_tokens for node in model_nodes
    )
    output_tokens_per_case = sum(node.maximum_output_tokens for node in model_nodes)
    per_case_cost = _cost(
        input_tokens=input_tokens_per_case,
        output_tokens=output_tokens_per_case,
        input_price_yuan_per_1k_tokens=input_price_yuan_per_1k_tokens,
        output_price_yuan_per_1k_tokens=output_price_yuan_per_1k_tokens,
    )
    shards = _role_shards(per_case_cost_yuan=per_case_cost)
    try:
        selected_shard = next(
            shard for shard in shards if shard.role_key == selected_role_key
        )
    except StopIteration as exc:
        raise ValueError("选中的端到端岗位分片不存在。") from exc
    return {
        "envelope_version": SIX_STEP_EXECUTION_ENVELOPE_VERSION,
        "graph_version": SIX_STEP_GRAPH_VERSION,
        "node_limits_version": SIX_STEP_NODE_LIMITS_VERSION,
        "shard_policy_version": SIX_STEP_SHARD_POLICY_VERSION,
        "plan_sha256": plan.manifest_sha256,
        "component_manifest_sha256": plan.component_manifest_sha256,
        "provider_binding_sha256": plan.provider_binding_sha256,
        "price_version": price_version,
        "input_price_yuan_per_1k_tokens": input_price_yuan_per_1k_tokens,
        "output_price_yuan_per_1k_tokens": output_price_yuan_per_1k_tokens,
        "gateway_request_overhead_tokens": gateway_request_overhead_tokens,
        "input_ceiling_includes_gateway_overhead": True,
        "selected_shard": selected_shard.model_dump(mode="json"),
        "all_role_shards": [shard.model_dump(mode="json") for shard in shards],
        "graph_nodes": [node.model_dump(mode="json") for node in nodes],
        "model_node_count_per_case": 19,
        "deterministic_node_count_per_case": 3,
        "maximum_budgeted_input_tokens_per_case": input_tokens_per_case,
        "maximum_output_tokens_per_case": output_tokens_per_case,
        "maximum_model_calls_selected_shard": 76,
        "maximum_budgeted_input_tokens_selected_shard": input_tokens_per_case * 4,
        "maximum_output_tokens_selected_shard": output_tokens_per_case * 4,
        "selected_shard_worst_case_cost_yuan": selected_shard.worst_case_cost_yuan,
        "full_calibration_worst_case_cost_yuan": round(per_case_cost * 24, 6),
        "confirmation_contract": SixStepConfirmationContract(
            required_confirmations=[
                "confirm_selected_four_case_synthetic_role_shard",
                "confirm_plan_component_provider_consent_and_price_binding",
                "confirm_conditional_graph_and_node_token_limits",
                "confirm_selected_shard_worst_case_cost_ceiling",
                "confirm_no_locked_or_real_material",
                "confirm_no_automatic_retry_or_provider_switch",
                "confirm_node_checkpoint_and_encrypted_state_recovery",
            ]
        ).model_dump(mode="json"),
        "recovery_contract": SixStepRecoveryContract().model_dump(mode="json"),
        "prompt_materialized_node_count": 0,
        "actual_token_count_known_before_execution": False,
        "exact_cost_known_before_provider_usage": False,
        "node_cost_ceiling_exact_for_versioned_limits": True,
        "budget_reservation_created": False,
        "network_execution_enabled": False,
        "execution_enabled": False,
    }


def calculate_execution_envelope_sha256(payload: dict[str, object]) -> str:
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def build_synthetic_six_step_execution_envelope(
    *,
    plan: SyntheticSixStepEndToEndPlan,
    selected_role_key: str,
    price_version: str,
    input_price_yuan_per_1k_tokens: float,
    output_price_yuan_per_1k_tokens: float,
    gateway_request_overhead_tokens: int,
) -> SyntheticSixStepExecutionEnvelope:
    payload = _unsigned_envelope_payload(
        plan=plan,
        selected_role_key=selected_role_key,
        price_version=price_version,
        input_price_yuan_per_1k_tokens=input_price_yuan_per_1k_tokens,
        output_price_yuan_per_1k_tokens=output_price_yuan_per_1k_tokens,
        gateway_request_overhead_tokens=gateway_request_overhead_tokens,
    )
    return SyntheticSixStepExecutionEnvelope(
        **payload,
        manifest_sha256=calculate_execution_envelope_sha256(payload),
    )


def verify_synthetic_six_step_execution_envelope(
    envelope: SyntheticSixStepExecutionEnvelope,
) -> bool:
    payload = envelope.model_dump(mode="json", exclude={"manifest_sha256"})
    return calculate_execution_envelope_sha256(payload) == envelope.manifest_sha256

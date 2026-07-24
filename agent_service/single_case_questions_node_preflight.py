from __future__ import annotations

import hashlib
import json
import secrets
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from typing import Literal

from pydantic import Field, ValidationError

from .clarification_policy import (
    DEFAULT_CLARIFICATION_POLICY_VERSION,
    get_clarification_policy,
    question_budget_for,
)
from .clarification_questions_eval import (
    CLARIFICATION_QUESTIONS_EVAL_POLICY_VERSION,
    CLARIFICATION_QUESTIONS_EVAL_TOOL,
    CLARIFICATION_QUESTIONS_FINALIZATION_POLICY_VERSION,
    CLARIFICATION_QUESTIONS_MAX_OUTPUT_TOKENS,
    CLARIFICATION_QUESTIONS_OUTPUT_CONTRACT,
    CLARIFICATION_QUESTIONS_PROMPT_VERSION,
    SyntheticClarificationEvidence,
    SyntheticClarificationGap,
    SyntheticClarificationQuestionCase,
    clarification_questions_provider_context,
    ranked_case_gaps,
    selected_case_gaps,
)
from .domain import (
    BusinessStage,
    ClarificationHistoryIndex,
    MatchScore,
    StrictModel,
)
from .errors import AgentServiceError, PersistenceError
from .extract_requirements_eval import EvalProviderSnapshot
from .outbound_preflight import inspect_outbound_request_read_only
from .privacy_gateway import (
    BudgetManager,
    ConsentRegistry,
    GatewayCallRequest,
    ModelExecutionKind,
    OutboundField,
    PrivacyDataClass,
)
from .single_case_checkpoint_handoff import SingleCaseCheckpointHandoffService
from .single_case_match_node_execution import SingleCaseMatchNodeRunResult
from .single_case_score_node_execution import (
    SingleCaseScoreNodeRunResult,
    build_initial_score_projection,
)
from .single_case_six_step_preflight import SELECTED_CASE_ID


SINGLE_CASE_QUESTIONS_NODE_PREFLIGHT_VERSION = (
    "single-case-questions-node-preflight-v1"
)
SINGLE_CASE_QUESTIONS_NODE_CONFIRMATION_VERSION = (
    "single-case-questions-node-confirmation-v1"
)
SINGLE_CASE_QUESTIONS_NODE_TTL_SECONDS = 600
SINGLE_CASE_QUESTIONS_NODE_SESSION_ID = (
    "m4-5p-single-case-questions-node"
)
SINGLE_CASE_QUESTIONS_NODE_CASE_ID = (
    "single-case-agent-application-questions-round-1-v1"
)


def _sha256_json(value: object) -> str:
    return hashlib.sha256(
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()


def build_round_one_questions_case(
    projection: object,
) -> SyntheticClarificationQuestionCase:
    """Build the deterministic node-five case from the trusted score projection."""
    requirements = projection.requirements.requirements  # type: ignore[attr-defined]
    evidences = projection.evidence.evidences  # type: ignore[attr-defined]
    matches = projection.matches.matches  # type: ignore[attr-defined]
    requirements_by_id = {item.requirement_id: item for item in requirements}
    evidence_by_id = {item.evidence_id: item for item in evidences}
    candidate_gaps: list[SyntheticClarificationGap] = []
    for match in matches:
        if not match.needs_clarification:
            continue
        requirement = requirements_by_id.get(match.requirement_id)
        if requirement is None:
            raise AgentServiceError(
                "single_case_questions_node_requirement_binding_missing",
                "匹配缺口引用了未知要求。",
                409,
            )
        evidence_ids = list(dict.fromkeys(
            ([match.primary_evidence_id] if match.primary_evidence_id else [])
            + match.supporting_evidence_ids
        ))
        related = [
            evidence_by_id[item]
            for item in evidence_ids
            if item in evidence_by_id
        ][:2]
        candidate_gaps.append(SyntheticClarificationGap(
            requirement_id=requirement.requirement_id,
            normalized_skill=requirement.normalized_skill,
            importance=requirement.importance,
            match_status=match.status,
            related_evidence=[
                SyntheticClarificationEvidence(
                    evidence_id=item.evidence_id,
                    claim=item.claim,
                    normalized_skill=item.normalized_skill,
                )
                for item in related
            ],
        ))
    if not candidate_gaps:
        raise AgentServiceError(
            "single_case_questions_node_no_eligible_gap",
            "当前检查点没有达到澄清条件的缺口，第 5 模型节点不得执行。",
            409,
        )
    policy = get_clarification_policy(DEFAULT_CLARIFICATION_POLICY_VERSION)
    history = ClarificationHistoryIndex()
    question_budget = question_budget_for(
        policy_version=policy.version,
        already_asked_count=0,
    )
    if question_budget != 3:
        raise AgentServiceError(
            "single_case_questions_node_budget_policy_changed",
            "当前澄清策略不再允许已认证的第一轮三问题预算。",
            409,
        )
    provisional = SyntheticClarificationQuestionCase(
        case_id=SINGLE_CASE_QUESTIONS_NODE_CASE_ID,
        scenario_case_ids=[SELECTED_CASE_ID],
        role_key="agent_application",
        round_number=1,
        question_budget=question_budget,
        history_index=history,
        candidate_gaps=candidate_gaps,
        expected_question_requirement_ids=[],
    )
    selected_ids = [
        item.gap.requirement.requirement_id
        for item in selected_case_gaps(provisional)
    ]
    return SyntheticClarificationQuestionCase.model_validate(
        provisional.model_copy(
            update={"expected_question_requirement_ids": selected_ids},
            deep=True,
        ).model_dump(mode="json")
    )


class SelectedClarificationGapPreview(StrictModel):
    requirement_id: str = Field(min_length=1)
    normalized_skill: str = Field(min_length=1)
    importance: int = Field(ge=1, le=5)
    match_status: str = Field(min_length=1)
    estimated_information_gain: float = Field(ge=0, le=1)
    selection_rank: int = Field(ge=1, le=3)
    related_evidence_ids: list[str]
    evidence_ids_remain_local: Literal[True] = True


class SingleCaseQuestionsNodePreflightCheck(StrictModel):
    check_id: str = Field(min_length=1)
    status: Literal["pass"] = "pass"


class SingleCaseQuestionsNodePreflight(StrictModel):
    preview_version: Literal[SINGLE_CASE_QUESTIONS_NODE_PREFLIGHT_VERSION] = (
        SINGLE_CASE_QUESTIONS_NODE_PREFLIGHT_VERSION
    )
    confirmation_version: Literal[
        SINGLE_CASE_QUESTIONS_NODE_CONFIRMATION_VERSION
    ] = SINGLE_CASE_QUESTIONS_NODE_CONFIRMATION_VERSION
    confirmation_token: str = Field(pattern=r"^[0-9a-f]{64}$")
    confirmation_token_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    confirmation_plan_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    confirmation_token_ttl_seconds: Literal[600] = (
        SINGLE_CASE_QUESTIONS_NODE_TTL_SECONDS
    )
    expires_at: datetime
    run_id: str = Field(min_length=1, max_length=200)
    case_id: Literal[SELECTED_CASE_ID] = SELECTED_CASE_ID
    calibration_case_id: Literal[SINGLE_CASE_QUESTIONS_NODE_CASE_ID] = (
        SINGLE_CASE_QUESTIONS_NODE_CASE_ID
    )
    node_key: Literal["questions_round_1"] = "questions_round_1"
    node_order: Literal[5] = 5
    tool: Literal["generate_clarification_questions"] = (
        CLARIFICATION_QUESTIONS_EVAL_TOOL
    )
    node_owner: Literal["cloud_model"] = "cloud_model"
    prompt_contract_version: Literal[
        CLARIFICATION_QUESTIONS_PROMPT_VERSION
    ] = CLARIFICATION_QUESTIONS_PROMPT_VERSION
    eval_policy_version: Literal[
        CLARIFICATION_QUESTIONS_EVAL_POLICY_VERSION
    ] = CLARIFICATION_QUESTIONS_EVAL_POLICY_VERSION
    finalization_policy_version: Literal[
        CLARIFICATION_QUESTIONS_FINALIZATION_POLICY_VERSION
    ] = CLARIFICATION_QUESTIONS_FINALIZATION_POLICY_VERSION
    clarification_policy_version: Literal[
        DEFAULT_CLARIFICATION_POLICY_VERSION
    ] = DEFAULT_CLARIFICATION_POLICY_VERSION
    source_checkpoint_artifact_id: str = Field(min_length=36, max_length=36)
    source_checkpoint_state_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    source_checkpoint_envelope_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    source_score_transaction_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    score_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    trusted_projection_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    clarification_history_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    deterministic_selection_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    round_number: Literal[1] = 1
    question_budget: Literal[3] = 3
    candidate_gap_count: int = Field(ge=1)
    selected_gap_count: int = Field(ge=1, le=3)
    deferred_gap_count: int = Field(ge=0)
    below_threshold_gap_count: int = Field(ge=0)
    selected_gaps: list[SelectedClarificationGapPreview] = Field(
        min_length=1,
        max_length=3,
    )
    deferred_requirement_ids: list[str]
    below_threshold_requirement_ids: list[str]
    materialized_gaps: str = Field(min_length=1)
    materialized_question_history_index: str = Field(min_length=1)
    materialized_output_contract: str = Field(min_length=1)
    materialized_payload: str = Field(min_length=1)
    payload_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    output_contract_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    payload_utf8_bytes: int = Field(gt=0)
    estimated_input_tokens: int = Field(gt=0)
    budgeted_input_tokens: int = Field(gt=0)
    maximum_output_tokens: Literal[1536] = (
        CLARIFICATION_QUESTIONS_MAX_OUTPUT_TOKENS
    )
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
    configuration_version: int = Field(ge=1)
    worst_case_reservation_yuan: float = Field(gt=0)
    eval_budget_spent_yuan: float = Field(ge=0)
    eval_budget_preexisting_reserved_yuan: float = Field(ge=0)
    eval_budget_remaining_yuan: float = Field(ge=0)
    check_count: Literal[30] = 30
    passed_check_count: Literal[30] = 30
    checks: list[SingleCaseQuestionsNodePreflightCheck] = Field(
        min_length=30,
        max_length=30,
    )
    deterministic_gap_selection_used: Literal[True] = True
    model_may_only_draft_language: Literal[True] = True
    deterministic_finalization_required: Literal[True] = True
    exact_checkpoint_bound: Literal[True] = True
    score_revalidated: Literal[True] = True
    evidence_fragments_sent_to_model: Literal[False] = False
    raw_job_description_included: Literal[False] = False
    raw_resume_text_included: Literal[False] = False
    chat_history_included: Literal[False] = False
    scoring_context_included: Literal[False] = False
    locked_set_included: Literal[False] = False
    real_material_included: Literal[False] = False
    raw_confirmation_token_persisted: Literal[False] = False
    request_audit_written: Literal[False] = False
    budget_reservation_created: Literal[False] = False
    network_called: Literal[False] = False
    model_called: Literal[False] = False
    actual_cost_yuan: Literal[0] = 0
    execution_endpoint_available: Literal[False] = False


class SingleCaseQuestionsNodePreflightService:
    def __init__(
        self,
        *,
        consent_registry: ConsentRegistry,
        budget_manager: BudgetManager,
        budget_account_id: str,
        snapshot_resolver: Callable[[], EvalProviderSnapshot],
        provider_binding_resolver: Callable[[], str | None],
    ) -> None:
        self.consent_registry = consent_registry
        self.budget_manager = budget_manager
        self.budget_account_id = budget_account_id
        self.snapshot_resolver = snapshot_resolver
        self.provider_binding_resolver = provider_binding_resolver

    def prepare(
        self,
        *,
        source_result: SingleCaseScoreNodeRunResult,
        match_source_result: SingleCaseMatchNodeRunResult,
        runtime: SingleCaseCheckpointHandoffService,
        now: datetime | None = None,
    ) -> SingleCaseQuestionsNodePreflight:
        if not runtime.ledger.persistent or not runtime.ledger.verify_integrity():
            raise AgentServiceError(
                "single_case_questions_node_ledger_unavailable",
                "第 5 节点预检需要完整性通过的持久账本。",
                409,
            )
        if (
            source_result.status != "completed"
            or source_result.deterministic_gate != "pass"
            or not source_result.formal_checkpoint_committed
            or source_result.checkpoint_after_artifact_id is None
            or source_result.score is None
        ):
            raise AgentServiceError(
                "single_case_questions_node_source_result_invalid",
                "第 5 节点需要已通过并提交检查点的第 4 节点评分结果。",
                409,
            )
        if (
            match_source_result.status != "completed"
            or match_source_result.eval_gate != "pass"
            or not match_source_result.formal_eval_checkpoint_committed
            or match_source_result.checkpoint_after_artifact_id is None
            or source_result.source_checkpoint_artifact_id
            != match_source_result.checkpoint_after_artifact_id
        ):
            raise AgentServiceError(
                "single_case_questions_node_match_source_invalid",
                "第 4 节点与第 3 节点的来源链无法唯一衔接。",
                409,
            )

        source_snapshot = runtime.executor.recover(
            run_id=source_result.run_id,
            case_id=source_result.case_id,
        )
        if (
            source_snapshot.completed_node_keys
            != [
                "extract_requirements",
                "extract_evidence",
                "match_initial",
                "score_initial",
            ]
            or source_snapshot.next_node_keys != ["questions_round_1"]
            or source_snapshot.checkpoint.artifact_id
            != source_result.checkpoint_after_artifact_id
        ):
            raise AgentServiceError(
                "single_case_questions_node_checkpoint_not_at_node_five",
                "正式检查点没有停在唯一的第 5 节点之前。",
                409,
            )
        node = runtime.executor.nodes_by_key.get("questions_round_1")
        if (
            node is None
            or node.order != 5
            or node.tool != CLARIFICATION_QUESTIONS_EVAL_TOOL
            or node.owner != "cloud_model"
            or node.maximum_output_tokens
            != CLARIFICATION_QUESTIONS_MAX_OUTPUT_TOKENS
        ):
            raise AgentServiceError(
                "single_case_questions_node_graph_binding_invalid",
                "六步图中的第 5 节点合同与已认证问题生成工具不一致。",
                409,
            )

        snapshot: EvalProviderSnapshot = self.snapshot_resolver()
        provider_binding = self.provider_binding_resolver()
        if provider_binding != source_snapshot.checkpoint.provider_binding_sha256:
            raise AgentServiceError(
                "single_case_questions_node_provider_binding_changed",
                "当前 Provider 与第 4 节点检查点绑定不一致。",
                409,
            )
        try:
            source_receipt = runtime.executor.artifact_store.load_receipt(
                source_snapshot.checkpoint.artifact_id
            )
            source_state = runtime.executor.artifact_store.load_checkpoint(
                source_receipt
            )
            match_receipt = runtime.executor.artifact_store.load_receipt(
                source_result.source_checkpoint_artifact_id
            )
            match_state = runtime.executor.artifact_store.load_checkpoint(
                match_receipt
            )
            upstream_receipt = runtime.executor.artifact_store.load_receipt(
                match_source_result.source_checkpoint_artifact_id
            )
            runtime.executor.artifact_store.load_checkpoint(upstream_receipt)
        except PersistenceError as exc:
            raise AgentServiceError(
                "single_case_questions_node_checkpoint_authentication_failed",
                "第 2 至第 4 节点的来源检查点没有全部通过认证解密。",
                409,
            ) from exc

        projection = build_initial_score_projection(
            state=match_state,
            upstream_checkpoint_artifact_id=(
                match_source_result.source_checkpoint_artifact_id
            ),
            upstream_checkpoint_state_sha256=upstream_receipt.state_sha256,
            expected_trusted_projection_sha256=(
                match_source_result.trusted_projection_sha256
            ),
        )
        score_objects = [
            item
            for item in source_state.state_objects
            if item.object_type == "accepted_deterministic_match_score"
        ]
        if len(score_objects) != 1:
            raise AgentServiceError(
                "single_case_questions_node_score_object_missing",
                "第 4 节点检查点必须且只能包含一个已接受评分对象。",
                409,
            )
        try:
            checkpoint_score = MatchScore.model_validate_json(
                score_objects[0].synthetic_value
            )
        except (ValidationError, ValueError) as exc:
            raise AgentServiceError(
                "single_case_questions_node_score_contract_invalid",
                "第 4 节点评分对象不符合当前合同。",
                409,
            ) from exc
        if (
            checkpoint_score != projection.score
            or source_result.score != projection.score
            or source_result.score_sha256 != projection.score_sha256
            or _sha256_json(checkpoint_score.model_dump(mode="json"))
            != projection.score_sha256
        ):
            raise AgentServiceError(
                "single_case_questions_node_score_binding_changed",
                "第 5 节点恢复出的评分与第 4 节点终态不一致。",
                409,
            )

        case = build_round_one_questions_case(projection)
        candidate_gaps = case.candidate_gaps
        policy = get_clarification_policy(DEFAULT_CLARIFICATION_POLICY_VERSION)
        question_budget = case.question_budget
        selected, deferred, below_threshold = self._rank_case(case)
        context = clarification_questions_provider_context(case)
        history_sha256 = hashlib.sha256(
            context["question_history_index"].encode("utf-8")
        ).hexdigest()
        selection_payload = {
            "policy_version": policy.version,
            "round_number": 1,
            "question_budget": question_budget,
            "selected_requirement_ids": [
                item.gap.requirement.requirement_id for item in selected
            ],
            "deferred_requirement_ids": [
                item.gap.requirement.requirement_id for item in deferred
            ],
            "below_threshold_requirement_ids": [
                item.gap.requirement.requirement_id
                for item in below_threshold
            ],
            "information_gain": {
                item.gap.requirement.requirement_id:
                item.estimated_information_gain
                for item in [*selected, *deferred, *below_threshold]
            },
        }
        selection_sha256 = _sha256_json(selection_payload)

        source_refs = [
            f"synthetic-eval:{SINGLE_CASE_QUESTIONS_NODE_CASE_ID}",
            f"checkpoint:{source_snapshot.checkpoint.artifact_id}",
        ]
        gateway_request = GatewayCallRequest(
            call_id="m4-5p-read-only-preflight",
            session_id=SINGLE_CASE_QUESTIONS_NODE_SESSION_ID,
            tool=CLARIFICATION_QUESTIONS_EVAL_TOOL,
            stage=BusinessStage.CLARIFICATION,
            input_state_version=snapshot.configuration_version,
            provider_id=snapshot.profile.provider_id,
            endpoint=snapshot.profile.endpoint,
            model_snapshot=snapshot.profile.model_snapshot,
            purpose="model_eval_runner",
            fields=[
                OutboundField(
                    name="gaps",
                    value=context["gaps"],
                    data_class=PrivacyDataClass.DERIVED_METADATA,
                    source_refs=source_refs,
                    media_type="application/json",
                ),
                OutboundField(
                    name="question_history_index",
                    value=context["question_history_index"],
                    data_class=PrivacyDataClass.DERIVED_METADATA,
                    source_refs=source_refs,
                    media_type="application/json",
                ),
            ],
            output_contract=CLARIFICATION_QUESTIONS_OUTPUT_CONTRACT,
            max_output_tokens=CLARIFICATION_QUESTIONS_MAX_OUTPUT_TOKENS,
            consent_id=snapshot.consent_id,
            execution_kind=ModelExecutionKind.MODEL_EVAL,
            budget_account_ids=[self.budget_account_id],
            synthetic_material=True,
        )
        consent = self.consent_registry.get(snapshot.consent_id)
        inspected = inspect_outbound_request_read_only(
            request=gateway_request,
            policy=snapshot.profile.gateway_policy(),
            consent=consent,
            current_state_version=snapshot.configuration_version,
        )
        if inspected.field_names != ["gaps", "question_history_index"]:
            raise AgentServiceError(
                "single_case_questions_node_context_scope_changed",
                "第 5 节点出站 Context 不再是已认证的两个最小字段。",
                409,
            )
        budget = self.budget_manager.snapshot(self.budget_account_id)
        remaining = max(
            0.0,
            budget.hard_limit_yuan - budget.spent_yuan - budget.reserved_yuan,
        )
        if inspected.worst_case_cost_yuan > remaining + 1e-9:
            raise AgentServiceError(
                "model_budget_exceeded",
                "第 5 节点费用上限超过当前 Eval 剩余预算。",
                409,
            )

        issued_at = now or datetime.now(timezone.utc)
        confirmation_token = secrets.token_hex(32)
        confirmation_token_sha256 = hashlib.sha256(
            confirmation_token.encode("ascii")
        ).hexdigest()
        output_contract_sha256 = hashlib.sha256(
            CLARIFICATION_QUESTIONS_OUTPUT_CONTRACT.encode("utf-8")
        ).hexdigest()
        binding = {
            "checkpoint_artifact_id": source_snapshot.checkpoint.artifact_id,
            "checkpoint_state_sha256": source_snapshot.checkpoint.state_sha256,
            "confirmation_token_sha256": confirmation_token_sha256,
            "consent_id": snapshot.consent_id,
            "deterministic_selection_sha256": selection_sha256,
            "payload_sha256": inspected.payload_sha256,
            "price_version": snapshot.profile.price_version,
            "provider_binding_sha256": provider_binding,
            "run_id": source_result.run_id,
            "score_sha256": projection.score_sha256,
            "worst_case_reservation_yuan": inspected.worst_case_cost_yuan,
        }
        confirmation_plan_sha256 = _sha256_json(binding)
        check_ids = [
            "persistent_ledger_integrity_verified",
            "formal_checkpoint_recovered",
            "formal_checkpoint_aead_authenticated",
            "formal_checkpoint_at_unique_node_five",
            "node_four_terminal_result_bound",
            "node_four_deterministic_gate_bound",
            "node_four_checkpoint_commit_bound",
            "node_three_source_chain_bound",
            "requirements_evidence_matches_revalidated",
            "deterministic_score_revalidated",
            "empty_round_one_history_bound",
            "clarification_policy_version_bound",
            "information_gain_threshold_applied",
            "question_budget_applied",
            "deterministic_selection_order_bound",
            "resolved_skipped_duplicate_filter_applied",
            "model_language_only_boundary_bound",
            "deterministic_finalization_boundary_bound",
            "evidence_fragments_excluded_from_cloud",
            "raw_job_description_excluded",
            "raw_resume_text_excluded",
            "chat_and_scoring_context_excluded",
            "prompt_and_output_contract_bound",
            "exact_two_field_context_verified",
            "synthetic_source_refs_verified",
            "provider_consent_privacy_price_bound",
            "payload_hash_and_token_budget_bound",
            "remaining_budget_sufficient",
            "zero_side_effect_read_only_preflight",
            "execution_endpoint_closed",
        ]
        selected_previews = [
            SelectedClarificationGapPreview(
                requirement_id=item.gap.requirement.requirement_id,
                normalized_skill=item.gap.requirement.normalized_skill,
                importance=item.gap.requirement.importance,
                match_status=item.gap.match.status.value,
                estimated_information_gain=(
                    item.estimated_information_gain
                ),
                selection_rank=rank,
                related_evidence_ids=[
                    evidence.evidence_id
                    for evidence in item.gap.related_evidence
                ],
            )
            for rank, item in enumerate(selected, start=1)
        ]
        return SingleCaseQuestionsNodePreflight(
            confirmation_token=confirmation_token,
            confirmation_token_sha256=confirmation_token_sha256,
            confirmation_plan_sha256=confirmation_plan_sha256,
            expires_at=issued_at + timedelta(
                seconds=SINGLE_CASE_QUESTIONS_NODE_TTL_SECONDS
            ),
            run_id=source_result.run_id,
            source_checkpoint_artifact_id=(
                source_snapshot.checkpoint.artifact_id
            ),
            source_checkpoint_state_sha256=(
                source_snapshot.checkpoint.state_sha256
            ),
            source_checkpoint_envelope_sha256=(
                source_snapshot.checkpoint.artifact_envelope_sha256
            ),
            source_score_transaction_id=source_result.transaction_id,
            score_sha256=projection.score_sha256,
            trusted_projection_sha256=(
                projection.trusted_projection_sha256
            ),
            clarification_history_sha256=history_sha256,
            deterministic_selection_sha256=selection_sha256,
            candidate_gap_count=len(candidate_gaps),
            selected_gap_count=len(selected),
            deferred_gap_count=len(deferred),
            below_threshold_gap_count=len(below_threshold),
            selected_gaps=selected_previews,
            deferred_requirement_ids=[
                item.gap.requirement.requirement_id for item in deferred
            ],
            below_threshold_requirement_ids=[
                item.gap.requirement.requirement_id
                for item in below_threshold
            ],
            materialized_gaps=context["gaps"],
            materialized_question_history_index=(
                context["question_history_index"]
            ),
            materialized_output_contract=(
                CLARIFICATION_QUESTIONS_OUTPUT_CONTRACT
            ),
            materialized_payload=inspected.materialized_payload,
            payload_sha256=inspected.payload_sha256,
            output_contract_sha256=output_contract_sha256,
            payload_utf8_bytes=inspected.payload_utf8_bytes,
            estimated_input_tokens=inspected.estimated_input_tokens,
            budgeted_input_tokens=inspected.budgeted_input_tokens,
            plan_sha256=source_snapshot.checkpoint.plan_sha256,
            execution_envelope_sha256=(
                source_snapshot.checkpoint.execution_envelope_sha256
            ),
            component_manifest_sha256=(
                source_snapshot.checkpoint.component_manifest_sha256
            ),
            provider_binding_sha256=(
                source_snapshot.checkpoint.provider_binding_sha256
            ),
            provider_id=snapshot.profile.provider_id,
            endpoint=snapshot.profile.endpoint,
            model_snapshot=snapshot.profile.model_snapshot,
            consent_id=snapshot.consent_id,
            privacy_policy_version=(
                snapshot.profile.privacy_policy_version
            ),
            price_version=snapshot.profile.price_version,
            configuration_version=snapshot.configuration_version,
            worst_case_reservation_yuan=(
                inspected.worst_case_cost_yuan
            ),
            eval_budget_spent_yuan=budget.spent_yuan,
            eval_budget_preexisting_reserved_yuan=budget.reserved_yuan,
            eval_budget_remaining_yuan=remaining,
            checks=[
                SingleCaseQuestionsNodePreflightCheck(check_id=item)
                for item in check_ids
            ],
        )

    @staticmethod
    def _rank_case(case: SyntheticClarificationQuestionCase):
        return ranked_case_gaps(case)

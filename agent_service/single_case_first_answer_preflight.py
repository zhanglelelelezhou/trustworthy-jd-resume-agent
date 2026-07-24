from __future__ import annotations

import hashlib
import json
import secrets
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from typing import Literal

from pydantic import Field, ValidationError

from .domain import BusinessStage, StrictModel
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
from .single_case_questions_node_execution import (
    AcceptedClarificationQuestionsNodeOutput,
    SingleCaseQuestionsNodeRunResult,
)
from .single_case_score_node_execution import (
    SingleCaseScoreNodeRunResult,
    build_initial_score_projection,
)
from .single_case_six_step_preflight import SELECTED_CASE_ID
from .user_evidence_eval import (
    USER_EVIDENCE_EVAL_POLICY_VERSION,
    USER_EVIDENCE_EVAL_TOOL,
    USER_EVIDENCE_FINALIZATION_POLICY_VERSION,
    USER_EVIDENCE_MAX_OUTPUT_TOKENS,
    USER_EVIDENCE_OUTPUT_CONTRACT,
    USER_EVIDENCE_PROMPT_VERSION,
    SyntheticAnswerStatement,
    SyntheticRelatedEvidence,
    SyntheticUserEvidenceCase,
    UserEvidenceGold,
    user_evidence_gateway_context,
)


SINGLE_CASE_FIRST_ANSWER_PREFLIGHT_VERSION = (
    "single-case-first-answer-stop-preflight-v1"
)
SINGLE_CASE_FIRST_ANSWER_CONFIRMATION_VERSION = (
    "single-case-first-answer-submission-confirmation-v1"
)
SINGLE_CASE_FIRST_ANSWER_FIXTURE_VERSION = (
    "single-case-first-answer-agent-synthetic-v1"
)
SINGLE_CASE_FIRST_ANSWER_CASE_ID = (
    "single-case-agent-application-first-answer-v1"
)
SINGLE_CASE_FIRST_ANSWER_SESSION_ID = (
    "m4-5r-single-case-first-answer"
)
SINGLE_CASE_FIRST_ANSWER_TTL_SECONDS = 600


def _sha256_json(value: object) -> str:
    return hashlib.sha256(
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()


def _statement(
    *,
    answer_text: str,
    text: str,
    index: int,
) -> SyntheticAnswerStatement:
    start = answer_text.find(text)
    if start < 0:
        raise RuntimeError("合成回答原子陈述无法定位到固定原文。")
    end = start + len(text)
    return SyntheticAnswerStatement(
        statement_id=f"stmt-first-answer-{index}",
        text=text,
        start=start,
        end=end,
    )


def build_first_answer_case(
    *,
    question: object,
    requirement: object,
    related_evidence: list[object],
    source_checkpoint_state_sha256: str,
) -> SyntheticUserEvidenceCase:
    """Build the fixed, explicitly synthetic answer bound to node five."""

    normalized_skill = question.prompt and requirement.normalized_skill  # type: ignore[attr-defined]
    if normalized_skill != "Agent":
        raise AgentServiceError(
            "single_case_first_answer_skill_changed",
            "固定合成回答只允许绑定当前已认证顺序中的第一个 Agent 问题。",
            409,
        )
    sentence_one = (
        "在固定合成课程项目中，我参与了 Agent 工作流的状态设计和结果验收。"
    )
    sentence_two = (
        "我围绕 Agent 梳理六步节点、运行自动测试并检查每个节点的输出与检查点；"
        "底层代码由 AI 辅助生成，我没有独立实现底层框架。"
    )
    answer_text = sentence_one + sentence_two
    answer_event_id = (
        "answer-first-"
        + hashlib.sha256(
            (
                source_checkpoint_state_sha256
                + question.question_id  # type: ignore[attr-defined]
                + answer_text
            ).encode("utf-8")
        ).hexdigest()[:24]
    )
    statements = [
        _statement(answer_text=answer_text, text=sentence_one, index=1),
        _statement(answer_text=answer_text, text=sentence_two, index=2),
    ]
    return SyntheticUserEvidenceCase(
        case_id=SINGLE_CASE_FIRST_ANSWER_CASE_ID,
        scenario_case_ids=[SELECTED_CASE_ID],
        execution_owner="cloud_model",
        question_id=question.question_id,  # type: ignore[attr-defined]
        question_prompt=question.prompt,  # type: ignore[attr-defined]
        answer_event_id=answer_event_id,
        answer_kind="submitted",
        answer_experience_level="did",
        answer_text=answer_text,
        answer_statements=statements,
        requirement_id=requirement.requirement_id,  # type: ignore[attr-defined]
        normalized_skill=requirement.normalized_skill,  # type: ignore[attr-defined]
        success_conditions=list(requirement.expected_evidence),  # type: ignore[attr-defined]
        related_evidence=[
            SyntheticRelatedEvidence(
                evidence_id=item.evidence_id,  # type: ignore[attr-defined]
                claim=item.claim,  # type: ignore[attr-defined]
            )
            for item in related_evidence[:2]
        ],
        potential_conflicts=[],
        gold=UserEvidenceGold(
            status="supported",
            supported_statement_ids=[
                statement.statement_id for statement in statements
            ],
            unsupported_statement_ids=[],
            conflict_event_ids=[],
            support_scope="direct_experience",
            specificity="sufficient",
            follow_up_recommended=False,
            missing_detail_fields=[],
            high_risk_confirmation_required=False,
        ),
    )


class FirstAnswerStatementPreview(StrictModel):
    statement_id: str = Field(min_length=1)
    text: str = Field(min_length=1)
    start: int = Field(ge=0)
    end: int = Field(gt=0)
    exact_source_span_verified: Literal[True] = True


class SingleCaseFirstAnswerPreflightCheck(StrictModel):
    check_id: str = Field(min_length=1)
    status: Literal["pass"] = "pass"


class SingleCaseFirstAnswerPreflight(StrictModel):
    preview_version: Literal[SINGLE_CASE_FIRST_ANSWER_PREFLIGHT_VERSION] = (
        SINGLE_CASE_FIRST_ANSWER_PREFLIGHT_VERSION
    )
    confirmation_version: Literal[
        SINGLE_CASE_FIRST_ANSWER_CONFIRMATION_VERSION
    ] = SINGLE_CASE_FIRST_ANSWER_CONFIRMATION_VERSION
    fixture_version: Literal[SINGLE_CASE_FIRST_ANSWER_FIXTURE_VERSION] = (
        SINGLE_CASE_FIRST_ANSWER_FIXTURE_VERSION
    )
    confirmation_token: str = Field(pattern=r"^[0-9a-f]{64}$")
    confirmation_token_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    confirmation_plan_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    confirmation_token_ttl_seconds: Literal[600] = (
        SINGLE_CASE_FIRST_ANSWER_TTL_SECONDS
    )
    expires_at: datetime
    run_id: str = Field(min_length=1, max_length=200)
    case_id: Literal[SELECTED_CASE_ID] = SELECTED_CASE_ID
    calibration_case_id: Literal[SINGLE_CASE_FIRST_ANSWER_CASE_ID] = (
        SINGLE_CASE_FIRST_ANSWER_CASE_ID
    )
    node_key: Literal["validate_round_1_answer_1"] = (
        "validate_round_1_answer_1"
    )
    node_order: Literal[6] = 6
    tool: Literal["validate_user_evidence"] = USER_EVIDENCE_EVAL_TOOL
    node_owner: Literal["cloud_model"] = "cloud_model"
    prompt_contract_version: Literal[USER_EVIDENCE_PROMPT_VERSION] = (
        USER_EVIDENCE_PROMPT_VERSION
    )
    eval_policy_version: Literal[USER_EVIDENCE_EVAL_POLICY_VERSION] = (
        USER_EVIDENCE_EVAL_POLICY_VERSION
    )
    finalization_policy_version: Literal[
        USER_EVIDENCE_FINALIZATION_POLICY_VERSION
    ] = USER_EVIDENCE_FINALIZATION_POLICY_VERSION
    source_checkpoint_artifact_id: str = Field(min_length=36, max_length=36)
    source_checkpoint_state_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    source_checkpoint_envelope_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    source_questions_transaction_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    question_set_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    first_question_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    first_question_id: str = Field(min_length=1)
    first_question_requirement_id: str = Field(min_length=1)
    first_question_skill: Literal["Agent"] = "Agent"
    first_question_prompt: str = Field(min_length=1)
    first_question_truthfulness_reminder: str = Field(min_length=1)
    first_question_selection_rank: Literal[1] = 1
    answer_event_id: str = Field(min_length=1)
    answer_experience_level: Literal["did"] = "did"
    synthetic_answer_text: str = Field(min_length=1)
    synthetic_answer_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    answer_statements: list[FirstAnswerStatementPreview] = Field(
        min_length=2,
        max_length=2,
    )
    synthetic_answer_not_user_claim: Literal[True] = True
    human_submission_required: Literal[True] = True
    materialized_question: str = Field(min_length=1)
    materialized_answer: str = Field(min_length=1)
    materialized_requirements: str = Field(min_length=1)
    materialized_evidence: str = Field(min_length=1)
    materialized_conflicts: str = Field(min_length=1)
    materialized_output_contract: str = Field(min_length=1)
    materialized_payload: str = Field(min_length=1)
    payload_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    output_contract_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    payload_utf8_bytes: int = Field(gt=0)
    estimated_input_tokens: int = Field(gt=0)
    budgeted_input_tokens: int = Field(gt=0)
    maximum_output_tokens: Literal[2048] = USER_EVIDENCE_MAX_OUTPUT_TOKENS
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
    check_count: Literal[32] = 32
    passed_check_count: Literal[32] = 32
    checks: list[SingleCaseFirstAnswerPreflightCheck] = Field(
        min_length=32,
        max_length=32,
    )
    exact_checkpoint_bound: Literal[True] = True
    first_question_bound: Literal[True] = True
    answer_source_spans_verified: Literal[True] = True
    current_question_only: Literal[True] = True
    other_questions_included: Literal[False] = False
    raw_job_description_included: Literal[False] = False
    raw_resume_text_included: Literal[False] = False
    chat_history_included: Literal[False] = False
    scoring_context_included: Literal[False] = False
    locked_set_included: Literal[False] = False
    real_material_included: Literal[False] = False
    raw_confirmation_token_persisted: Literal[False] = False
    answer_event_persisted: Literal[False] = False
    request_audit_written: Literal[False] = False
    budget_reservation_created: Literal[False] = False
    network_called: Literal[False] = False
    model_called: Literal[False] = False
    actual_cost_yuan: Literal[0] = 0
    answer_submission_endpoint_available: Literal[False] = False
    node_execution_endpoint_available: Literal[False] = False


class SingleCaseFirstAnswerPreflightService:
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
        source_result: SingleCaseQuestionsNodeRunResult,
        score_source_result: SingleCaseScoreNodeRunResult,
        match_source_result: SingleCaseMatchNodeRunResult,
        runtime: SingleCaseCheckpointHandoffService,
        now: datetime | None = None,
    ) -> SingleCaseFirstAnswerPreflight:
        if not runtime.ledger.persistent or not runtime.ledger.verify_integrity():
            raise AgentServiceError(
                "single_case_first_answer_ledger_unavailable",
                "第 1 个回答停靠点需要完整性通过的持久账本。",
                409,
            )
        if (
            source_result.status != "completed"
            or source_result.eval_gate != "pass"
            or not source_result.formal_eval_checkpoint_committed
            or source_result.checkpoint_after_artifact_id is None
            or source_result.question_set_sha256 is None
        ):
            raise AgentServiceError(
                "single_case_first_answer_source_invalid",
                "回答停靠点需要已通过 Eval 并提交检查点的第 5 节点结果。",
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
                "questions_round_1",
            ]
            or source_snapshot.next_node_keys
            != ["validate_round_1_answer_1"]
            or source_snapshot.checkpoint.artifact_id
            != source_result.checkpoint_after_artifact_id
        ):
            raise AgentServiceError(
                "single_case_first_answer_checkpoint_not_at_stop",
                "正式检查点没有停在唯一的第 1 个回答停靠点。",
                409,
            )
        node = runtime.executor.nodes_by_key.get("validate_round_1_answer_1")
        if (
            node is None
            or node.order != 6
            or node.tool != USER_EVIDENCE_EVAL_TOOL
            or node.owner != "cloud_model"
            or node.maximum_output_tokens != USER_EVIDENCE_MAX_OUTPUT_TOKENS
        ):
            raise AgentServiceError(
                "single_case_first_answer_graph_binding_invalid",
                "六步图中的第 6 节点合同与已认证用户证据工具不一致。",
                409,
            )
        provider_binding = self.provider_binding_resolver()
        if provider_binding != source_snapshot.checkpoint.provider_binding_sha256:
            raise AgentServiceError(
                "single_case_first_answer_provider_binding_changed",
                "当前 Provider 与第 5 节点检查点绑定不一致。",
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
                score_source_result.source_checkpoint_artifact_id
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
                "single_case_first_answer_checkpoint_authentication_failed",
                "第 2 至第 5 节点来源检查点未全部通过认证解密。",
                409,
            ) from exc

        question_objects = [
            item
            for item in source_state.state_objects
            if item.object_type == "accepted_clarification_questions_output"
        ]
        if len(question_objects) != 1:
            raise AgentServiceError(
                "single_case_first_answer_question_object_missing",
                "第 5 节点检查点必须且只能包含一个已接受问题集。",
                409,
            )
        try:
            accepted = AcceptedClarificationQuestionsNodeOutput.model_validate_json(
                question_objects[0].synthetic_value
            )
        except (ValidationError, ValueError) as exc:
            raise AgentServiceError(
                "single_case_first_answer_question_contract_invalid",
                "加密检查点中的问题集不符合当前合同。",
                409,
            ) from exc
        question_set_sha256 = _sha256_json(
            accepted.question_set.model_dump(mode="json")
        )
        if (
            accepted.question_set_sha256 != question_set_sha256
            or source_result.question_set_sha256 != question_set_sha256
            or accepted.question_set.round_number != 1
            or len(accepted.question_set.questions) != 3
        ):
            raise AgentServiceError(
                "single_case_first_answer_question_binding_changed",
                "问题集哈希、轮次或固定三问题预算已发生变化。",
                409,
            )
        first_questions = [
            question
            for question in accepted.question_set.questions
            if question.selection_rank == 1
        ]
        if len(first_questions) != 1:
            raise AgentServiceError(
                "single_case_first_answer_rank_not_unique",
                "问题集必须且只能有一个排序为 1 的问题。",
                409,
            )
        first_question = first_questions[0]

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
        if (
            score_source_result.score_sha256 != projection.score_sha256
            or score_source_result.checkpoint_after_artifact_id
            != source_result.source_checkpoint_artifact_id
        ):
            raise AgentServiceError(
                "single_case_first_answer_score_chain_changed",
                "第 3 至第 5 节点来源链或确定性评分绑定已变化。",
                409,
            )
        requirements = [
            item
            for item in projection.requirements.requirements
            if item.requirement_id == first_question.requirement_id
        ]
        if len(requirements) != 1:
            raise AgentServiceError(
                "single_case_first_answer_requirement_missing",
                "第 1 个问题无法唯一映射到已认证要求。",
                409,
            )
        requirement = requirements[0]
        related_by_id = {
            item.evidence_id: item
            for item in projection.evidence.evidences
        }
        related_evidence = [
            related_by_id[evidence_id]
            for evidence_id in first_question.related_evidence_ids
            if evidence_id in related_by_id
        ][:2]
        case = build_first_answer_case(
            question=first_question,
            requirement=requirement,
            related_evidence=related_evidence,
            source_checkpoint_state_sha256=source_receipt.state_sha256,
        )
        context = user_evidence_gateway_context(case)
        snapshot = self.snapshot_resolver()
        source_refs = [
            f"synthetic-eval:{case.case_id}",
            f"checkpoint:{source_snapshot.checkpoint.artifact_id}",
            f"question:{first_question.question_id}",
            f"answer-event:{case.answer_event_id}",
        ]
        gateway_request = GatewayCallRequest(
            call_id="m4-5r-read-only-first-answer-preflight",
            session_id=SINGLE_CASE_FIRST_ANSWER_SESSION_ID,
            tool=USER_EVIDENCE_EVAL_TOOL,
            stage=BusinessStage.CLARIFICATION,
            input_state_version=snapshot.configuration_version,
            provider_id=snapshot.profile.provider_id,
            endpoint=snapshot.profile.endpoint,
            model_snapshot=snapshot.profile.model_snapshot,
            purpose="model_eval_runner",
            fields=[
                OutboundField(
                    name="question",
                    value=context["question"],
                    data_class=PrivacyDataClass.DERIVED_METADATA,
                    source_refs=source_refs,
                    media_type="application/json",
                ),
                OutboundField(
                    name="answer",
                    value=context["answer"],
                    data_class=PrivacyDataClass.JOB_SENSITIVE,
                    source_refs=source_refs,
                    media_type="application/json",
                ),
                OutboundField(
                    name="requirements",
                    value=context["requirements"],
                    data_class=PrivacyDataClass.DERIVED_METADATA,
                    source_refs=source_refs,
                    media_type="application/json",
                ),
                OutboundField(
                    name="evidence",
                    value=context["evidence"],
                    data_class=PrivacyDataClass.JOB_SENSITIVE,
                    source_refs=source_refs,
                    media_type="application/json",
                ),
                OutboundField(
                    name="conflicts",
                    value=context["conflicts"],
                    data_class=PrivacyDataClass.DERIVED_METADATA,
                    source_refs=source_refs,
                    media_type="application/json",
                ),
            ],
            output_contract=USER_EVIDENCE_OUTPUT_CONTRACT,
            max_output_tokens=USER_EVIDENCE_MAX_OUTPUT_TOKENS,
            consent_id=snapshot.consent_id,
            execution_kind=ModelExecutionKind.MODEL_EVAL,
            budget_account_ids=[self.budget_account_id],
            synthetic_material=True,
        )
        inspected = inspect_outbound_request_read_only(
            request=gateway_request,
            policy=snapshot.profile.gateway_policy(),
            consent=self.consent_registry.get(snapshot.consent_id),
            current_state_version=snapshot.configuration_version,
        )
        if inspected.field_names != [
            "answer",
            "conflicts",
            "evidence",
            "question",
            "requirements",
        ]:
            raise AgentServiceError(
                "single_case_first_answer_context_scope_changed",
                "第 6 节点不再是已认证的五字段最小 Context。",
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
                "第 6 节点费用上限超过当前 Eval 剩余预算。",
                409,
            )

        confirmation_token = secrets.token_hex(32)
        confirmation_token_sha256 = hashlib.sha256(
            confirmation_token.encode("ascii")
        ).hexdigest()
        synthetic_answer_sha256 = hashlib.sha256(
            case.answer_text.encode("utf-8")
        ).hexdigest()
        first_question_sha256 = _sha256_json(
            first_question.model_dump(mode="json")
        )
        binding = {
            "answer_event_id": case.answer_event_id,
            "answer_sha256": synthetic_answer_sha256,
            "checkpoint_artifact_id": source_snapshot.checkpoint.artifact_id,
            "checkpoint_state_sha256": source_snapshot.checkpoint.state_sha256,
            "confirmation_token_sha256": confirmation_token_sha256,
            "consent_id": snapshot.consent_id,
            "first_question_sha256": first_question_sha256,
            "payload_sha256": inspected.payload_sha256,
            "provider_binding_sha256": provider_binding,
            "question_set_sha256": question_set_sha256,
            "worst_case_reservation_yuan": inspected.worst_case_cost_yuan,
        }
        check_ids = [
            "persistent_ledger_integrity_verified",
            "node_five_terminal_result_bound",
            "node_five_eval_gate_bound",
            "node_five_checkpoint_commit_bound",
            "formal_checkpoint_recovered",
            "formal_checkpoint_aead_authenticated",
            "formal_checkpoint_at_first_answer_stop",
            "node_six_graph_contract_bound",
            "provider_binding_unchanged",
            "node_three_to_five_source_chain_bound",
            "trusted_requirements_evidence_revalidated",
            "question_object_unique",
            "question_output_contract_revalidated",
            "question_set_hash_bound",
            "question_set_round_and_budget_bound",
            "first_selection_rank_unique",
            "first_question_requirement_bound",
            "first_question_skill_agent_bound",
            "synthetic_answer_fixture_version_bound",
            "synthetic_answer_explicitly_not_user_claim",
            "answer_event_bound_to_question_and_checkpoint",
            "answer_atomic_source_spans_verified",
            "current_question_only_context",
            "other_questions_and_full_history_excluded",
            "raw_material_chat_score_locked_set_excluded",
            "exact_five_field_context_verified",
            "prompt_and_output_contract_bound",
            "provider_consent_privacy_price_bound",
            "payload_hash_and_token_budget_bound",
            "remaining_budget_sufficient",
            "zero_side_effect_read_only_stop",
            "submission_and_execution_endpoints_closed",
        ]
        issued_at = now or datetime.now(timezone.utc)
        return SingleCaseFirstAnswerPreflight(
            confirmation_token=confirmation_token,
            confirmation_token_sha256=confirmation_token_sha256,
            confirmation_plan_sha256=_sha256_json(binding),
            expires_at=issued_at + timedelta(
                seconds=SINGLE_CASE_FIRST_ANSWER_TTL_SECONDS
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
            source_questions_transaction_id=source_result.transaction_id,
            question_set_sha256=question_set_sha256,
            first_question_sha256=first_question_sha256,
            first_question_id=first_question.question_id,
            first_question_requirement_id=first_question.requirement_id,
            first_question_prompt=first_question.prompt,
            first_question_truthfulness_reminder=(
                first_question.truthfulness_reminder
            ),
            answer_event_id=case.answer_event_id,
            synthetic_answer_text=case.answer_text,
            synthetic_answer_sha256=synthetic_answer_sha256,
            answer_statements=[
                FirstAnswerStatementPreview(
                    **statement.model_dump(mode="json")
                )
                for statement in case.answer_statements
            ],
            materialized_question=context["question"],
            materialized_answer=context["answer"],
            materialized_requirements=context["requirements"],
            materialized_evidence=context["evidence"],
            materialized_conflicts=context["conflicts"],
            materialized_output_contract=USER_EVIDENCE_OUTPUT_CONTRACT,
            materialized_payload=inspected.materialized_payload,
            payload_sha256=inspected.payload_sha256,
            output_contract_sha256=hashlib.sha256(
                USER_EVIDENCE_OUTPUT_CONTRACT.encode("utf-8")
            ).hexdigest(),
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
            worst_case_reservation_yuan=inspected.worst_case_cost_yuan,
            eval_budget_spent_yuan=budget.spent_yuan,
            eval_budget_preexisting_reserved_yuan=budget.reserved_yuan,
            eval_budget_remaining_yuan=remaining,
            checks=[
                SingleCaseFirstAnswerPreflightCheck(check_id=item)
                for item in check_ids
            ],
        )

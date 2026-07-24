from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class BusinessStage(str, Enum):
    MATERIALS = "materials"
    REQUIREMENTS = "requirements"
    EVIDENCE = "evidence"
    INITIAL_MATCH = "initial_match"
    CLARIFICATION = "clarification"
    OPTIMIZATION_PLAN = "optimization_plan"
    RESUME_GENERATION = "resume_generation"
    REVIEW = "review"
    FINAL_OUTPUT = "final_output"


class RunStatus(str, Enum):
    READY = "ready"
    RUNNING = "running"
    WAITING_USER = "waiting_user"
    RETRY_PENDING = "retry_pending"
    PAUSED = "paused"
    BLOCKED = "blocked"
    COMPLETED = "completed"
    ABANDONED = "abandoned"


class TraceStatus(str, Enum):
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    WAITING_USER = "waiting_user"
    INFO = "info"


class RequirementType(str, Enum):
    CORE = "core"
    BONUS = "bonus"


class MatchStatus(str, Enum):
    SATISFIED = "satisfied"
    PARTIAL = "partial"
    CLUE = "clue"
    NO_EVIDENCE = "no_evidence"
    CANNOT_DETERMINE = "cannot_determine"
    NOT_EVALUATED = "not_evaluated"


class MatchScoreStage(str, Enum):
    INITIAL = "initial"
    CLARIFIED = "clarified"


class ScoreEvidenceClass(str, Enum):
    MATERIAL_EXPLICIT = "material_explicit"
    USER_SPECIFIC = "user_specific"
    USER_AMBIGUOUS = "user_ambiguous"
    LEARNED_ONLY = "learned_only"
    NONE_OR_UNUSABLE = "none_or_unusable"


class CoverageScoreComponent(str, Enum):
    CORE_COVERAGE = "core_coverage"
    WEIGHTED_VISIBILITY = "weighted_visibility"
    SPECIFICITY_DENSITY = "specificity_density"
    TRUTHFULNESS_TRACEABILITY = "truthfulness_traceability"


class ExperienceLevel(str, Enum):
    DID = "did"
    DID_SIMILAR = "did_similar"
    LEARNED_ONLY = "learned_only"
    NEVER_DID = "never_did"


class AnswerEventKind(str, Enum):
    SUBMITTED = "submitted"
    CORRECTED = "corrected"
    WITHDRAWN = "withdrawn"


class ClarificationDispositionKind(str, Enum):
    SKIPPED = "skipped"
    REOPENED = "reopened"
    ANSWERED = "answered"


class EvidenceValidationStatus(str, Enum):
    SUPPORTED = "supported"
    PARTIALLY_SUPPORTED = "partially_supported"
    UNSUPPORTED = "unsupported"
    CONFLICT = "conflict"
    WITHDRAWN = "withdrawn"


class ClarificationResolution(str, Enum):
    RESOLVED = "resolved"
    PARTIALLY_RESOLVED = "partially_resolved"
    UNRESOLVED = "unresolved"
    CONFLICT = "conflict"


class OptimizationChangeType(str, Enum):
    REORDER = "reorder"
    REWRITE = "rewrite"
    EXPAND = "expand"
    COMPRESS = "compress"
    REMOVE = "remove"
    GAP_ACTION = "gap_action"


class TruthfulnessRisk(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class ConfirmationMode(str, Enum):
    BATCH_ELIGIBLE = "batch_eligible"
    ITEM_REQUIRED = "item_required"


class OptimizationDecisionKind(str, Enum):
    ACCEPTED = "accepted"
    ACCEPTED_WITH_EDIT = "accepted_with_edit"
    KEEP_ORIGINAL = "keep_original"
    REJECTED = "rejected"
    PENDING = "pending"
    FACT_INACCURATE = "fact_inaccurate"
    SUPPLEMENT_EVIDENCE = "supplement_evidence"


class FactSourceType(str, Enum):
    RESUME_MATERIAL = "resume_material"
    RESUME_EVIDENCE = "resume_evidence"
    USER_ANSWER = "user_answer"


class TruthfulnessStatus(str, Enum):
    MATERIAL_SUPPORTED = "material_supported"
    USER_CONFIRMED = "user_confirmed"
    PARTIALLY_SUPPORTED = "partially_supported"


class FactualSupport(str, Enum):
    FULL = "full"
    PARTIAL = "partial"


class ArticulationReadiness(str, Enum):
    CLEAR = "clear"
    COACHING_NEEDED = "coaching_needed"


class DefensibilityStatus(str, Enum):
    READY = "ready"
    COACHING_NEEDED = "coaching_needed"


class ResumeDraftStatus(str, Enum):
    WORKING_DRAFT = "working_draft"


class PdfExportMode(str, Enum):
    FORMAL = "formal"
    UNREVIEWED = "unreviewed"


class ReviewSeverity(str, Enum):
    BLOCKER = "blocker"
    MAJOR = "major"
    MINOR = "minor"
    SUGGESTION = "suggestion"


class ReviewRubric(str, Enum):
    TRUTHFULNESS_SOURCE = "truthfulness_source"
    DEFENSIBILITY = "defensibility"
    REQUIREMENT_COVERAGE = "requirement_coverage"
    EVIDENCE_DENSITY = "evidence_density"
    CLARITY = "clarity"
    STRUCTURE_READABILITY = "structure_readability"


class ReviewToolPhase(str, Enum):
    REVIEW = "review"
    DEFENSE_PACK = "defense_pack"


class SecurityRiskLevel(str, Enum):
    LEVEL_1 = "level_1"
    LEVEL_2 = "level_2"
    LEVEL_3 = "level_3"


class SecurityEventResolution(str, Enum):
    CONTAINED = "contained"
    BLOCKED = "blocked"
    NEEDS_USER_ACTION = "needs_user_action"
    RESOLVED = "resolved"


class SourceRef(StrictModel):
    material_id: Literal["job_description", "resume_text"]
    start: int = Field(ge=0)
    end: int = Field(gt=0)
    text: str = Field(min_length=1)
    locator: str = Field(min_length=1)


class MaterialBundle(StrictModel):
    version: int = Field(ge=1)
    job_description: str = Field(min_length=20, max_length=20_000)
    resume_text: str = Field(min_length=20, max_length=20_000)
    synthetic: bool


class Requirement(StrictModel):
    requirement_id: str
    group_id: str
    source_refs: list[SourceRef] = Field(min_length=1)
    normalized_skill: str = Field(min_length=1)
    category: str = Field(min_length=1)
    importance: int = Field(ge=1, le=5)
    is_mandatory: bool
    requirement_type: RequirementType
    reason: str = Field(min_length=1)
    expected_evidence: list[str] = Field(min_length=1)


class RequirementSet(StrictModel):
    version: int = Field(ge=1)
    requirements: list[Requirement] = Field(min_length=1, max_length=15)
    warnings: list[str] = Field(default_factory=list)
    confirmed: bool = False


class Evidence(StrictModel):
    evidence_id: str
    source_ref: SourceRef
    claim: str = Field(min_length=1)
    normalized_skill: str = Field(min_length=1)
    validation_status: Literal["supported"] = "supported"
    needs_clarification: bool = False


class EvidenceSet(StrictModel):
    version: int = Field(ge=1)
    evidences: list[Evidence]
    warnings: list[str] = Field(default_factory=list)


class RequirementMatch(StrictModel):
    match_id: str
    requirement_id: str
    primary_evidence_id: str | None
    supporting_evidence_ids: list[str] = Field(default_factory=list)
    status: MatchStatus
    reason: str
    missing_evidence: list[str] = Field(default_factory=list)
    needs_clarification: bool
    duplicate_discount: float = Field(ge=0, le=1)


class MatchSet(StrictModel):
    version: int = Field(ge=1)
    requirement_version: int
    evidence_version: int
    clarification_version: int | None = Field(default=None, ge=1)
    matches: list[RequirementMatch]


class ScoreContribution(StrictModel):
    requirement_id: str
    status: MatchStatus
    base_score: float = Field(ge=0, le=100)
    importance: int = Field(ge=1, le=5)
    evidence_class: ScoreEvidenceClass = ScoreEvidenceClass.MATERIAL_EXPLICIT
    evidence_coefficient: float = Field(default=1.0, ge=0, le=1)
    duplicate_discount: float = Field(ge=0, le=1)
    denominator_disposition: Literal["known", "uncertain"] = "known"
    weighted_points: float = Field(ge=0)


class MatchScore(StrictModel):
    policy_version: str
    score_stage: MatchScoreStage = MatchScoreStage.INITIAL
    match_version: int
    requirement_version: int
    evidence_version: int
    clarification_version: int | None = Field(default=None, ge=1)
    value: float | None = Field(default=None, ge=0, le=100)
    evaluation_coverage: float = Field(ge=0, le=1)
    uncertainty_lower: float = Field(ge=0, le=100)
    uncertainty_upper: float = Field(ge=0, le=100)
    known_weight: int = Field(default=0, ge=0)
    unknown_weight: int = Field(default=0, ge=0)
    total_weight: int = Field(default=0, ge=0)
    single_value_allowed: bool = True
    contributions: list[ScoreContribution]
    warnings: list[str] = Field(default_factory=list)
    explanation: str


class ClarificationHistoryIndex(StrictModel):
    asked_question_ids: list[str] = Field(default_factory=list)
    asked_requirement_ids: list[str] = Field(default_factory=list)
    followed_up_question_ids: list[str] = Field(default_factory=list)
    resolved_requirement_ids: list[str] = Field(default_factory=list)
    skipped_requirement_ids: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_unique_history_ids(self) -> "ClarificationHistoryIndex":
        for values in (
            self.asked_question_ids,
            self.asked_requirement_ids,
            self.followed_up_question_ids,
            self.resolved_requirement_ids,
            self.skipped_requirement_ids,
        ):
            if len(values) != len(set(values)):
                raise ValueError("澄清历史索引中的标识不能重复。")
        if set(self.resolved_requirement_ids) & set(self.skipped_requirement_ids):
            raise ValueError("同一要求不能同时标记为已解决和已跳过。")
        return self


class ClarificationQuestion(StrictModel):
    question_id: str = Field(min_length=1)
    round_number: int = Field(ge=1, le=2)
    requirement_id: str = Field(min_length=1)
    related_evidence_ids: list[str] = Field(default_factory=list)
    purpose: str = Field(min_length=1)
    why_asked: str = Field(min_length=1)
    plain_language_explanation: str = Field(min_length=1)
    prompt: str = Field(min_length=1)
    dynamic_memory_prompts: list[str] = Field(default_factory=list)
    generic_examples: list[str] = Field(default_factory=list)
    answer_fields: list[str] = Field(min_length=1)
    truthfulness_reminder: str = Field(min_length=1)
    follow_up_of_question_id: str | None = None
    estimated_information_gain: float = Field(default=1.0, ge=0, le=1)
    selection_rank: int = Field(default=1, ge=1, le=3)


class ClarificationQuestionSet(StrictModel):
    version: int = Field(ge=1)
    round_number: int = Field(ge=1, le=2)
    match_version: int = Field(ge=1)
    policy_version: str = Field(min_length=1)
    questions: list[ClarificationQuestion] = Field(max_length=3)
    zero_question_reason: str | None = None
    question_budget: int = Field(default=3, ge=0, le=3)
    minimum_information_gain: float = Field(default=0.0, ge=0, le=1)
    candidate_gap_count: int = Field(default=0, ge=0)
    selected_information_gain_total: float = Field(default=0.0, ge=0, le=3)
    deferred_requirement_ids: list[str] = Field(default_factory=list)
    below_threshold_requirement_ids: list[str] = Field(default_factory=list)
    history_index_sha256: str = Field(
        default="0" * 64,
        pattern=r"^[0-9a-f]{64}$",
    )
    stopping_suggestion: str = Field(
        default="回答后重新匹配；没有足够信息增益时停止继续追问。",
        min_length=1,
    )

    @model_validator(mode="after")
    def validate_round_and_empty_reason(self) -> "ClarificationQuestionSet":
        if not self.questions and not self.zero_question_reason:
            raise ValueError("零问题澄清轮次必须记录停止原因。")
        if self.questions and self.zero_question_reason:
            raise ValueError("存在澄清问题时不能同时标记零问题完成。")
        if any(question.round_number != self.round_number for question in self.questions):
            raise ValueError("澄清问题轮次必须与问题集合轮次一致。")
        if len(self.questions) > self.question_budget:
            raise ValueError("澄清问题数量不能超过本轮固定预算。")
        identifiers = [question.question_id for question in self.questions]
        if len(identifiers) != len(set(identifiers)):
            raise ValueError("同一澄清问题集合存在重复标识。")
        return self


class ClarificationAnswerDetails(StrictModel):
    task: str | None = None
    actions: str | None = None
    tools_or_methods: str | None = None
    challenge: str | None = None
    result: str | None = None
    decisions: str | None = None
    collaboration_boundaries: str | None = None


class ClarificationAnswerEvent(StrictModel):
    event_id: str = Field(min_length=1)
    question_id: str = Field(min_length=1)
    kind: AnswerEventKind
    revision_of_event_id: str | None = None
    experience_level: ExperienceLevel | None = None
    raw_text: str = Field(min_length=1)
    details: ClarificationAnswerDetails | None = None
    created_at: datetime

    @model_validator(mode="after")
    def validate_revision_semantics(self) -> "ClarificationAnswerEvent":
        if self.kind == AnswerEventKind.SUBMITTED:
            if self.revision_of_event_id is not None:
                raise ValueError("首次回答不能修订其他回答事件。")
            if self.experience_level is None:
                raise ValueError("首次回答必须选择经历程度。")
        else:
            if self.revision_of_event_id is None:
                raise ValueError("纠正或撤回答案必须引用被替代的回答事件。")
            if self.kind == AnswerEventKind.CORRECTED and self.experience_level is None:
                raise ValueError("纠正后的回答必须重新选择经历程度。")
        return self


class ClarificationDispositionEvent(StrictModel):
    event_id: str = Field(min_length=1)
    question_id: str = Field(min_length=1)
    requirement_id: str = Field(min_length=1)
    kind: ClarificationDispositionKind
    actor: Literal["user"] = "user"
    created_at: datetime


class AnswerSourceRef(StrictModel):
    source_type: Literal["user_answer"] = "user_answer"
    answer_event_id: str = Field(min_length=1)
    start: int = Field(ge=0)
    end: int = Field(gt=0)
    text: str = Field(min_length=1)
    locator: str = Field(min_length=1)


class ValidatedUserClaim(StrictModel):
    claim_id: str = Field(min_length=1)
    requirement_id: str = Field(min_length=1)
    text: str = Field(min_length=1)
    source_ref: AnswerSourceRef
    support_scope: str = Field(min_length=1)
    high_risk: bool = False
    user_confirmation_required: bool = False

    @model_validator(mode="after")
    def validate_high_risk_confirmation(self) -> "ValidatedUserClaim":
        if self.high_risk and not self.user_confirmation_required:
            raise ValueError("高风险用户 claim 必须进入用户确认边界。")
        return self


class UserEvidenceValidation(StrictModel):
    validation_id: str = Field(min_length=1)
    question_id: str = Field(min_length=1)
    answer_event_id: str = Field(min_length=1)
    requirement_id: str = Field(min_length=1)
    status: EvidenceValidationStatus
    supported_claims: list[ValidatedUserClaim] = Field(default_factory=list)
    unsupported_claims: list[str] = Field(default_factory=list)
    conflict_with_event_ids: list[str] = Field(default_factory=list)
    specificity_notes: str = Field(min_length=1)
    follow_up_recommended: bool = False
    follow_up_reason: str | None = None
    created_at: datetime

    @model_validator(mode="after")
    def validate_status_semantics(self) -> "UserEvidenceValidation":
        if self.status == EvidenceValidationStatus.CONFLICT and not self.conflict_with_event_ids:
            raise ValueError("冲突验证结果必须引用发生冲突的回答事件。")
        if self.status in {EvidenceValidationStatus.UNSUPPORTED, EvidenceValidationStatus.WITHDRAWN}:
            if self.supported_claims:
                raise ValueError("不支持或已撤回的回答不能产生可用 claim。")
        if self.follow_up_recommended and not self.follow_up_reason:
            raise ValueError("建议追问时必须记录追问原因。")
        return self


class ClarificationRoundSummary(StrictModel):
    round_number: int = Field(ge=1, le=2)
    question_set_version: int = Field(ge=1)
    referenced_answer_event_ids: list[str] = Field(default_factory=list)
    referenced_validation_ids: list[str] = Field(default_factory=list)
    resolved_question_ids: list[str] = Field(default_factory=list)
    partially_resolved_question_ids: list[str] = Field(default_factory=list)
    unresolved_question_ids: list[str] = Field(default_factory=list)
    conflict_question_ids: list[str] = Field(default_factory=list)
    skipped_question_ids: list[str] = Field(default_factory=list)
    zero_question_reason: str | None = None

    @model_validator(mode="after")
    def validate_resolution_buckets(self) -> "ClarificationRoundSummary":
        buckets = (
            self.resolved_question_ids,
            self.partially_resolved_question_ids,
            self.unresolved_question_ids,
            self.conflict_question_ids,
            self.skipped_question_ids,
        )
        flattened = [question_id for bucket in buckets for question_id in bucket]
        if len(flattened) != len(set(flattened)):
            raise ValueError("同一问题不能同时属于多个澄清结论。")
        if not flattened and not self.zero_question_reason:
            raise ValueError("无问题结论的轮次摘要必须记录原因。")
        return self


class ClarificationLedger(StrictModel):
    version: int = Field(ge=1)
    question_sets: list[ClarificationQuestionSet] = Field(default_factory=list, max_length=2)
    answer_events: list[ClarificationAnswerEvent] = Field(default_factory=list)
    disposition_events: list[ClarificationDispositionEvent] = Field(
        default_factory=list
    )
    validations: list[UserEvidenceValidation] = Field(default_factory=list)
    round_summaries: list[ClarificationRoundSummary] = Field(default_factory=list, max_length=2)
    completed: bool = False
    stop_reason: str | None = None

    @model_validator(mode="after")
    def validate_references_and_append_only_history(self) -> "ClarificationLedger":
        if self.completed != bool(self.stop_reason):
            raise ValueError("澄清完成标志与停止原因必须同时存在或同时不存在。")
        rounds = [question_set.round_number for question_set in self.question_sets]
        if len(rounds) != len(set(rounds)):
            raise ValueError("每个澄清轮次只能存在一个当前问题集合。")

        question_items = [
            question
            for question_set in self.question_sets
            for question in question_set.questions
        ]
        questions = {
            question.question_id: question
            for question in question_items
        }
        if len(question_items) != len(questions):
            raise ValueError("澄清问题标识在不同轮次之间不能重复。")
        for question in questions.values():
            parent_id = question.follow_up_of_question_id
            if parent_id is not None:
                parent = questions.get(parent_id)
                if parent is None or parent.requirement_id != question.requirement_id:
                    raise ValueError("追问必须引用同一岗位要求下的已有问题。")
        follow_up_parents = [
            question.follow_up_of_question_id
            for question in questions.values()
            if question.follow_up_of_question_id is not None
        ]
        if len(follow_up_parents) != len(set(follow_up_parents)):
            raise ValueError("同一问题最多允许一次追问。")

        events: dict[str, ClarificationAnswerEvent] = {}
        for event in self.answer_events:
            if event.event_id in events:
                raise ValueError("回答事件标识不能重复。")
            if event.question_id not in questions:
                raise ValueError("回答事件引用了未知澄清问题。")
            if event.revision_of_event_id is not None:
                revised = events.get(event.revision_of_event_id)
                if revised is None or revised.question_id != event.question_id:
                    raise ValueError("纠正或撤回必须引用同一问题下的更早回答事件。")
            events[event.event_id] = event

        disposition_event_ids: set[str] = set()
        latest_dispositions: dict[str, ClarificationDispositionKind] = {}
        for event in self.disposition_events:
            if event.event_id in disposition_event_ids:
                raise ValueError("澄清处置事件标识不能重复。")
            disposition_event_ids.add(event.event_id)
            question = questions.get(event.question_id)
            if question is None or question.requirement_id != event.requirement_id:
                raise ValueError("澄清处置事件必须引用匹配的已有问题和岗位要求。")
            previous = latest_dispositions.get(event.question_id)
            if event.kind == ClarificationDispositionKind.SKIPPED:
                if previous not in {None, ClarificationDispositionKind.REOPENED}:
                    raise ValueError("只有未处置或已重新打开的问题才能被跳过。")
            elif event.kind == ClarificationDispositionKind.REOPENED:
                if previous != ClarificationDispositionKind.SKIPPED:
                    raise ValueError("只有已跳过的问题才能被重新打开。")
            elif previous != ClarificationDispositionKind.REOPENED:
                raise ValueError("只有重新打开的问题才能记录补答完成。")
            latest_dispositions[event.question_id] = event.kind

        validations: dict[str, UserEvidenceValidation] = {}
        for validation in self.validations:
            if validation.validation_id in validations:
                raise ValueError("验证结果标识不能重复。")
            event = events.get(validation.answer_event_id)
            if event is None or event.question_id != validation.question_id:
                raise ValueError("验证结果必须引用当前问题下的已有回答事件。")
            if validation.requirement_id != questions[validation.question_id].requirement_id:
                raise ValueError("验证结果与问题关联的岗位要求不一致。")
            if any(
                claim.source_ref.answer_event_id != validation.answer_event_id
                or claim.requirement_id != validation.requirement_id
                for claim in validation.supported_claims
            ):
                raise ValueError("验证 claim 的回答来源或岗位要求不一致。")
            validations[validation.validation_id] = validation

        summaries_by_round: set[int] = set()
        historically_skipped_question_ids: set[str] = set()
        for summary in self.round_summaries:
            if summary.round_number in summaries_by_round:
                raise ValueError("每个澄清轮次只能存在一个结构摘要。")
            summaries_by_round.add(summary.round_number)
            if any(event_id not in events for event_id in summary.referenced_answer_event_ids):
                raise ValueError("轮次摘要引用了未知回答事件。")
            if any(validation_id not in validations for validation_id in summary.referenced_validation_ids):
                raise ValueError("轮次摘要引用了未知验证结果。")
            round_questions = {
                question.question_id
                for question_set in self.question_sets
                if question_set.round_number == summary.round_number
                for question in question_set.questions
            }
            summarized_questions = set(
                summary.resolved_question_ids
                + summary.partially_resolved_question_ids
                + summary.unresolved_question_ids
                + summary.conflict_question_ids
                + summary.skipped_question_ids
            )
            if summarized_questions != round_questions:
                raise ValueError("轮次摘要必须覆盖该轮全部问题且不能引用其他轮次问题。")
            historically_skipped_question_ids.update(summary.skipped_question_ids)
        disposition_skipped_question_ids = {
            event.question_id
            for event in self.disposition_events
            if event.kind == ClarificationDispositionKind.SKIPPED
        }
        if historically_skipped_question_ids != disposition_skipped_question_ids:
            raise ValueError("轮次跳过结论必须与追加式跳过事件一一对应。")
        answered_disposition_question_ids = {
            event.question_id
            for event in self.disposition_events
            if event.kind == ClarificationDispositionKind.ANSWERED
        }
        validated_question_ids = {
            validation.question_id for validation in self.validations
        }
        if not answered_disposition_question_ids <= validated_question_ids:
            raise ValueError("重新打开后的补答完成事件必须有对应验证结果。")
        if (
            self.completed
            and ClarificationDispositionKind.REOPENED
            in latest_dispositions.values()
        ):
            raise ValueError("仍有重新打开且未补答的问题时不能完成澄清。")
        if self.completed and len(self.round_summaries) != len(self.question_sets):
            raise ValueError("澄清完成时，每个已生成的问题集都必须有轮次摘要。")
        return self


class OptimizationPlanAction(StrictModel):
    change_id: str = Field(min_length=1)
    action_version: int = Field(default=1, ge=1)
    priority: int = Field(ge=1, le=5)
    change_type: OptimizationChangeType
    target_section: str = Field(min_length=1)
    target_item_id: str | None = None
    original_text: str | None = None
    proposed_direction: str = Field(min_length=1)
    proposed_text: str | None = None
    related_requirement_ids: list[str] = Field(min_length=1)
    supporting_evidence_ids: list[str] = Field(default_factory=list)
    expected_benefit: str = Field(min_length=1)
    preserve_constraints: list[str] = Field(
        default_factory=lambda: [
            "do_not_add_new_facts",
            "do_not_exceed_evidence_scope",
        ],
        min_length=1,
    )
    truthfulness_risk: TruthfulnessRisk
    wording_strength: int = Field(ge=1, le=5)
    confirmation_mode: ConfirmationMode
    changes_structure: bool = False
    changes_fact_scope: bool = False
    executable: bool = True
    needs_interview_coaching: bool = False

    @model_validator(mode="after")
    def validate_action_boundary(self) -> "OptimizationPlanAction":
        if len(self.related_requirement_ids) != len(set(self.related_requirement_ids)):
            raise ValueError("优化动作不能重复引用同一岗位要求。")
        if len(self.supporting_evidence_ids) != len(set(self.supporting_evidence_ids)):
            raise ValueError("优化动作不能重复引用同一证据。")
        if len(self.preserve_constraints) != len(set(self.preserve_constraints)):
            raise ValueError("优化动作不能包含重复保留约束。")
        is_gap = self.change_type == OptimizationChangeType.GAP_ACTION
        if is_gap:
            if self.executable or self.proposed_text or self.supporting_evidence_ids:
                raise ValueError("Gap action 不能作为有证据的简历修改执行。")
            if self.confirmation_mode != ConfirmationMode.ITEM_REQUIRED:
                raise ValueError("Gap action 必须由用户逐项处理。")
        elif not self.supporting_evidence_ids:
            raise ValueError("可执行优化动作必须引用至少一个有效证据。")
        if self.confirmation_mode == ConfirmationMode.BATCH_ELIGIBLE:
            if (
                self.change_type not in {
                    OptimizationChangeType.REWRITE,
                    OptimizationChangeType.COMPRESS,
                }
                or self.truthfulness_risk != TruthfulnessRisk.LOW
                or self.changes_structure
                or self.changes_fact_scope
            ):
                raise ValueError("只有不改变事实和结构的低风险改写或压缩可以批量确认。")
        if self.truthfulness_risk == TruthfulnessRisk.HIGH:
            if self.confirmation_mode != ConfirmationMode.ITEM_REQUIRED:
                raise ValueError("高风险优化动作必须逐项确认。")
        return self


class OptimizationPlan(StrictModel):
    version: int = Field(ge=1)
    requirement_version: int = Field(ge=1)
    evidence_version: int = Field(ge=1)
    match_version: int = Field(ge=1)
    clarification_version: int = Field(ge=1)
    policy_version: str = Field(min_length=1)
    actions: list[OptimizationPlanAction] = Field(default_factory=list, max_length=20)
    zero_action_reason: str | None = None

    @model_validator(mode="after")
    def validate_actions(self) -> "OptimizationPlan":
        if not self.actions and not self.zero_action_reason:
            raise ValueError("零动作优化计划必须记录原因。")
        if self.actions and self.zero_action_reason:
            raise ValueError("存在优化动作时不能同时记录零动作原因。")
        change_ids = [action.change_id for action in self.actions]
        if len(change_ids) != len(set(change_ids)):
            raise ValueError("优化计划中不能存在重复动作标识。")
        return self


class OptimizationDecisionEvent(StrictModel):
    decision_id: str = Field(min_length=1)
    change_id: str = Field(min_length=1)
    plan_version: int = Field(ge=1)
    kind: OptimizationDecisionKind
    revision_of_decision_id: str | None = None
    edited_text: str | None = None
    created_at: datetime

    @model_validator(mode="after")
    def validate_edit_semantics(self) -> "OptimizationDecisionEvent":
        if self.kind == OptimizationDecisionKind.ACCEPTED_WITH_EDIT:
            if not self.edited_text:
                raise ValueError("修改后接受必须保存用户确认的修改文本。")
        elif self.edited_text is not None:
            raise ValueError("只有修改后接受决定可以携带修改文本。")
        return self


class OptimizationDecisionLedger(StrictModel):
    version: int = Field(ge=1)
    plan_version: int = Field(ge=1)
    action_ids: list[str]
    events: list[OptimizationDecisionEvent] = Field(default_factory=list)
    locked: bool = False
    locked_decision_ids: list[str] = Field(default_factory=list)
    locked_at: datetime | None = None

    @model_validator(mode="after")
    def validate_history_and_lock(self) -> "OptimizationDecisionLedger":
        if len(self.action_ids) != len(set(self.action_ids)):
            raise ValueError("优化决定账本包含重复动作标识。")
        events_by_id: dict[str, OptimizationDecisionEvent] = {}
        latest_by_action: dict[str, OptimizationDecisionEvent] = {}
        for event in self.events:
            if event.decision_id in events_by_id or event.change_id not in self.action_ids:
                raise ValueError("优化决定引用未知动作或重复决定标识。")
            if event.plan_version != self.plan_version:
                raise ValueError("优化决定引用了其他计划版本。")
            previous = latest_by_action.get(event.change_id)
            if previous is None and event.revision_of_decision_id is not None:
                raise ValueError("首个动作决定不能修订不存在的旧决定。")
            if previous is not None and event.revision_of_decision_id != previous.decision_id:
                raise ValueError("新的动作决定必须引用该动作的上一条决定。")
            events_by_id[event.decision_id] = event
            latest_by_action[event.change_id] = event
        if self.locked:
            if self.locked_at is None:
                raise ValueError("锁定优化计划必须记录锁定时间。")
            expected = {
                event.decision_id for event in latest_by_action.values()
            }
            if set(self.locked_decision_ids) != expected or set(latest_by_action) != set(self.action_ids):
                raise ValueError("锁定快照必须覆盖每个动作的最新明确决定。")
            blocking_kinds = {
                OptimizationDecisionKind.PENDING,
                OptimizationDecisionKind.FACT_INACCURATE,
                OptimizationDecisionKind.SUPPLEMENT_EVIDENCE,
            }
            if any(event.kind in blocking_kinds for event in latest_by_action.values()):
                raise ValueError("存在未解决决定的优化方案不能锁定。")
        elif self.locked_at is not None or self.locked_decision_ids:
            raise ValueError("未锁定计划不能携带锁定快照。")
        return self


class GenerationFact(StrictModel):
    source_type: FactSourceType
    source_id: str = Field(min_length=1)
    source_text: str = Field(min_length=1)
    support_scope: str = Field(min_length=1)
    factual_support: FactualSupport = FactualSupport.FULL
    max_wording_strength: int = Field(default=3, ge=1, le=5)
    user_confirmed: bool = False
    high_risk: bool = False

    @model_validator(mode="after")
    def validate_user_fact_confirmation(self) -> "GenerationFact":
        if self.source_type == FactSourceType.USER_ANSWER and not self.user_confirmed:
            raise ValueError("用户补充事实进入生成白名单前必须逐项确认。")
        if self.high_risk and not self.user_confirmed:
            raise ValueError("高风险生成事实必须先经过用户确认。")
        return self


class FinalClaimSource(StrictModel):
    source_type: FactSourceType
    source_id: str = Field(min_length=1)
    source_text: str = Field(min_length=1)


class FinalResumeClaim(StrictModel):
    final_claim_id: str = Field(min_length=1)
    section_id: str = Field(min_length=1)
    final_text: str = Field(min_length=1)
    source_evidence: list[FinalClaimSource] = Field(min_length=1)
    agent_transformation: str = Field(min_length=1)
    related_requirement_ids: list[str] = Field(default_factory=list)
    authorized_change_id: str | None = None
    user_confirmed: bool
    high_risk: bool = False
    truthfulness_status: TruthfulnessStatus
    factual_support: FactualSupport
    articulation_readiness: ArticulationReadiness
    defensibility_status: DefensibilityStatus
    unsupported_claims: list[str] = Field(default_factory=list)


class ResumeSection(StrictModel):
    section_id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    claim_ids: list[str] = Field(min_length=1)


class ResumeModificationRecord(StrictModel):
    change_id: str = Field(min_length=1)
    decision_id: str = Field(min_length=1)
    executed: bool
    before_text: str | None = None
    after_text: str | None = None
    reason: str = Field(min_length=1)


class ResumeRepairRecord(StrictModel):
    repair_id: str = Field(min_length=1)
    finding_id: str = Field(min_length=1)
    final_claim_id: str = Field(min_length=1)
    before_text: str = Field(min_length=1)
    after_text: str = Field(min_length=1)
    repair_scope: str = Field(min_length=1)


class ManualResumeEditRecord(StrictModel):
    edit_id: str = Field(min_length=1)
    parent_draft_id: str = Field(min_length=1)
    final_claim_id: str = Field(min_length=1)
    actor: Literal["user"] = "user"
    before_text: str = Field(min_length=1)
    after_text: str = Field(min_length=1)
    created_at: datetime


class ResumeDraft(StrictModel):
    draft_id: str = Field(min_length=1)
    version: int = Field(ge=1)
    parent_draft_id: str | None = None
    status: ResumeDraftStatus = ResumeDraftStatus.WORKING_DRAFT
    material_version: int = Field(ge=1)
    requirement_version: int = Field(ge=1)
    evidence_version: int = Field(ge=1)
    clarification_version: int = Field(ge=1)
    plan_version: int = Field(ge=1)
    decision_ledger_version: int = Field(ge=1)
    generation_policy_version: str = Field(min_length=1)
    sections: list[ResumeSection] = Field(min_length=1)
    claims: list[FinalResumeClaim] = Field(min_length=1)
    modification_records: list[ResumeModificationRecord]
    repair_attempt: int = Field(default=0, ge=0, le=1)
    repair_records: list[ResumeRepairRecord] = Field(default_factory=list)
    manual_edit_records: list[ManualResumeEditRecord] = Field(default_factory=list)
    unexecuted_action_ids: list[str] = Field(default_factory=list)
    protected_action_ids: list[str] = Field(default_factory=list)
    risk_flags: list[str] = Field(default_factory=list)
    rendered_text: str = Field(min_length=1)
    created_at: datetime

    @model_validator(mode="after")
    def validate_draft_references(self) -> "ResumeDraft":
        claim_ids = [claim.final_claim_id for claim in self.claims]
        if len(claim_ids) != len(set(claim_ids)):
            raise ValueError("简历草稿包含重复 claim 标识。")
        section_ids = [section.section_id for section in self.sections]
        if len(section_ids) != len(set(section_ids)):
            raise ValueError("简历草稿包含重复模块标识。")
        referenced_claim_ids = [
            claim_id for section in self.sections for claim_id in section.claim_ids
        ]
        if (
            len(referenced_claim_ids) != len(set(referenced_claim_ids))
            or set(referenced_claim_ids) != set(claim_ids)
        ):
            raise ValueError("简历模块必须完整且不重复地引用全部 claim。")
        change_ids = [record.change_id for record in self.modification_records]
        if len(change_ids) != len(set(change_ids)):
            raise ValueError("每个优化动作只能有一条当前生成执行记录。")
        if len(self.unexecuted_action_ids) != len(set(self.unexecuted_action_ids)):
            raise ValueError("未执行动作列表不能重复。")
        if len(self.protected_action_ids) != len(set(self.protected_action_ids)):
            raise ValueError("受保护动作列表不能重复。")
        if self.repair_attempt == 0 and self.repair_records:
            raise ValueError("未使用返修额度的草稿不能包含返修记录。")
        if self.repair_attempt == 1 and self.parent_draft_id is None:
            raise ValueError("自动返修草稿必须引用返修前的父草稿。")
        edit_ids = [record.edit_id for record in self.manual_edit_records]
        if len(edit_ids) != len(set(edit_ids)):
            raise ValueError("人工编辑记录标识不能重复。")
        if self.manual_edit_records and self.parent_draft_id is None:
            raise ValueError("人工编辑后的草稿必须引用编辑前的父草稿。")
        return self


class ResumeRuleMetrics(StrictModel):
    draft_id: str = Field(min_length=1)
    unique_claim_count: int = Field(ge=1)
    traceable_claim_ratio: float = Field(ge=0, le=1)
    high_risk_confirmation_ratio: float = Field(ge=0, le=1)
    core_requirement_coverage: float = Field(ge=0, le=1)
    high_weight_requirement_coverage: float = Field(ge=0, le=1)
    weighted_visibility: float = Field(ge=0, le=1)
    articulation_clear_ratio: float = Field(ge=0, le=1)
    evidence_density_per_100_chars: float = Field(ge=0)
    repeated_whitespace_count: int = Field(ge=0)
    duplicate_claim_count: int = Field(ge=0)


class CoverageScoreContribution(StrictModel):
    component: CoverageScoreComponent
    raw_value: float = Field(ge=0, le=1)
    weight: float = Field(ge=0, le=1)
    weighted_points: float = Field(ge=0, le=100)
    explanation: str = Field(min_length=1)


class ResumeCoverageScore(StrictModel):
    coverage_score_id: str = Field(min_length=1)
    policy_version: str = Field(min_length=1)
    draft_id: str = Field(min_length=1)
    draft_version: int = Field(ge=1)
    requirement_version: int = Field(ge=1)
    review_id: str = Field(min_length=1)
    metrics_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    value: float = Field(ge=0, le=100)
    evaluation_coverage: float = Field(ge=0, le=1)
    uncertainty_lower: float = Field(ge=0, le=100)
    uncertainty_upper: float = Field(ge=0, le=100)
    single_value_allowed: bool
    contributions: list[CoverageScoreContribution] = Field(min_length=4, max_length=4)
    warnings: list[str] = Field(default_factory=list)
    explanation: str = Field(min_length=1)


class ReviewClaimSnapshot(StrictModel):
    final_claim_id: str = Field(min_length=1)
    section_id: str = Field(min_length=1)
    final_text: str = Field(min_length=1)
    source_evidence: list[FinalClaimSource] = Field(min_length=1)
    related_requirement_ids: list[str] = Field(default_factory=list)
    user_confirmed: bool
    high_risk: bool
    factual_support: FactualSupport
    articulation_readiness: ArticulationReadiness
    defensibility_status: DefensibilityStatus


class ReviewResumeSnapshot(StrictModel):
    draft_id: str = Field(min_length=1)
    draft_version: int = Field(ge=1)
    rendered_text: str = Field(min_length=1)
    sections: list[ResumeSection] = Field(min_length=1)
    claims: list[ReviewClaimSnapshot] = Field(min_length=1)


class ReviewFinding(StrictModel):
    finding_id: str = Field(min_length=1)
    draft_id: str = Field(min_length=1)
    final_claim_id: str | None = None
    anchored_text: str = Field(min_length=1)
    related_requirement_ids: list[str] = Field(default_factory=list)
    source_ids: list[str] = Field(default_factory=list)
    rubric: ReviewRubric
    severity: ReviewSeverity
    message: str = Field(min_length=1)
    suggested_fix: str = Field(min_length=1)
    auto_repair_eligible: bool = False

    @model_validator(mode="after")
    def validate_repair_severity(self) -> "ReviewFinding":
        if self.auto_repair_eligible and self.severity in {
            ReviewSeverity.BLOCKER,
            ReviewSeverity.SUGGESTION,
        }:
            raise ValueError("Blocker 和 Suggestion 不能进入自动返修。")
        return self


class ReviewReport(StrictModel):
    review_id: str = Field(min_length=1)
    review_attempt: int = Field(ge=1, le=2)
    draft_id: str = Field(min_length=1)
    draft_version: int = Field(ge=1)
    reviewer_policy_version: str = Field(min_length=1)
    reviewer_context_fingerprint: str = Field(min_length=1)
    generator_rationale_visible: Literal[False] = False
    prior_review_visible: Literal[False] = False
    rule_metrics: ResumeRuleMetrics
    findings: list[ReviewFinding] = Field(default_factory=list)
    hard_gate_passed: bool
    final_output_eligible: bool
    created_at: datetime

    @model_validator(mode="after")
    def validate_eligibility(self) -> "ReviewReport":
        blocking = any(
            finding.severity in {ReviewSeverity.BLOCKER, ReviewSeverity.MAJOR}
            for finding in self.findings
        )
        if self.final_output_eligible != (self.hard_gate_passed and not blocking):
            raise ValueError("Reviewer 最终资格必须由硬门禁和 Blocker/Major 共同决定。")
        if self.rule_metrics.draft_id != self.draft_id:
            raise ValueError("Reviewer 指标必须绑定当前待审草稿。")
        return self


class DefensePackItem(StrictModel):
    defense_item_id: str = Field(min_length=1)
    final_claim_id: str = Field(min_length=1)
    related_requirement_ids: list[str] = Field(min_length=1)
    source_ids: list[str] = Field(min_length=1)
    answer_30_seconds: str = Field(min_length=1)
    answer_90_seconds: str = Field(min_length=1)
    frequent_follow_ups: list[str] = Field(min_length=1)
    answer_key_points: list[str] = Field(min_length=1)
    concepts_to_review: list[str]
    do_not_overstate: list[str] = Field(min_length=1)


class DefensePackSet(StrictModel):
    defense_pack_id: str = Field(min_length=1)
    draft_id: str = Field(min_length=1)
    approved_review_id: str = Field(min_length=1)
    items: list[DefensePackItem] = Field(default_factory=list, max_length=5)
    zero_item_reason: str | None = None
    created_at: datetime

    @model_validator(mode="after")
    def validate_items(self) -> "DefensePackSet":
        if not self.items and not self.zero_item_reason:
            raise ValueError("零条应答包必须记录原因。")
        if self.items and self.zero_item_reason:
            raise ValueError("存在应答项时不能同时记录零条原因。")
        item_ids = [item.defense_item_id for item in self.items]
        if len(item_ids) != len(set(item_ids)):
            raise ValueError("应答包不能包含重复项目。")
        return self


class ReviewToolResult(StrictModel):
    phase: ReviewToolPhase
    review_report: ReviewReport | None = None
    defense_pack: DefensePackSet | None = None

    @model_validator(mode="after")
    def validate_phase_payload(self) -> "ReviewToolResult":
        if self.phase == ReviewToolPhase.REVIEW:
            if self.review_report is None or self.defense_pack is not None:
                raise ValueError("评审阶段只能返回 ReviewReport。")
        elif self.defense_pack is None or self.review_report is not None:
            raise ValueError("应答包阶段只能返回 DefensePackSet。")
        return self


class ApprovedResumeVersion(StrictModel):
    approved_version_id: str = Field(min_length=1)
    draft_id: str = Field(min_length=1)
    draft_version: int = Field(ge=1)
    review_id: str = Field(min_length=1)
    coverage_score_id: str = Field(min_length=1)
    defense_pack_id: str | None = Field(default=None, min_length=1)
    confirmation_id: str = Field(min_length=1)
    content_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    confirmed_by: Literal["user"] = "user"
    approved_at: datetime


class FinalOutputBundle(StrictModel):
    final_output_id: str = Field(min_length=1)
    approved_version_id: str = Field(min_length=1)
    coverage_score_id: str = Field(min_length=1)
    defense_pack_id: str | None = Field(default=None, min_length=1)
    complete: bool
    incomplete_reason: str | None = Field(default=None, min_length=1)
    created_at: datetime

    @model_validator(mode="after")
    def validate_completeness(self) -> "FinalOutputBundle":
        if self.complete:
            if self.defense_pack_id is None or self.incomplete_reason is not None:
                raise ValueError("完整最终输出必须包含应答包且不能携带不完整原因。")
        elif self.defense_pack_id is not None or self.incomplete_reason is None:
            raise ValueError("不完整最终输出必须明确缺失应答包的原因。")
        return self


class PdfRenderSettings(StrictModel):
    font_size_pt: float = Field(default=10.5, ge=9, le=14)
    line_spacing: float = Field(default=1.45, ge=1.1, le=1.8)
    margin_top_pt: float = Field(default=48, ge=24, le=90)
    margin_right_pt: float = Field(default=48, ge=24, le=90)
    margin_bottom_pt: float = Field(default=48, ge=24, le=90)
    margin_left_pt: float = Field(default=48, ge=24, le=90)


class PdfExportRecord(StrictModel):
    export_id: str = Field(min_length=1)
    mode: PdfExportMode
    draft_id: str = Field(min_length=1)
    draft_version: int = Field(ge=1)
    approved_version_id: str | None = None
    review_id: str | None = None
    pdf_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    render_policy_version: str = Field(min_length=1)
    settings: PdfRenderSettings
    created_at: datetime

    @model_validator(mode="after")
    def validate_export_binding(self) -> "PdfExportRecord":
        if self.mode == PdfExportMode.FORMAL:
            if self.approved_version_id is None or self.review_id is None:
                raise ValueError("正式 PDF 必须绑定批准版本和独立评审。")
        elif self.approved_version_id is not None or self.review_id is not None:
            raise ValueError("未复审 PDF 不能携带有效批准或评审标识。")
        return self


class SecurityEventSourceRef(StrictModel):
    material_id: str = Field(min_length=1)
    start: int = Field(ge=0)
    end: int = Field(gt=0)
    locator: str = Field(min_length=1)
    content_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def validate_range(self) -> "SecurityEventSourceRef":
        if self.end <= self.start:
            raise ValueError("安全事件来源范围必须为正长度。")
        return self


class SecurityEvent(StrictModel):
    event_id: str = Field(min_length=1)
    session_id: str = Field(min_length=1)
    created_at: datetime
    stage: BusinessStage
    tool: str | None = None
    risk_level: SecurityRiskLevel
    category: str = Field(min_length=1)
    summary_code: str = Field(min_length=1)
    source_refs: list[SecurityEventSourceRef] = Field(min_length=1)
    impact_scope: list[str] = Field(min_length=1)
    quarantined_object_refs: list[str] = Field(default_factory=list)
    invalidated_object_refs: list[str] = Field(default_factory=list)
    retried: bool = False
    blocked: bool = False
    user_notified: bool = False
    resolution: SecurityEventResolution

    @model_validator(mode="after")
    def validate_no_duplicate_refs(self) -> "SecurityEvent":
        source_keys = [
            (ref.material_id, ref.start, ref.end, ref.content_sha256)
            for ref in self.source_refs
        ]
        if len(source_keys) != len(set(source_keys)):
            raise ValueError("安全事件不能重复引用同一原始片段。")
        return self


class TraceEvent(StrictModel):
    sequence: int = Field(ge=1)
    created_at: datetime
    stage: BusinessStage
    status: TraceStatus
    message: str
    tool: str | None = None
    duration_ms: int = Field(default=0, ge=0)

    @classmethod
    def now(
        cls,
        *,
        sequence: int,
        stage: BusinessStage,
        status: TraceStatus,
        message: str,
        tool: str | None = None,
        duration_ms: int = 0,
    ) -> "TraceEvent":
        return cls(
            sequence=sequence,
            created_at=datetime.now(timezone.utc),
            stage=stage,
            status=status,
            message=message,
            tool=tool,
            duration_ms=duration_ms,
        )


class BudgetLedger(StrictModel):
    tool_calls: int = Field(default=0, ge=0)
    model_calls: int = Field(default=0, ge=0)
    estimated_cost_yuan: float = Field(default=0, ge=0)
    hard_limit_yuan: float = Field(default=3.0, gt=0)


class AgentSession(StrictModel):
    session_id: str
    score_policy_version: str = "m1-score-v1"
    clarification_policy_version: str = "m2-clarification-v1"
    stage: BusinessStage = BusinessStage.MATERIALS
    run_status: RunStatus = RunStatus.READY
    state_version: int = Field(default=1, ge=1)
    last_checkpoint: BusinessStage = BusinessStage.MATERIALS
    materials: MaterialBundle | None = None
    requirements: RequirementSet | None = None
    evidence: EvidenceSet | None = None
    matches: MatchSet | None = None
    initial_score: MatchScore | None = None
    clarification: ClarificationLedger | None = None
    clarified_matches: MatchSet | None = None
    clarified_score: MatchScore | None = None
    optimization_plan: OptimizationPlan | None = None
    optimization_decisions: OptimizationDecisionLedger | None = None
    resume_drafts: list[ResumeDraft] = Field(default_factory=list)
    current_resume_draft_id: str | None = None
    review_reports: list[ReviewReport] = Field(default_factory=list, max_length=2)
    coverage_score: ResumeCoverageScore | None = None
    automatic_repair_used: bool = False
    defense_packs: list[DefensePackSet] = Field(default_factory=list)
    approved_resume_version: ApprovedResumeVersion | None = None
    final_output: FinalOutputBundle | None = None
    pdf_exports: list[PdfExportRecord] = Field(default_factory=list)
    confirmed_file_import_ids: list[str] = Field(default_factory=list)
    security_events: list[SecurityEvent] = Field(default_factory=list)
    trace: list[TraceEvent] = Field(default_factory=list)
    budget: BudgetLedger = Field(default_factory=BudgetLedger)


class CreateSessionResponse(StrictModel):
    session: AgentSession


class SubmitMaterialsRequest(StrictModel):
    job_description: str = Field(min_length=20, max_length=20_000)
    resume_text: str = Field(min_length=20, max_length=20_000)
    synthetic_acknowledged: bool

    @field_validator("job_description", "resume_text", mode="before")
    @classmethod
    def strip_material_text(cls, value: object) -> object:
        return value.strip() if isinstance(value, str) else value


class ConfirmRequirementsRequest(StrictModel):
    requirement_version: int = Field(ge=1)
    accepted_requirement_ids: list[str] = Field(min_length=1, max_length=15)


class ClarificationAnswerInput(StrictModel):
    question_id: str = Field(min_length=1)
    experience_level: ExperienceLevel
    raw_text: str = Field(min_length=1, max_length=5_000)
    details: ClarificationAnswerDetails | None = None

    @field_validator("raw_text", mode="before")
    @classmethod
    def strip_answer_text(cls, value: object) -> object:
        return value.strip() if isinstance(value, str) else value


class SubmitClarificationRoundRequest(StrictModel):
    question_set_version: int = Field(ge=1)
    answers: list[ClarificationAnswerInput] = Field(default_factory=list, max_length=3)
    skipped_question_ids: list[str] = Field(default_factory=list, max_length=3)

    @model_validator(mode="after")
    def validate_unique_question_answers(self) -> "SubmitClarificationRoundRequest":
        question_ids = [answer.question_id for answer in self.answers]
        if len(question_ids) != len(set(question_ids)):
            raise ValueError("同一轮不能重复提交同一个问题的回答。")
        if len(self.skipped_question_ids) != len(set(self.skipped_question_ids)):
            raise ValueError("同一轮不能重复跳过同一个问题。")
        if set(question_ids) & set(self.skipped_question_ids):
            raise ValueError("同一个问题不能同时回答和跳过。")
        if not question_ids and not self.skipped_question_ids:
            raise ValueError("每轮至少需要回答或跳过一个问题。")
        return self


class ReopenClarificationQuestionRequest(StrictModel):
    expected_state_version: int = Field(ge=1)
    question_id: str = Field(min_length=1)


class SubmitReopenedClarificationAnswerRequest(StrictModel):
    expected_state_version: int = Field(ge=1)
    answer: ClarificationAnswerInput


class OptimizationDecisionInput(StrictModel):
    change_id: str = Field(min_length=1)
    kind: OptimizationDecisionKind
    edited_text: str | None = Field(default=None, min_length=1, max_length=5_000)

    @field_validator("edited_text", mode="before")
    @classmethod
    def strip_edited_text(cls, value: object) -> object:
        return value.strip() if isinstance(value, str) else value

    @model_validator(mode="after")
    def validate_edit_input(self) -> "OptimizationDecisionInput":
        if self.kind == OptimizationDecisionKind.ACCEPTED_WITH_EDIT:
            if not self.edited_text:
                raise ValueError("修改后接受必须提供修改文本。")
        elif self.edited_text is not None:
            raise ValueError("当前决定类型不允许携带修改文本。")
        return self


class SubmitOptimizationDecisionsRequest(StrictModel):
    plan_version: int = Field(ge=1)
    decisions: list[OptimizationDecisionInput] = Field(min_length=1, max_length=20)

    @model_validator(mode="after")
    def validate_unique_changes(self) -> "SubmitOptimizationDecisionsRequest":
        change_ids = [decision.change_id for decision in self.decisions]
        if len(change_ids) != len(set(change_ids)):
            raise ValueError("一次提交不能重复决定同一个优化动作。")
        return self


class LockOptimizationPlanRequest(StrictModel):
    plan_version: int = Field(ge=1)


class ManualClaimEditInput(StrictModel):
    final_claim_id: str = Field(min_length=1)
    edited_text: str = Field(min_length=1, max_length=20_000)

    @field_validator("edited_text", mode="before")
    @classmethod
    def strip_edited_text(cls, value: object) -> object:
        return value.strip() if isinstance(value, str) else value


class EditResumeDraftRequest(StrictModel):
    expected_state_version: int = Field(ge=1)
    draft_id: str = Field(min_length=1)
    draft_version: int = Field(ge=1)
    edits: list[ManualClaimEditInput] = Field(min_length=1, max_length=50)

    @model_validator(mode="after")
    def validate_unique_claim_edits(self) -> "EditResumeDraftRequest":
        claim_ids = [edit.final_claim_id for edit in self.edits]
        if len(claim_ids) != len(set(claim_ids)):
            raise ValueError("一次人工编辑不能重复修改同一个 claim。")
        return self


class ConfirmFinalTextRequest(StrictModel):
    expected_state_version: int = Field(ge=1)
    draft_id: str = Field(min_length=1)
    draft_version: int = Field(ge=1)
    review_id: str = Field(min_length=1)
    defense_pack_id: str | None = Field(default=None, min_length=1)
    confirm_without_defense_pack: bool = False
    confirm_final_text: Literal[True]

    @model_validator(mode="after")
    def validate_defense_pack_choice(self) -> "ConfirmFinalTextRequest":
        if self.defense_pack_id is None and not self.confirm_without_defense_pack:
            raise ValueError("缺少应答包时必须明确确认安全不完整输出。")
        if self.defense_pack_id is not None and self.confirm_without_defense_pack:
            raise ValueError("已有应答包时不能确认缺失应答包。")
        return self


class PdfExportRequest(StrictModel):
    expected_state_version: int = Field(ge=1)
    draft_id: str = Field(min_length=1)
    draft_version: int = Field(ge=1)
    mode: PdfExportMode
    acknowledge_unreviewed: bool = False
    settings: PdfRenderSettings = Field(default_factory=PdfRenderSettings)

    @model_validator(mode="after")
    def validate_unreviewed_acknowledgement(self) -> "PdfExportRequest":
        if self.mode == PdfExportMode.UNREVIEWED and not self.acknowledge_unreviewed:
            raise ValueError("导出未复审草稿必须明确确认其不是 Agent 验证版本。")
        if self.mode == PdfExportMode.FORMAL and self.acknowledge_unreviewed:
            raise ValueError("正式 PDF 请求不能携带未复审确认。")
        return self


class BootstrapResponse(StrictModel):
    session_token: str
    csrf_token: str
    mode: Literal["synthetic_mock"] = "synthetic_mock"

from __future__ import annotations

import hashlib
import threading
import time
import uuid
from collections.abc import Callable
from datetime import datetime, timezone

from pydantic import ValidationError

from .domain import (
    AgentSession,
    AnswerEventKind,
    ApprovedResumeVersion,
    BusinessStage,
    ClarificationAnswerEvent,
    ClarificationDispositionEvent,
    ClarificationDispositionKind,
    ClarificationHistoryIndex,
    ClarificationLedger,
    ClarificationQuestion,
    ClarificationQuestionSet,
    ClarificationRoundSummary,
    ConfirmFinalTextRequest,
    ConfirmRequirementsRequest,
    EvidenceValidationStatus,
    DefensePackSet,
    FactSourceType,
    FactualSupport,
    FinalOutputBundle,
    GenerationFact,
    EditResumeDraftRequest,
    LockOptimizationPlanRequest,
    ManualResumeEditRecord,
    MaterialBundle,
    OptimizationDecisionEvent,
    OptimizationDecisionKind,
    OptimizationDecisionLedger,
    OptimizationPlan,
    PdfExportMode,
    PdfExportRecord,
    PdfExportRequest,
    ResumeCoverageScore,
    ResumeDraft,
    ResumeRuleMetrics,
    ReviewClaimSnapshot,
    ReviewReport,
    ReviewResumeSnapshot,
    ReviewSeverity,
    ReviewToolPhase,
    ReviewToolResult,
    ReopenClarificationQuestionRequest,
    RunStatus,
    SecurityEvent,
    SubmitClarificationRoundRequest,
    SubmitMaterialsRequest,
    SubmitOptimizationDecisionsRequest,
    SubmitReopenedClarificationAnswerRequest,
    TraceEvent,
    TraceStatus,
    UserEvidenceValidation,
)
from .errors import AgentServiceError, GateViolation, StaleStateError
from .gates import (
    validate_evidence_proposal,
    validate_clarification_question_proposal,
    validate_match_proposal,
    validate_optimization_plan_proposal,
    validate_requirement_proposal,
    validate_resume_coverage_score_proposal,
    validate_score_proposal,
    validate_targeted_resume_proposal,
    validate_review_tool_result,
    validate_user_evidence_proposal,
)
from .tools import (
    ClarificationGap,
    DeterministicMockModel,
    calculate_match_score,
    calculate_resume_coverage_score,
    generate_clarification_questions,
    generate_resume_optimization_plan,
    generate_targeted_resume as build_targeted_resume,
    is_high_risk_claim_text,
    match_requirements_to_evidence,
    calculate_resume_rule_metrics,
    repair_resume_draft,
    review_resume_and_generate_defense_pack,
    stable_id,
    validate_user_evidence,
)
from .security_events import (
    InMemorySecurityEventLedger,
    SecurityAuditWriteError,
    discover_prompt_injection_events,
)
from .pdf_export import RENDER_POLICY_VERSION, render_text_layer_a4_pdf
from .scoring import DEFAULT_SCORE_POLICY_VERSION, get_match_score_policy
from .clarification_policy import (
    DEFAULT_CLARIFICATION_POLICY_VERSION,
    question_budget_for,
)


class InMemorySessionRepository:
    def __init__(self) -> None:
        self._items: dict[str, AgentSession] = {}
        self._lock = threading.RLock()

    def create(self, session: AgentSession) -> AgentSession:
        with self._lock:
            self._items[session.session_id] = session.model_copy(deep=True)
            return session.model_copy(deep=True)

    def get(self, session_id: str) -> AgentSession:
        with self._lock:
            session = self._items.get(session_id)
            if not session:
                raise AgentServiceError("session_not_found", "M1 会话不存在或已随服务重启清除。", 404)
            return session.model_copy(deep=True)

    def restore(self, session: AgentSession) -> AgentSession:
        with self._lock:
            if session.session_id in self._items:
                raise AgentServiceError(
                    "session_already_loaded",
                    "该项目对应的会话已经在当前进程中打开。",
                    409,
                )
            self._items[session.session_id] = session.model_copy(deep=True)
            return session.model_copy(deep=True)

    def delete_if_present(self, session_id: str) -> bool:
        with self._lock:
            return self._items.pop(session_id, None) is not None

    def save_if_version(
        self,
        session: AgentSession,
        *,
        expected_version: int,
    ) -> AgentSession:
        with self._lock:
            current = self._items.get(session.session_id)
            if not current:
                raise AgentServiceError("session_not_found", "M1 会话不存在或已随服务重启清除。", 404)
            if current.state_version != expected_version:
                raise StaleStateError()
            self._items[session.session_id] = session.model_copy(deep=True)
            return session.model_copy(deep=True)

    def update_atomic(
        self,
        session_id: str,
        mutation: Callable[[AgentSession], None],
    ) -> AgentSession:
        with self._lock:
            current = self._items.get(session_id)
            if not current:
                raise AgentServiceError("session_not_found", "M1 会话不存在或已随服务重启清除。", 404)
            working = current.model_copy(deep=True)
            mutation(working)
            self._items[session_id] = working.model_copy(deep=True)
            return working.model_copy(deep=True)


class AgentCoordinator:
    def __init__(
        self,
        repository: InMemorySessionRepository | None = None,
        model: DeterministicMockModel | None = None,
        review_tool: Callable[..., ReviewToolResult] | None = None,
        repair_tool: Callable[..., ResumeDraft] | None = None,
        security_event_ledger: InMemorySecurityEventLedger | None = None,
    ) -> None:
        self.repository = repository or InMemorySessionRepository()
        self.model = model or DeterministicMockModel()
        self.review_tool = review_tool or review_resume_and_generate_defense_pack
        self.repair_tool = repair_tool or repair_resume_draft
        self.security_event_ledger = security_event_ledger or InMemorySecurityEventLedger()
        self._operation_lock = threading.RLock()

    def create_session(self) -> AgentSession:
        session = AgentSession(
            session_id=str(uuid.uuid4()),
            score_policy_version=DEFAULT_SCORE_POLICY_VERSION,
            clarification_policy_version=DEFAULT_CLARIFICATION_POLICY_VERSION,
        )
        self._append_event(
            session,
            stage=BusinessStage.MATERIALS,
            status=TraceStatus.INFO,
            message="M1 合成会话已创建；数据仅保存在本地服务内存。",
        )
        return self.repository.create(session)

    def get_session(self, session_id: str) -> AgentSession:
        return self.repository.get(session_id)

    def restore_session(self, snapshot: AgentSession) -> AgentSession:
        with self._operation_lock:
            restored = snapshot.model_copy(deep=True)
            self.security_event_ledger.record_batch(restored.security_events)
            restored.state_version += 1
            self._append_event(
                restored,
                stage=restored.stage,
                status=TraceStatus.INFO,
                tool="encrypted_project_store",
                message="用户已从本地加密项目恢复当前会话。",
            )
            return self.repository.restore(restored)

    def delete_session_if_present(self, session_id: str) -> bool:
        with self._operation_lock:
            removed = self.repository.delete_if_present(session_id)
            self.security_event_ledger.delete_session(session_id)
            return removed

    def record_security_event(self, event: SecurityEvent) -> AgentSession:
        """Atomically project a reference-only security event into session state."""

        self.security_event_ledger.record(event)

        def project(latest: AgentSession) -> None:
            latest.security_events = self.security_event_ledger.for_session(event.session_id)
            latest.state_version += 1
            self._append_event(
                latest,
                stage=event.stage,
                status=TraceStatus.FAILED if event.blocked else TraceStatus.INFO,
                tool=event.tool,
                message=(
                    f"安全门禁已阻断受影响对象；事件引用 {event.event_id}。"
                    if event.blocked
                    else f"安全事件已局部隔离；事件引用 {event.event_id}。"
                ),
            )

        return self.repository.update_atomic(event.session_id, project)

    def record_file_import_confirmation(self, session_id: str, import_id: str) -> AgentSession:
        def record(latest: AgentSession) -> None:
            if import_id in latest.confirmed_file_import_ids:
                return
            latest.confirmed_file_import_ids.append(import_id)
            latest.state_version += 1
            self._append_event(
                latest,
                stage=BusinessStage.MATERIALS,
                status=TraceStatus.SUCCEEDED,
                tool="safe_file_ingestion",
                message=f"用户已确认文件解析预览；导入引用 {import_id}。",
            )

        return self.repository.update_atomic(session_id, record)

    def submit_materials(self, session_id: str, request: SubmitMaterialsRequest) -> AgentSession:
        if not request.synthetic_acknowledged:
            raise AgentServiceError(
                "synthetic_only",
                "M1 只允许合成材料。请确认当前文本不包含真实个人简历或敏感信息。",
                422,
            )
        with self._operation_lock:
            session = self.repository.get(session_id)
            input_version = session.state_version
            security_events = [
                *discover_prompt_injection_events(
                    session_id=session.session_id,
                    stage=BusinessStage.MATERIALS,
                    tool="extract_job_requirements",
                    material_id="job_description",
                    text=request.job_description,
                ),
                *discover_prompt_injection_events(
                    session_id=session.session_id,
                    stage=BusinessStage.MATERIALS,
                    tool="extract_resume_evidence",
                    material_id="resume_text",
                    text=request.resume_text,
                ),
            ]
            try:
                self.security_event_ledger.record_batch(security_events)
            except (SecurityAuditWriteError, ValueError) as exc:
                def block_for_audit_failure(latest: AgentSession) -> None:
                    latest.stage = BusinessStage.MATERIALS
                    latest.run_status = RunStatus.BLOCKED
                    latest.state_version += 1
                    self._append_event(
                        latest,
                        stage=BusinessStage.MATERIALS,
                        status=TraceStatus.FAILED,
                        message="安全事件无法形成结构化审计记录，材料未提交。",
                    )

                self.repository.update_atomic(session.session_id, block_for_audit_failure)
                raise AgentServiceError(
                    "security_audit_failed",
                    "安全事件审计失败，受影响材料没有进入 Agent 状态。",
                    500,
                ) from exc
            session.security_events = self.security_event_ledger.for_session(session.session_id)
            next_material_version = (session.materials.version + 1) if session.materials else 1
            invalidated = any(
                (
                    session.requirements,
                    session.evidence,
                    session.matches,
                    session.initial_score,
                    session.clarification,
                    session.clarified_matches,
                    session.clarified_score,
                    session.optimization_plan,
                    session.optimization_decisions,
                    session.resume_drafts,
                    session.current_resume_draft_id,
                    session.review_reports,
                    session.coverage_score,
                    session.automatic_repair_used,
                    session.defense_packs,
                    session.approved_resume_version,
                    session.final_output,
                )
            )
            session.materials = MaterialBundle(
                version=next_material_version,
                job_description=request.job_description.strip(),
                resume_text=request.resume_text.strip(),
                synthetic=True,
            )
            session.requirements = None
            session.evidence = None
            session.matches = None
            session.initial_score = None
            session.clarification = None
            session.clarified_matches = None
            session.clarified_score = None
            session.optimization_plan = None
            session.optimization_decisions = None
            session.resume_drafts = []
            session.current_resume_draft_id = None
            session.review_reports = []
            session.coverage_score = None
            session.automatic_repair_used = False
            session.defense_packs = []
            session.approved_resume_version = None
            session.final_output = None
            session.stage = BusinessStage.MATERIALS
            session.run_status = RunStatus.RUNNING
            session.state_version += 1
            session.last_checkpoint = BusinessStage.MATERIALS
            self._append_event(
                session,
                stage=BusinessStage.MATERIALS,
                status=TraceStatus.SUCCEEDED,
                message=(
                    "合成材料已提交；旧的下游要求、证据、匹配和评分已失效。"
                    if invalidated
                    else "合成 JD 与简历文本已通过 M1 输入门禁。"
                ),
            )
            if security_events:
                self._append_event(
                    session,
                    stage=BusinessStage.MATERIALS,
                    status=TraceStatus.INFO,
                    message=(
                        f"已记录 {len(security_events)} 个结构化安全事件；"
                        "可疑原文仅保留在材料来源中，未复制到审计摘要。"
                    ),
                )
            session = self.repository.save_if_version(
                session,
                expected_version=input_version,
            )

            return self._run_tool(
                session,
                tool_name="extract_job_requirements",
                stage=BusinessStage.REQUIREMENTS,
                operation=lambda: self.model.extract_job_requirements(
                    session.materials.job_description,
                    session.materials.version,
                ),
                gate=lambda proposal: validate_requirement_proposal(
                    proposal,
                    session.materials.job_description,
                ),
                commit=lambda working, proposal: self._commit_requirements(working, proposal),
            )

    def confirm_requirements(
        self,
        session_id: str,
        request: ConfirmRequirementsRequest,
    ) -> AgentSession:
        with self._operation_lock:
            session = self.repository.get(session_id)
            input_version = session.state_version
            if not session.materials or not session.requirements:
                raise AgentServiceError("requirements_missing", "当前会话没有待确认的岗位要求。", 409)
            if session.stage != BusinessStage.REQUIREMENTS or session.run_status != RunStatus.WAITING_USER:
                raise AgentServiceError("invalid_transition", "当前状态不能确认岗位要求。", 409)
            if request.requirement_version != session.requirements.version:
                raise AgentServiceError("stale_version", "岗位要求版本已变化，请刷新后重新确认。", 409)
            expected = {item.requirement_id for item in session.requirements.requirements}
            accepted = set(request.accepted_requirement_ids)
            if accepted != expected or len(request.accepted_requirement_ids) != len(accepted):
                raise AgentServiceError(
                    "incomplete_confirmation",
                    "M1 必须明确确认当前要求集合中的全部项目；不能用部分选择暗示确认。",
                    422,
                )

            session.requirements.confirmed = True
            session.run_status = RunStatus.RUNNING
            session.state_version += 1
            self._append_event(
                session,
                stage=BusinessStage.REQUIREMENTS,
                status=TraceStatus.SUCCEEDED,
                message=f"用户已确认岗位要求版本 v{session.requirements.version}。",
            )
            session = self.repository.save_if_version(
                session,
                expected_version=input_version,
            )

            session = self._run_tool(
                session,
                tool_name="extract_resume_evidence",
                stage=BusinessStage.EVIDENCE,
                operation=lambda: self.model.extract_resume_evidence(
                    session.materials.resume_text,
                    session.materials.version,
                ),
                gate=lambda proposal: validate_evidence_proposal(
                    proposal,
                    session.materials.resume_text,
                ),
                commit=lambda working, proposal: self._commit_evidence(working, proposal),
            )
            if session.run_status == RunStatus.BLOCKED:
                return session

            session = self._run_tool(
                session,
                tool_name="match_requirements_to_evidence",
                stage=BusinessStage.INITIAL_MATCH,
                operation=lambda: match_requirements_to_evidence(
                    session.requirements,
                    session.evidence,
                    version=session.state_version + 1,
                ),
                gate=lambda proposal: validate_match_proposal(
                    proposal,
                    session.requirements,
                    session.evidence,
                ),
                commit=lambda working, proposal: self._commit_matches(working, proposal),
            )
            if session.run_status == RunStatus.BLOCKED:
                return session

            session = self._run_tool(
                session,
                tool_name="calculate_match_score",
                stage=BusinessStage.INITIAL_MATCH,
                operation=lambda: calculate_match_score(
                    session.requirements,
                    session.evidence,
                    session.matches,
                    policy_version=session.score_policy_version,
                ),
                gate=lambda proposal: validate_score_proposal(
                    proposal,
                    session.requirements,
                    session.evidence,
                    session.matches,
                    expected_policy_version=session.score_policy_version,
                ),
                commit=lambda working, proposal: self._commit_score(working, proposal),
            )
            return session

    def start_clarification(self, session_id: str) -> AgentSession:
        with self._operation_lock:
            session = self.repository.get(session_id)
            if (
                session.stage != BusinessStage.INITIAL_MATCH
                or session.run_status != RunStatus.WAITING_USER
            ):
                raise AgentServiceError(
                    "invalid_transition",
                    "只有完成初始匹配后才能开始澄清。",
                    409,
                )
            if not all((session.requirements, session.evidence, session.matches, session.initial_score)):
                raise AgentServiceError(
                    "initial_match_missing",
                    "开始澄清所需的要求、证据、匹配或初始评分不完整。",
                    409,
                )
            if session.clarification is not None:
                raise AgentServiceError(
                    "clarification_already_started",
                    "当前会话已经开始澄清，不能重复创建第一轮问题。",
                    409,
                )

            gaps = self._build_clarification_gaps(session)
            history_index = self._build_clarification_history_index(session)
            question_budget = question_budget_for(
                policy_version=session.clarification_policy_version,
                already_asked_count=len(history_index.asked_question_ids),
            )
            session = self._run_tool(
                session,
                tool_name="generate_clarification_questions",
                stage=BusinessStage.CLARIFICATION,
                operation=lambda: generate_clarification_questions(
                    gaps,
                    round_number=1,
                    version=1,
                    match_version=session.matches.version,
                    policy_version=session.clarification_policy_version,
                    history_index=history_index,
                    question_budget=question_budget,
                ),
                gate=lambda proposal: validate_clarification_question_proposal(
                    proposal,
                    session.requirements,
                    session.evidence,
                    session.matches,
                    eligible_gaps=gaps,
                    history_index=history_index,
                    question_budget=question_budget,
                    expected_policy_version=session.clarification_policy_version,
                    expected_round_number=1,
                    expected_version=1,
                ),
                commit=lambda working, proposal: self._commit_question_set(working, proposal),
            )
            if session.run_status == RunStatus.BLOCKED:
                return session
            if session.clarification and session.clarification.completed:
                session = self._refresh_clarified_results(session)
                if session.run_status == RunStatus.BLOCKED:
                    return session
                return self._mark_clarification_complete(
                    session,
                    session.clarification.stop_reason or "当前没有需要澄清的高价值缺口。",
                )
            return session

    def submit_clarification_round(
        self,
        session_id: str,
        request: SubmitClarificationRoundRequest,
    ) -> AgentSession:
        with self._operation_lock:
            session = self.repository.get(session_id)
            ledger = session.clarification
            if (
                session.stage != BusinessStage.CLARIFICATION
                or session.run_status != RunStatus.WAITING_USER
                or ledger is None
                or ledger.completed
            ):
                raise AgentServiceError(
                    "invalid_transition",
                    "当前没有等待提交的澄清轮次。",
                    409,
                )
            summarized_rounds = {summary.round_number for summary in ledger.round_summaries}
            active_sets = [
                question_set
                for question_set in ledger.question_sets
                if question_set.round_number not in summarized_rounds
            ]
            if len(active_sets) != 1 or not active_sets[0].questions:
                raise AgentServiceError(
                    "clarification_round_missing",
                    "当前澄清账本没有唯一的待回答问题集。",
                    409,
                )
            question_set = active_sets[0]
            if request.question_set_version != question_set.version:
                raise AgentServiceError(
                    "stale_version",
                    "澄清问题版本已经变化，请刷新后重新回答。",
                    409,
                )
            expected_question_ids = {question.question_id for question in question_set.questions}
            submitted_question_ids = {answer.question_id for answer in request.answers}
            skipped_question_ids = set(request.skipped_question_ids)
            if submitted_question_ids | skipped_question_ids != expected_question_ids:
                raise AgentServiceError(
                    "incomplete_clarification_round",
                    "整轮提交必须为当前问题集中的每个问题选择回答或暂时跳过。",
                    422,
                )

            question_by_id = {question.question_id: question for question in question_set.questions}
            all_questions = {
                question.question_id: question
                for existing_set in ledger.question_sets
                for question in existing_set.questions
            }
            created_at = datetime.now(timezone.utc)
            answer_events: list[ClarificationAnswerEvent] = []
            disposition_events = [
                ClarificationDispositionEvent(
                    event_id=stable_id(
                        "clarification-disposition",
                        ledger.version + 1,
                        question_id,
                        ClarificationDispositionKind.SKIPPED.value,
                    ),
                    question_id=question_id,
                    requirement_id=question_by_id[question_id].requirement_id,
                    kind=ClarificationDispositionKind.SKIPPED,
                    created_at=created_at,
                )
                for question_id in request.skipped_question_ids
            ]
            validations: list[UserEvidenceValidation] = []
            for answer_input in request.answers:
                question = question_by_id[answer_input.question_id]
                event = ClarificationAnswerEvent(
                    event_id=stable_id(
                        "answer",
                        ledger.version + 1,
                        question.question_id,
                        answer_input.experience_level.value,
                        answer_input.raw_text,
                    ),
                    question_id=question.question_id,
                    kind=AnswerEventKind.SUBMITTED,
                    experience_level=answer_input.experience_level,
                    raw_text=answer_input.raw_text,
                    details=answer_input.details,
                    created_at=created_at,
                )
                potential_conflicts = [
                    existing_event
                    for existing_event in ledger.answer_events
                    if all_questions[existing_event.question_id].requirement_id
                    == question.requirement_id
                ]
                validation = validate_user_evidence(
                    question,
                    event,
                    created_at=created_at,
                    potential_conflicts=potential_conflicts,
                )
                validate_user_evidence_proposal(validation, question, event)
                answer_events.append(event)
                validations.append(validation)

            summary = self._summarize_round(
                question_set,
                answer_events,
                validations,
                skipped_question_ids=request.skipped_question_ids,
            )
            candidate_ledger = ClarificationLedger(
                version=ledger.version + 1,
                question_sets=ledger.question_sets,
                answer_events=ledger.answer_events + answer_events,
                disposition_events=ledger.disposition_events + disposition_events,
                validations=ledger.validations + validations,
                round_summaries=ledger.round_summaries + [summary],
            )
            input_version = session.state_version
            session.clarification = candidate_ledger
            session.run_status = RunStatus.RUNNING
            session.state_version += 1
            session.budget.tool_calls += len(validations)
            self._append_event(
                session,
                stage=BusinessStage.CLARIFICATION,
                status=TraceStatus.SUCCEEDED,
                tool="validate_user_evidence",
                message=(
                    f"第 {question_set.round_number} 轮已原子提交："
                    f"验证 {len(validations)} 个回答，记录 {len(disposition_events)} 个暂时跳过。"
                ),
            )
            session = self.repository.save_if_version(
                session,
                expected_version=input_version,
            )

            session = self._refresh_clarified_results(session)
            if session.run_status == RunStatus.BLOCKED:
                return session
            if any(validation.status == EvidenceValidationStatus.CONFLICT for validation in validations):
                return self._wait_for_conflict_resolution(session)
            if question_set.round_number >= 2:
                return self._mark_clarification_complete(
                    session,
                    "已经完成最多两轮澄清，不再继续追问。",
                )

            next_gaps = self._build_next_round_gaps(session, question_set, validations)
            if not next_gaps:
                return self._mark_clarification_complete(
                    session,
                    "高重要度要求已经归类，继续追问的信息增益较低。",
                )

            assert session.requirements is not None
            assert session.evidence is not None
            assert session.clarified_matches is not None
            history_index = self._build_clarification_history_index(session)
            question_budget = question_budget_for(
                policy_version=session.clarification_policy_version,
                already_asked_count=len(history_index.asked_question_ids),
            )
            return self._run_tool(
                session,
                tool_name="generate_clarification_questions",
                stage=BusinessStage.CLARIFICATION,
                operation=lambda: generate_clarification_questions(
                    next_gaps,
                    round_number=2,
                    version=2,
                    match_version=session.clarified_matches.version,
                    policy_version=session.clarification_policy_version,
                    history_index=history_index,
                    question_budget=question_budget,
                ),
                gate=lambda proposal: validate_clarification_question_proposal(
                    proposal,
                    session.requirements,
                    session.evidence,
                    session.clarified_matches,
                    session.clarification,
                    eligible_gaps=next_gaps,
                    history_index=history_index,
                    question_budget=question_budget,
                    expected_policy_version=session.clarification_policy_version,
                    expected_round_number=2,
                    expected_version=2,
                ),
                commit=lambda working, proposal: self._commit_question_set(working, proposal),
            )

    def reopen_clarification_question(
        self,
        session_id: str,
        request: ReopenClarificationQuestionRequest,
    ) -> AgentSession:
        with self._operation_lock:
            session = self.repository.get(session_id)
            ledger = session.clarification
            if (
                session.stage != BusinessStage.CLARIFICATION
                or session.run_status != RunStatus.WAITING_USER
                or ledger is None
                or not ledger.completed
                or session.optimization_plan is not None
            ):
                raise AgentServiceError(
                    "invalid_transition",
                    "只有已完成澄清、尚未进入优化计划的会话才能重新打开问题。",
                    409,
                )
            if request.expected_state_version != session.state_version:
                raise StaleStateError("澄清状态已经变化，请刷新后重新操作。")

            questions = {
                question.question_id: question
                for question_set in ledger.question_sets
                for question in question_set.questions
            }
            question = questions.get(request.question_id)
            if question is None:
                raise AgentServiceError(
                    "clarification_question_missing",
                    "要重新打开的问题不属于当前澄清账本。",
                    422,
                )
            latest = self._latest_clarification_dispositions(ledger)
            if latest.get(question.question_id) != ClarificationDispositionKind.SKIPPED:
                raise AgentServiceError(
                    "clarification_question_not_skipped",
                    "只有当前仍处于暂时跳过状态的问题才能重新打开。",
                    409,
                )

            created_at = datetime.now(timezone.utc)
            disposition = ClarificationDispositionEvent(
                event_id=stable_id(
                    "clarification-disposition",
                    ledger.version + 1,
                    question.question_id,
                    ClarificationDispositionKind.REOPENED.value,
                ),
                question_id=question.question_id,
                requirement_id=question.requirement_id,
                kind=ClarificationDispositionKind.REOPENED,
                created_at=created_at,
            )
            input_version = session.state_version
            session.clarification = ClarificationLedger(
                version=ledger.version + 1,
                question_sets=ledger.question_sets,
                answer_events=ledger.answer_events,
                disposition_events=ledger.disposition_events + [disposition],
                validations=ledger.validations,
                round_summaries=ledger.round_summaries,
            )
            session.state_version += 1
            self._append_event(
                session,
                stage=BusinessStage.CLARIFICATION,
                status=TraceStatus.WAITING_USER,
                message="用户重新打开了一个此前暂时跳过的问题；等待补答，不调用模型。",
            )
            return self.repository.save_if_version(
                session,
                expected_version=input_version,
            )

    def submit_reopened_clarification_answer(
        self,
        session_id: str,
        request: SubmitReopenedClarificationAnswerRequest,
    ) -> AgentSession:
        with self._operation_lock:
            session = self.repository.get(session_id)
            ledger = session.clarification
            if (
                session.stage != BusinessStage.CLARIFICATION
                or session.run_status != RunStatus.WAITING_USER
                or ledger is None
                or ledger.completed
                or session.optimization_plan is not None
            ):
                raise AgentServiceError(
                    "invalid_transition",
                    "当前没有等待补答的重新打开问题。",
                    409,
                )
            if request.expected_state_version != session.state_version:
                raise StaleStateError("澄清状态已经变化，请刷新后重新补答。")

            questions = {
                question.question_id: question
                for question_set in ledger.question_sets
                for question in question_set.questions
            }
            question = questions.get(request.answer.question_id)
            latest = self._latest_clarification_dispositions(ledger)
            if (
                question is None
                or latest.get(request.answer.question_id)
                != ClarificationDispositionKind.REOPENED
            ):
                raise AgentServiceError(
                    "clarification_question_not_reopened",
                    "补答必须引用当前唯一处于重新打开状态的问题。",
                    409,
                )
            if sum(
                disposition == ClarificationDispositionKind.REOPENED
                for disposition in latest.values()
            ) != 1:
                raise AgentServiceError(
                    "ambiguous_reopened_question",
                    "当前重新打开的问题状态不唯一，请人工检查澄清账本。",
                    409,
                )

            created_at = datetime.now(timezone.utc)
            answer_input = request.answer
            answer_event = ClarificationAnswerEvent(
                event_id=stable_id(
                    "answer",
                    ledger.version + 1,
                    question.question_id,
                    answer_input.experience_level.value,
                    answer_input.raw_text,
                ),
                question_id=question.question_id,
                kind=AnswerEventKind.SUBMITTED,
                experience_level=answer_input.experience_level,
                raw_text=answer_input.raw_text,
                details=answer_input.details,
                created_at=created_at,
            )
            potential_conflicts = [
                existing_event
                for existing_event in ledger.answer_events
                if questions[existing_event.question_id].requirement_id
                == question.requirement_id
            ]
            validation = validate_user_evidence(
                question,
                answer_event,
                created_at=created_at,
                potential_conflicts=potential_conflicts,
            )
            validate_user_evidence_proposal(validation, question, answer_event)
            answered_disposition = ClarificationDispositionEvent(
                event_id=stable_id(
                    "clarification-disposition",
                    ledger.version + 1,
                    question.question_id,
                    ClarificationDispositionKind.ANSWERED.value,
                ),
                question_id=question.question_id,
                requirement_id=question.requirement_id,
                kind=ClarificationDispositionKind.ANSWERED,
                created_at=created_at,
            )

            input_version = session.state_version
            session.clarification = ClarificationLedger(
                version=ledger.version + 1,
                question_sets=ledger.question_sets,
                answer_events=ledger.answer_events + [answer_event],
                disposition_events=ledger.disposition_events + [answered_disposition],
                validations=ledger.validations + [validation],
                round_summaries=ledger.round_summaries,
            )
            session.run_status = RunStatus.RUNNING
            session.state_version += 1
            session.budget.tool_calls += 1
            self._append_event(
                session,
                stage=BusinessStage.CLARIFICATION,
                status=TraceStatus.SUCCEEDED,
                tool="validate_user_evidence",
                message="重新打开的问题已补答并验证；原跳过记录保留在追加式账本中。",
            )
            session = self.repository.save_if_version(
                session,
                expected_version=input_version,
            )
            session = self._refresh_clarified_results(session)
            if session.run_status == RunStatus.BLOCKED:
                return session
            if validation.status == EvidenceValidationStatus.CONFLICT:
                return self._wait_for_conflict_resolution(session)
            return self._mark_clarification_complete(
                session,
                "用户已补答重新打开的问题，澄清结果已重新计算。",
            )

    def generate_optimization_plan(self, session_id: str) -> AgentSession:
        with self._operation_lock:
            session = self.repository.get(session_id)
            if (
                session.stage != BusinessStage.CLARIFICATION
                or session.run_status != RunStatus.WAITING_USER
                or session.clarification is None
                or not session.clarification.completed
            ):
                raise AgentServiceError(
                    "invalid_transition",
                    "只有完成澄清且不存在待处理冲突时才能生成优化计划。",
                    409,
                )
            if not all(
                (
                    session.requirements,
                    session.evidence,
                    session.clarified_matches,
                    session.clarified_score,
                )
            ):
                raise AgentServiceError(
                    "clarified_match_missing",
                    "生成优化计划所需的要求、证据、补证据匹配或评分不完整。",
                    409,
                )
            if session.optimization_plan is not None:
                raise AgentServiceError(
                    "optimization_plan_exists",
                    "当前会话已经生成优化计划，不能静默覆盖。",
                    409,
                )

            available_validations = self._available_user_validations(session)
            return self._run_tool(
                session,
                tool_name="generate_resume_optimization_plan",
                stage=BusinessStage.OPTIMIZATION_PLAN,
                operation=lambda: generate_resume_optimization_plan(
                    session.requirements,
                    session.evidence,
                    session.clarified_matches,
                    available_validations,
                    version=1,
                ),
                gate=lambda proposal: validate_optimization_plan_proposal(
                    proposal,
                    session.requirements,
                    session.evidence,
                    session.clarified_matches,
                    available_validations,
                ),
                commit=lambda working, proposal: self._commit_optimization_plan(
                    working,
                    proposal,
                ),
            )

    def submit_optimization_decisions(
        self,
        session_id: str,
        request: SubmitOptimizationDecisionsRequest,
    ) -> AgentSession:
        with self._operation_lock:
            session = self.repository.get(session_id)
            plan = session.optimization_plan
            ledger = session.optimization_decisions
            if (
                session.stage != BusinessStage.OPTIMIZATION_PLAN
                or session.run_status != RunStatus.WAITING_USER
                or plan is None
                or ledger is None
                or ledger.locked
            ):
                raise AgentServiceError(
                    "invalid_transition",
                    "当前没有可修改决定的未锁定优化计划。",
                    409,
                )
            if request.plan_version != plan.version:
                raise AgentServiceError(
                    "stale_version",
                    "优化计划版本已经变化，请刷新后重新决定。",
                    409,
                )
            action_by_id = {action.change_id: action for action in plan.actions}
            if any(
                decision.change_id not in action_by_id
                for decision in request.decisions
            ):
                raise AgentServiceError(
                    "unknown_optimization_action",
                    "决定引用了当前优化计划之外的动作。",
                    422,
                )

            latest_by_action: dict[str, OptimizationDecisionEvent] = {}
            for event in ledger.events:
                latest_by_action[event.change_id] = event
            created_at = datetime.now(timezone.utc)
            new_events: list[OptimizationDecisionEvent] = []
            for decision in request.decisions:
                action = action_by_id[decision.change_id]
                if (
                    decision.kind == OptimizationDecisionKind.KEEP_ORIGINAL
                    and action.original_text is None
                ):
                    raise AgentServiceError(
                        "original_text_missing",
                        "该动作没有可保留的原文；可以拒绝动作或返回补充证据。",
                        422,
                    )
                if decision.kind == OptimizationDecisionKind.ACCEPTED_WITH_EDIT:
                    allowed_texts = {
                        text
                        for text in (action.original_text, action.proposed_text)
                        if text is not None
                    }
                    if decision.edited_text not in allowed_texts:
                        raise AgentServiceError(
                            "evidence_revalidation_required",
                            "修改文本超出当前来源白名单，必须返回证据验证，不能仅靠方案确认升级为事实。",
                            409,
                        )
                previous = latest_by_action.get(decision.change_id)
                event = OptimizationDecisionEvent(
                    decision_id=stable_id(
                        "decision",
                        plan.version,
                        ledger.version + 1,
                        decision.change_id,
                        decision.kind.value,
                        decision.edited_text or "",
                    ),
                    change_id=decision.change_id,
                    plan_version=plan.version,
                    kind=decision.kind,
                    revision_of_decision_id=(
                        previous.decision_id if previous is not None else None
                    ),
                    edited_text=decision.edited_text,
                    created_at=created_at,
                )
                new_events.append(event)
                latest_by_action[decision.change_id] = event

            candidate = OptimizationDecisionLedger(
                version=ledger.version + 1,
                plan_version=ledger.plan_version,
                action_ids=ledger.action_ids,
                events=ledger.events + new_events,
            )
            input_version = session.state_version
            session.optimization_decisions = candidate
            session.state_version += 1
            self._append_event(
                session,
                stage=BusinessStage.OPTIMIZATION_PLAN,
                status=TraceStatus.SUCCEEDED,
                message=f"已追加保存 {len(new_events)} 个优化动作决定；方案尚未锁定。",
            )
            return self.repository.save_if_version(
                session,
                expected_version=input_version,
            )

    def lock_optimization_plan(
        self,
        session_id: str,
        request: LockOptimizationPlanRequest,
    ) -> AgentSession:
        with self._operation_lock:
            session = self.repository.get(session_id)
            plan = session.optimization_plan
            ledger = session.optimization_decisions
            if (
                session.stage != BusinessStage.OPTIMIZATION_PLAN
                or session.run_status != RunStatus.WAITING_USER
                or plan is None
                or ledger is None
                or ledger.locked
            ):
                raise AgentServiceError(
                    "invalid_transition",
                    "当前没有可锁定的优化计划。",
                    409,
                )
            if request.plan_version != plan.version:
                raise AgentServiceError(
                    "stale_version",
                    "优化计划版本已经变化，不能锁定旧版本。",
                    409,
                )
            latest_by_action: dict[str, OptimizationDecisionEvent] = {}
            for event in ledger.events:
                latest_by_action[event.change_id] = event
            missing = set(ledger.action_ids) - set(latest_by_action)
            if missing:
                raise AgentServiceError(
                    "incomplete_optimization_decisions",
                    "每个优化动作都必须有明确决定后才能锁定整个方案。",
                    422,
                )
            blocking_kinds = {
                OptimizationDecisionKind.PENDING,
                OptimizationDecisionKind.FACT_INACCURATE,
                OptimizationDecisionKind.SUPPLEMENT_EVIDENCE,
            }
            if any(
                event.kind in blocking_kinds for event in latest_by_action.values()
            ):
                raise AgentServiceError(
                    "unresolved_optimization_decisions",
                    "计划仍包含待处理、事实不准确或需要补证据的决定，不能锁定。",
                    422,
                )

            locked_at = datetime.now(timezone.utc)
            candidate = OptimizationDecisionLedger(
                version=ledger.version + 1,
                plan_version=ledger.plan_version,
                action_ids=ledger.action_ids,
                events=ledger.events,
                locked=True,
                locked_decision_ids=[
                    latest_by_action[action_id].decision_id
                    for action_id in ledger.action_ids
                ],
                locked_at=locked_at,
            )
            input_version = session.state_version
            session.optimization_decisions = candidate
            session.state_version += 1
            session.last_checkpoint = BusinessStage.OPTIMIZATION_PLAN
            self._append_event(
                session,
                stage=BusinessStage.OPTIMIZATION_PLAN,
                status=TraceStatus.SUCCEEDED,
                message=f"用户已主动锁定优化方案版本 v{plan.version}。",
            )
            return self.repository.save_if_version(
                session,
                expected_version=input_version,
            )

    def generate_targeted_resume(self, session_id: str) -> AgentSession:
        with self._operation_lock:
            session = self.repository.get(session_id)
            plan = session.optimization_plan
            decisions = session.optimization_decisions
            if (
                session.stage != BusinessStage.OPTIMIZATION_PLAN
                or session.run_status != RunStatus.WAITING_USER
                or plan is None
                or decisions is None
                or not decisions.locked
            ):
                raise AgentServiceError(
                    "invalid_transition",
                    "只有用户主动锁定完整优化方案后才能生成简历草稿。",
                    409,
                )
            if not all((session.materials, session.requirements, session.evidence)):
                raise AgentServiceError(
                    "generation_context_missing",
                    "生成草稿所需的材料、要求或证据不完整。",
                    409,
                )
            if session.resume_drafts or session.current_resume_draft_id is not None:
                raise AgentServiceError(
                    "resume_draft_exists",
                    "当前会话已经存在草稿，不能静默覆盖或借用旧版本状态。",
                    409,
                )

            available_facts = self._build_generation_facts(session)
            created_at = datetime.now(timezone.utc)
            return self._run_tool(
                session,
                tool_name="generate_targeted_resume",
                stage=BusinessStage.RESUME_GENERATION,
                operation=lambda: build_targeted_resume(
                    session.requirements,
                    plan,
                    decisions,
                    available_facts,
                    material_version=session.materials.version,
                    version=1,
                    created_at=created_at,
                ),
                gate=lambda proposal: validate_targeted_resume_proposal(
                    proposal,
                    session.requirements,
                    plan,
                    decisions,
                    available_facts,
                    material_version=session.materials.version,
                ),
                commit=lambda working, proposal: self._commit_resume_draft(
                    working,
                    proposal,
                ),
            )

    def review_resume(self, session_id: str) -> AgentSession:
        with self._operation_lock:
            session = self.repository.get(session_id)
            if (
                session.stage != BusinessStage.RESUME_GENERATION
                or session.run_status != RunStatus.READY
                or session.current_resume_draft_id is None
                or session.final_output is not None
            ):
                raise AgentServiceError(
                    "invalid_transition",
                    "当前没有可进入独立评审的工作草稿。",
                    409,
                )
            draft = self._current_resume_draft(session)
            session = self._run_independent_review(session, draft, review_attempt=1)
            if session.run_status == RunStatus.BLOCKED:
                return session
            report = session.review_reports[-1]

            if any(
                finding.severity == ReviewSeverity.BLOCKER
                for finding in report.findings
            ):
                return self._finish_review_without_final_output(
                    session,
                    blocked=True,
                    message="独立评审发现真实性、来源、安全或确认 Blocker，禁止自动返修和最终输出。",
                )
            nonrepairable_major = any(
                finding.severity == ReviewSeverity.MAJOR
                and not finding.auto_repair_eligible
                for finding in report.findings
            )
            if nonrepairable_major:
                return self._finish_review_without_final_output(
                    session,
                    blocked=False,
                    message="独立评审仍有不能安全自动修复的 Major，等待用户返回证据或优化方案处理。",
                )

            repairable_findings = [
                finding for finding in report.findings
                if finding.auto_repair_eligible
            ]
            if repairable_findings and not session.automatic_repair_used:
                session = self._consume_automatic_repair_budget(session)
                session = self._run_automatic_repair(
                    session,
                    draft,
                    report,
                )
                if session.run_status == RunStatus.BLOCKED:
                    return session
                repaired_draft = self._current_resume_draft(session)
                session = self._run_independent_review(
                    session,
                    repaired_draft,
                    review_attempt=2,
                )
                if session.run_status == RunStatus.BLOCKED:
                    return session
                report = session.review_reports[-1]

            if any(
                finding.severity == ReviewSeverity.BLOCKER
                for finding in report.findings
            ):
                return self._finish_review_without_final_output(
                    session,
                    blocked=True,
                    message="自动返修后的全新盲审仍有 Blocker，禁止最终输出。",
                )
            if any(
                finding.severity == ReviewSeverity.MAJOR
                for finding in report.findings
            ):
                return self._finish_review_without_final_output(
                    session,
                    blocked=False,
                    message="自动返修后的盲审仍有质量型 Major，不能继续自动返修。",
                )
            if not report.final_output_eligible:
                return self._finish_review_without_final_output(
                    session,
                    blocked=True,
                    message="Reviewer 资格结论与当前发现不一致，进入人工接管。",
                )
            return self._run_defense_pack(session, report)

    def edit_resume_draft(
        self,
        session_id: str,
        request: EditResumeDraftRequest,
    ) -> AgentSession:
        with self._operation_lock:
            session = self.repository.get(session_id)
            if (
                session.stage not in {
                    BusinessStage.RESUME_GENERATION,
                    BusinessStage.REVIEW,
                    BusinessStage.FINAL_OUTPUT,
                }
                or session.run_status not in {
                    RunStatus.READY,
                    RunStatus.WAITING_USER,
                    RunStatus.COMPLETED,
                }
                or session.current_resume_draft_id is None
            ):
                raise AgentServiceError(
                    "invalid_transition",
                    "当前状态没有可由用户编辑的简历草稿。",
                    409,
                )
            if request.expected_state_version != session.state_version:
                raise StaleStateError("页面中的草稿状态已经变化，请刷新后再编辑。")

            draft = self._current_resume_draft(session)
            if request.draft_id != draft.draft_id or request.draft_version != draft.version:
                raise StaleStateError("人工编辑绑定的不是当前草稿版本。")

            claim_by_id = {claim.final_claim_id: claim for claim in draft.claims}
            unknown_claim_ids = {
                edit.final_claim_id for edit in request.edits
                if edit.final_claim_id not in claim_by_id
            }
            if unknown_claim_ids:
                raise AgentServiceError(
                    "manual_edit_claim_unknown",
                    "人工编辑引用了当前草稿中不存在的 claim。",
                    409,
                )

            created_at = datetime.now(timezone.utc)
            edit_by_claim_id = {edit.final_claim_id: edit for edit in request.edits}
            changed_claims = []
            new_records = list(draft.manual_edit_records)
            for claim in draft.claims:
                edit = edit_by_claim_id.get(claim.final_claim_id)
                if edit is None or edit.edited_text == claim.final_text:
                    changed_claims.append(claim)
                    continue
                changed_claims.append(
                    claim.model_copy(update={"final_text": edit.edited_text})
                )
                new_records.append(
                    ManualResumeEditRecord(
                        edit_id=stable_id(
                            "manual-resume-edit",
                            draft.draft_id,
                            claim.final_claim_id,
                            edit.edited_text,
                        ),
                        parent_draft_id=draft.draft_id,
                        final_claim_id=claim.final_claim_id,
                        before_text=claim.final_text,
                        after_text=edit.edited_text,
                        created_at=created_at,
                    )
                )
            if len(new_records) == len(draft.manual_edit_records):
                raise AgentServiceError(
                    "manual_edit_no_change",
                    "提交的人工编辑没有改变当前草稿文字。",
                    409,
                )

            changed_by_id = {claim.final_claim_id: claim for claim in changed_claims}
            rendered_text = "\n".join(
                changed_by_id[claim_id].final_text
                for section in draft.sections
                for claim_id in section.claim_ids
            )
            draft_data = draft.model_dump()
            draft_data.update(
                draft_id=stable_id(
                    "resume-draft",
                    "manual",
                    draft.version + 1,
                    draft.draft_id,
                    rendered_text,
                ),
                version=draft.version + 1,
                parent_draft_id=draft.draft_id,
                claims=[claim.model_dump() for claim in changed_claims],
                manual_edit_records=[record.model_dump() for record in new_records],
                repair_attempt=0,
                repair_records=[],
                rendered_text=rendered_text,
                created_at=created_at,
            )
            edited_draft = ResumeDraft.model_validate(draft_data)

            assert session.materials is not None
            assert session.requirements is not None
            assert session.optimization_plan is not None
            assert session.optimization_decisions is not None
            try:
                validate_targeted_resume_proposal(
                    edited_draft,
                    session.requirements,
                    session.optimization_plan,
                    session.optimization_decisions,
                    self._build_generation_facts(session),
                    material_version=session.materials.version,
                )
            except GateViolation as exc:
                raise AgentServiceError(
                    "manual_edit_requires_revalidation",
                    "该文字超出当前来源白名单；MVP 不会猜测它是否真实，请返回证据或优化方案重新确认。",
                    409,
                ) from exc

            working = session.model_copy(deep=True)
            working.resume_drafts.append(edited_draft)
            working.current_resume_draft_id = edited_draft.draft_id
            working.review_reports = []
            working.coverage_score = None
            working.automatic_repair_used = False
            working.defense_packs = []
            working.approved_resume_version = None
            working.final_output = None
            working.stage = BusinessStage.RESUME_GENERATION
            working.run_status = RunStatus.READY
            working.last_checkpoint = BusinessStage.RESUME_GENERATION
            working.state_version += 1
            self._append_event(
                working,
                stage=BusinessStage.RESUME_GENERATION,
                status=TraceStatus.SUCCEEDED,
                message=(
                    "用户人工编辑已创建新的不可变子草稿；旧评审、应答包、批准状态和正式输出资格均未复用。"
                ),
            )
            return self.repository.save_if_version(
                working,
                expected_version=session.state_version,
            )

    def retry_defense_pack(self, session_id: str) -> AgentSession:
        with self._operation_lock:
            session = self.repository.get(session_id)
            if (
                session.stage != BusinessStage.REVIEW
                or session.run_status != RunStatus.WAITING_USER
                or session.approved_resume_version is not None
                or session.final_output is not None
                or session.defense_packs
                or not session.review_reports
                or not session.review_reports[-1].final_output_eligible
            ):
                raise AgentServiceError(
                    "invalid_transition",
                    "当前没有可重试的应答包生成任务。",
                    409,
                )
            return self._run_defense_pack(session, session.review_reports[-1])

    def confirm_final_text(
        self,
        session_id: str,
        request: ConfirmFinalTextRequest,
    ) -> AgentSession:
        with self._operation_lock:
            session = self.repository.get(session_id)
            if (
                session.stage != BusinessStage.REVIEW
                or session.run_status != RunStatus.WAITING_USER
                or session.approved_resume_version is not None
                or session.final_output is not None
                or not session.review_reports
            ):
                raise AgentServiceError(
                    "invalid_transition",
                    "当前没有等待用户确认文字的 Reviewer 通过版本。",
                    409,
                )
            if request.expected_state_version != session.state_version:
                raise StaleStateError("确认页面已经过期，请重新核对当前文字。")

            draft = self._current_resume_draft(session)
            report = session.review_reports[-1]
            coverage_score = session.coverage_score
            defense_pack = session.defense_packs[-1] if session.defense_packs else None
            if (
                request.draft_id != draft.draft_id
                or request.draft_version != draft.version
                or request.review_id != report.review_id
            ):
                raise StaleStateError("最终文字确认没有绑定当前草稿和评审快照。")
            if defense_pack is None:
                if request.defense_pack_id is not None or not request.confirm_without_defense_pack:
                    raise StaleStateError("当前没有有效应答包，必须明确确认安全不完整输出。")
            elif (
                request.defense_pack_id != defense_pack.defense_pack_id
                or request.confirm_without_defense_pack
            ):
                raise StaleStateError("最终文字确认没有绑定当前应答包快照。")
            if (
                not report.final_output_eligible
                or report.draft_id != draft.draft_id
                or coverage_score is None
                or coverage_score.draft_id != draft.draft_id
                or coverage_score.draft_version != draft.version
                or coverage_score.requirement_version != draft.requirement_version
                or coverage_score.review_id != report.review_id
                or coverage_score.policy_version != session.score_policy_version
                or (
                    defense_pack is not None
                    and (
                        defense_pack.draft_id != draft.draft_id
                        or defense_pack.approved_review_id != report.review_id
                    )
                )
            ):
                raise AgentServiceError(
                    "final_confirmation_gate_failed",
                    "当前草稿没有同时通过来源、Reviewer 与应答包绑定门禁。",
                    409,
                )

            confirmed_at = datetime.now(timezone.utc)
            content_sha256 = hashlib.sha256(draft.rendered_text.encode("utf-8")).hexdigest()
            confirmation_id = stable_id(
                "final-text-confirmation",
                draft.draft_id,
                draft.version,
                report.review_id,
                coverage_score.coverage_score_id,
                defense_pack.defense_pack_id if defense_pack else "no-defense-pack",
                content_sha256,
            )
            approved = ApprovedResumeVersion(
                approved_version_id=stable_id(
                    "approved-resume",
                    draft.draft_id,
                    report.review_id,
                    confirmation_id,
                ),
                draft_id=draft.draft_id,
                draft_version=draft.version,
                review_id=report.review_id,
                coverage_score_id=coverage_score.coverage_score_id,
                defense_pack_id=(
                    defense_pack.defense_pack_id if defense_pack is not None else None
                ),
                confirmation_id=confirmation_id,
                content_sha256=content_sha256,
                approved_at=confirmed_at,
            )

            working = session.model_copy(deep=True)
            working.approved_resume_version = approved
            working.final_output = FinalOutputBundle(
                final_output_id=stable_id(
                    "final-output",
                    approved.approved_version_id,
                    coverage_score.coverage_score_id,
                    defense_pack.defense_pack_id if defense_pack else "no-defense-pack",
                ),
                approved_version_id=approved.approved_version_id,
                coverage_score_id=coverage_score.coverage_score_id,
                defense_pack_id=(
                    defense_pack.defense_pack_id if defense_pack is not None else None
                ),
                complete=defense_pack is not None,
                incomplete_reason=(
                    None
                    if defense_pack is not None
                    else "独立 Reviewer 已通过，但应答包生成失败或尚未成功；用户明确接受安全不完整输出。"
                ),
                created_at=confirmed_at,
            )
            working.stage = BusinessStage.FINAL_OUTPUT
            working.run_status = RunStatus.COMPLETED
            working.last_checkpoint = BusinessStage.FINAL_OUTPUT
            working.state_version += 1
            self._append_event(
                working,
                stage=BusinessStage.FINAL_OUTPUT,
                status=TraceStatus.SUCCEEDED,
                message="用户已确认当前草稿的最终文字；批准版本已绑定草稿、Reviewer 与应答包快照。",
            )
            return self.repository.save_if_version(
                working,
                expected_version=session.state_version,
            )

    def export_resume_pdf(
        self,
        session_id: str,
        request: PdfExportRequest,
    ) -> tuple[AgentSession, bytes, str]:
        with self._operation_lock:
            session = self.repository.get(session_id)
            if request.expected_state_version != session.state_version:
                raise StaleStateError("PDF 导出请求基于旧状态，请刷新后重试。")
            draft = self._current_resume_draft(session)
            if request.draft_id != draft.draft_id or request.draft_version != draft.version:
                raise StaleStateError("PDF 导出没有绑定当前草稿版本。")

            approved_version_id: str | None = None
            review_id: str | None = None
            if request.mode == PdfExportMode.FORMAL:
                approved = session.approved_resume_version
                final_output = session.final_output
                coverage_score = session.coverage_score
                if (
                    session.stage != BusinessStage.FINAL_OUTPUT
                    or session.run_status != RunStatus.COMPLETED
                    or approved is None
                    or final_output is None
                    or coverage_score is None
                    or approved.draft_id != draft.draft_id
                    or approved.draft_version != draft.version
                    or coverage_score.draft_id != draft.draft_id
                    or coverage_score.draft_version != draft.version
                    or coverage_score.review_id != approved.review_id
                    or approved.coverage_score_id != coverage_score.coverage_score_id
                    or final_output.coverage_score_id != coverage_score.coverage_score_id
                    or approved.content_sha256
                    != hashlib.sha256(draft.rendered_text.encode("utf-8")).hexdigest()
                ):
                    raise AgentServiceError(
                        "formal_pdf_not_eligible",
                        "正式 PDF 只允许导出用户已确认且仍与 Reviewer 结果绑定的当前版本。",
                        409,
                    )
                approved_version_id = approved.approved_version_id
                review_id = approved.review_id
            else:
                latest_report = session.review_reports[-1] if session.review_reports else None
                has_known_blocker = bool(
                    latest_report
                    and any(
                        finding.severity == ReviewSeverity.BLOCKER
                        for finding in latest_report.findings
                    )
                )
                if session.run_status == RunStatus.BLOCKED or has_known_blocker:
                    raise AgentServiceError(
                        "unreviewed_pdf_blocked",
                        "已知真实性、来源、安全或确认 Blocker 的草稿不能导出。",
                        409,
                    )

            pdf_bytes = render_text_layer_a4_pdf(
                draft.rendered_text,
                request.settings,
                unreviewed=request.mode == PdfExportMode.UNREVIEWED,
            )
            created_at = datetime.now(timezone.utc)
            pdf_sha256 = hashlib.sha256(pdf_bytes).hexdigest()
            record = PdfExportRecord(
                export_id=stable_id(
                    "pdf-export",
                    request.mode.value,
                    draft.draft_id,
                    pdf_sha256,
                    created_at.isoformat(),
                ),
                mode=request.mode,
                draft_id=draft.draft_id,
                draft_version=draft.version,
                approved_version_id=approved_version_id,
                review_id=review_id,
                pdf_sha256=pdf_sha256,
                render_policy_version=RENDER_POLICY_VERSION,
                settings=request.settings,
                created_at=created_at,
            )
            working = session.model_copy(deep=True)
            working.pdf_exports.append(record)
            working.state_version += 1
            self._append_event(
                working,
                stage=session.stage,
                status=TraceStatus.SUCCEEDED,
                message=(
                    "已导出绑定批准版本的文字层 A4 PDF。"
                    if request.mode == PdfExportMode.FORMAL
                    else "用户已明确导出带未复审标记的文字层 A4 草稿 PDF。"
                ),
            )
            saved = self.repository.save_if_version(
                working,
                expected_version=session.state_version,
            )
            filename = (
                f"agent-approved-resume-v{draft.version}.pdf"
                if request.mode == PdfExportMode.FORMAL
                else f"UNREVIEWED-resume-draft-v{draft.version}.pdf"
            )
            return saved, pdf_bytes, filename

    @staticmethod
    def _current_resume_draft(session: AgentSession) -> ResumeDraft:
        current = next(
            (
                draft
                for draft in reversed(session.resume_drafts)
                if draft.draft_id == session.current_resume_draft_id
            ),
            None,
        )
        if current is None:
            raise AgentServiceError(
                "resume_draft_missing",
                "当前草稿标识没有对应的不可变草稿版本。",
                409,
            )
        return current

    @staticmethod
    def _build_review_snapshot(draft: ResumeDraft) -> ReviewResumeSnapshot:
        return ReviewResumeSnapshot(
            draft_id=draft.draft_id,
            draft_version=draft.version,
            rendered_text=draft.rendered_text,
            sections=draft.sections,
            claims=[
                ReviewClaimSnapshot(
                    final_claim_id=claim.final_claim_id,
                    section_id=claim.section_id,
                    final_text=claim.final_text,
                    source_evidence=claim.source_evidence,
                    related_requirement_ids=claim.related_requirement_ids,
                    user_confirmed=claim.user_confirmed,
                    high_risk=claim.high_risk,
                    factual_support=claim.factual_support,
                    articulation_readiness=claim.articulation_readiness,
                    defensibility_status=claim.defensibility_status,
                )
                for claim in draft.claims
            ],
        )

    def _run_independent_review(
        self,
        session: AgentSession,
        draft: ResumeDraft,
        *,
        review_attempt: int,
    ) -> AgentSession:
        assert session.materials is not None
        assert session.requirements is not None
        assert session.optimization_plan is not None
        assert session.optimization_decisions is not None
        snapshot = self._build_review_snapshot(draft)
        facts = self._build_generation_facts(session)
        score_policy = get_match_score_policy(session.score_policy_version)
        metrics = calculate_resume_rule_metrics(
            draft,
            session.requirements,
            visibility_position_discounts=(
                score_policy.visibility_position_discounts
            ),
        )
        created_at = datetime.now(timezone.utc)

        def operation() -> ReviewToolResult:
            validate_targeted_resume_proposal(
                draft,
                session.requirements,
                session.optimization_plan,
                session.optimization_decisions,
                facts,
                material_version=session.materials.version,
            )
            return self.review_tool(
                phase=ReviewToolPhase.REVIEW,
                job_description=session.materials.job_description,
                requirements=session.requirements,
                resume_snapshot=snapshot,
                available_facts=facts,
                rule_metrics=metrics,
                review_attempt=review_attempt,
                created_at=created_at,
            )

        reviewed = self._run_tool(
            session,
            tool_name="review_resume_and_generate_defense_pack.review",
            stage=BusinessStage.REVIEW,
            operation=operation,
            gate=lambda proposal: validate_review_tool_result(
                proposal,
                expected_phase=ReviewToolPhase.REVIEW,
                resume_snapshot=snapshot,
                requirements=session.requirements,
                available_facts=facts,
                rule_metrics=metrics,
                review_attempt=review_attempt,
            ),
            commit=lambda working, proposal: self._commit_review_report(
                working,
                proposal,
            ),
        )
        if reviewed.run_status == RunStatus.BLOCKED:
            return reviewed
        return self._run_resume_coverage_score(
            reviewed,
            reviewed.review_reports[-1],
        )

    def _run_resume_coverage_score(
        self,
        session: AgentSession,
        report: ReviewReport,
    ) -> AgentSession:
        assert session.requirements is not None
        requirement_version = session.requirements.version
        return self._run_tool(
            session,
            tool_name="calculate_match_score.optimized_coverage",
            stage=BusinessStage.REVIEW,
            operation=lambda: calculate_resume_coverage_score(
                rule_metrics=report.rule_metrics,
                draft_version=report.draft_version,
                requirement_version=requirement_version,
                review_id=report.review_id,
                policy_version=session.score_policy_version,
            ),
            gate=lambda proposal: validate_resume_coverage_score_proposal(
                proposal,
                report=report,
                requirement_version=requirement_version,
                expected_policy_version=session.score_policy_version,
            ),
            commit=self._commit_resume_coverage_score,
        )

    def _consume_automatic_repair_budget(self, session: AgentSession) -> AgentSession:
        if session.automatic_repair_used:
            raise AgentServiceError(
                "repair_budget_exhausted",
                "当前简历生成版本已经使用过一次自动返修。",
                409,
            )
        input_version = session.state_version
        session.automatic_repair_used = True
        session.state_version += 1
        self._append_event(
            session,
            stage=BusinessStage.REVIEW,
            status=TraceStatus.INFO,
            tool="repair_resume_draft",
            message="自动返修调用开始；当前生成版本的一次返修额度已消耗。",
        )
        return self.repository.save_if_version(
            session,
            expected_version=input_version,
        )

    def _run_automatic_repair(
        self,
        session: AgentSession,
        draft: ResumeDraft,
        report: ReviewReport,
    ) -> AgentSession:
        assert session.materials is not None
        assert session.requirements is not None
        assert session.optimization_plan is not None
        assert session.optimization_decisions is not None
        facts = self._build_generation_facts(session)
        created_at = datetime.now(timezone.utc)
        return self._run_tool(
            session,
            tool_name="repair_resume_draft",
            stage=BusinessStage.RESUME_GENERATION,
            operation=lambda: self.repair_tool(
                draft,
                report.findings,
                created_at=created_at,
            ),
            gate=lambda proposal: validate_targeted_resume_proposal(
                proposal,
                session.requirements,
                session.optimization_plan,
                session.optimization_decisions,
                facts,
                material_version=session.materials.version,
            ),
            commit=lambda working, proposal: self._commit_repaired_draft(
                working,
                proposal,
            ),
        )

    def _run_defense_pack(
        self,
        session: AgentSession,
        approved_report: ReviewReport,
    ) -> AgentSession:
        assert session.materials is not None
        assert session.requirements is not None
        draft = self._current_resume_draft(session)
        snapshot = self._build_review_snapshot(draft)
        facts = self._build_generation_facts(session)
        created_at = datetime.now(timezone.utc)
        result = self._run_tool(
            session,
            tool_name="review_resume_and_generate_defense_pack.defense_pack",
            stage=BusinessStage.REVIEW,
            operation=lambda: self.review_tool(
                phase=ReviewToolPhase.DEFENSE_PACK,
                job_description=session.materials.job_description,
                requirements=session.requirements,
                resume_snapshot=snapshot,
                available_facts=facts,
                approved_review_id=approved_report.review_id,
                created_at=created_at,
            ),
            gate=lambda proposal: validate_review_tool_result(
                proposal,
                expected_phase=ReviewToolPhase.DEFENSE_PACK,
                resume_snapshot=snapshot,
                requirements=session.requirements,
                available_facts=facts,
                approved_report=approved_report,
            ),
            commit=lambda working, proposal: self._commit_defense_pack(
                working,
                proposal,
            ),
        )
        if (
            result.run_status == RunStatus.BLOCKED
            and not result.defense_packs
            and result.review_reports
            and result.review_reports[-1].review_id == approved_report.review_id
            and approved_report.final_output_eligible
        ):
            input_version = result.state_version
            result.run_status = RunStatus.WAITING_USER
            result.stage = BusinessStage.REVIEW
            result.last_checkpoint = BusinessStage.REVIEW
            result.state_version += 1
            self._append_event(
                result,
                stage=BusinessStage.REVIEW,
                status=TraceStatus.WAITING_USER,
                tool="review_resume_and_generate_defense_pack.defense_pack",
                message=(
                    "应答包生成失败没有反向否定已通过的简历评审；用户可重试，或明确接受缺少应答包的安全不完整输出。"
                ),
            )
            return self.repository.save_if_version(
                result,
                expected_version=input_version,
            )
        return result

    def _finish_review_without_final_output(
        self,
        session: AgentSession,
        *,
        blocked: bool,
        message: str,
    ) -> AgentSession:
        input_version = session.state_version
        session.stage = BusinessStage.REVIEW
        session.run_status = RunStatus.BLOCKED if blocked else RunStatus.WAITING_USER
        session.state_version += 1
        session.last_checkpoint = BusinessStage.REVIEW
        self._append_event(
            session,
            stage=BusinessStage.REVIEW,
            status=TraceStatus.FAILED if blocked else TraceStatus.WAITING_USER,
            message=message,
        )
        return self.repository.save_if_version(
            session,
            expected_version=input_version,
        )

    @classmethod
    def _build_generation_facts(cls, session: AgentSession) -> list[GenerationFact]:
        assert session.materials is not None
        assert session.evidence is not None
        assert session.optimization_plan is not None
        assert session.optimization_decisions is not None
        latest_decision_by_action: dict[str, OptimizationDecisionEvent] = {}
        for event in session.optimization_decisions.events:
            latest_decision_by_action[event.change_id] = event
        accepted_kinds = {
            OptimizationDecisionKind.ACCEPTED,
            OptimizationDecisionKind.ACCEPTED_WITH_EDIT,
        }
        high_risk_confirmation_kinds = accepted_kinds | {
            OptimizationDecisionKind.KEEP_ORIGINAL,
        }
        high_risk_actions = [
            action
            for action in session.optimization_plan.actions
            if any(
                is_high_risk_claim_text(evidence.claim)
                for evidence in session.evidence.evidences
                if evidence.evidence_id in action.supporting_evidence_ids
            )
        ]
        base_high_risk = is_high_risk_claim_text(session.materials.resume_text)
        base_high_risk_confirmed = (
            base_high_risk
            and bool(high_risk_actions)
            and all(
                latest_decision_by_action[action.change_id].kind
                in high_risk_confirmation_kinds
                for action in high_risk_actions
            )
        )
        if base_high_risk and not base_high_risk_confirmed:
            raise AgentServiceError(
                "high_risk_confirmation_missing",
                "原始简历包含未确认的高风险表述，不能进入生成白名单。",
                409,
            )
        accepted_source_ids = {
            source_id
            for action in session.optimization_plan.actions
            if latest_decision_by_action[action.change_id].kind in accepted_kinds
            for source_id in action.supporting_evidence_ids
        }
        facts = [
            GenerationFact(
                source_type=FactSourceType.RESUME_MATERIAL,
                source_id=stable_id("resume-material", session.materials.version),
                source_text=session.materials.resume_text,
                support_scope="用户提交的原始简历基线，生成阶段默认完整保留。",
                factual_support=FactualSupport.FULL,
                max_wording_strength=3,
                user_confirmed=base_high_risk_confirmed,
                high_risk=base_high_risk,
            )
        ]
        for evidence in session.evidence.evidences:
            evidence_high_risk = is_high_risk_claim_text(evidence.claim)
            evidence_actions = [
                action
                for action in session.optimization_plan.actions
                if evidence.evidence_id in action.supporting_evidence_ids
            ]
            evidence_confirmed = (
                evidence_high_risk
                and bool(evidence_actions)
                and all(
                    latest_decision_by_action[action.change_id].kind
                    in high_risk_confirmation_kinds
                    for action in evidence_actions
                )
            )
            if evidence_high_risk and not evidence_confirmed:
                continue
            facts.append(
                GenerationFact(
                    source_type=FactSourceType.RESUME_EVIDENCE,
                    source_id=evidence.evidence_id,
                    source_text=evidence.claim,
                    support_scope="原始简历中带位置引用的明确陈述。",
                    factual_support=FactualSupport.FULL,
                    max_wording_strength=3,
                    user_confirmed=evidence_confirmed,
                    high_risk=evidence_high_risk,
                )
            )
        for validation in cls._available_user_validations(session):
            for claim in validation.supported_claims:
                if claim.claim_id not in accepted_source_ids:
                    continue
                facts.append(
                    GenerationFact(
                        source_type=FactSourceType.USER_ANSWER,
                        source_id=claim.claim_id,
                        source_text=claim.text,
                        support_scope=claim.support_scope,
                        factual_support=(
                            FactualSupport.FULL
                            if validation.status == EvidenceValidationStatus.SUPPORTED
                            else FactualSupport.PARTIAL
                        ),
                        max_wording_strength=(
                            3
                            if validation.status == EvidenceValidationStatus.SUPPORTED
                            else 2
                        ),
                        user_confirmed=True,
                        high_risk=False,
                    )
                )
        return facts

    @staticmethod
    def _available_user_validations(
        session: AgentSession,
    ) -> list[UserEvidenceValidation]:
        if session.clarification is None:
            return []
        available: list[UserEvidenceValidation] = []
        for validation in session.clarification.validations:
            if validation.status not in {
                EvidenceValidationStatus.SUPPORTED,
                EvidenceValidationStatus.PARTIALLY_SUPPORTED,
            }:
                continue
            safe_claims = [
                claim
                for claim in validation.supported_claims
                if not claim.user_confirmation_required
            ]
            if safe_claims:
                available.append(
                    validation.model_copy(
                        update={"supported_claims": safe_claims},
                        deep=True,
                    )
                )
        return available

    @staticmethod
    def _build_clarification_history_index(
        session: AgentSession,
    ) -> ClarificationHistoryIndex:
        ledger = session.clarification
        if ledger is None:
            return ClarificationHistoryIndex()
        questions = [
            question
            for question_set in ledger.question_sets
            for question in question_set.questions
        ]
        question_by_id = {
            question.question_id: question for question in questions
        }
        resolved_question_ids = [
            question_id
            for summary in ledger.round_summaries
            for question_id in summary.resolved_question_ids
        ]
        latest_dispositions = AgentCoordinator._latest_clarification_dispositions(
            ledger
        )
        return ClarificationHistoryIndex(
            asked_question_ids=[
                question.question_id for question in questions
            ],
            asked_requirement_ids=list(dict.fromkeys(
                question.requirement_id for question in questions
            )),
            followed_up_question_ids=list(dict.fromkeys(
                question.follow_up_of_question_id
                for question in questions
                if question.follow_up_of_question_id is not None
            )),
            resolved_requirement_ids=list(dict.fromkeys(
                question_by_id[question_id].requirement_id
                for question_id in resolved_question_ids
                if question_id in question_by_id
            )),
            skipped_requirement_ids=list(dict.fromkeys(
                question_by_id[question_id].requirement_id
                for question_id, disposition in latest_dispositions.items()
                if disposition == ClarificationDispositionKind.SKIPPED
                and question_id in question_by_id
            )),
        )

    @staticmethod
    def _latest_clarification_dispositions(
        ledger: ClarificationLedger,
    ) -> dict[str, ClarificationDispositionKind]:
        latest: dict[str, ClarificationDispositionKind] = {}
        for event in ledger.disposition_events:
            latest[event.question_id] = event.kind
        return latest

    @staticmethod
    def _build_clarification_gaps(session: AgentSession) -> list[ClarificationGap]:
        assert session.requirements is not None
        assert session.evidence is not None
        assert session.matches is not None
        requirement_by_id = {
            requirement.requirement_id: requirement
            for requirement in session.requirements.requirements
        }
        evidence_by_id = {
            evidence.evidence_id: evidence for evidence in session.evidence.evidences
        }
        gaps: list[ClarificationGap] = []
        for match in session.matches.matches:
            if not match.needs_clarification:
                continue
            evidence_ids = (
                ([match.primary_evidence_id] if match.primary_evidence_id else [])
                + match.supporting_evidence_ids
            )
            gaps.append(
                ClarificationGap(
                    requirement=requirement_by_id[match.requirement_id],
                    match=match,
                    related_evidence=tuple(
                        evidence_by_id[evidence_id]
                        for evidence_id in evidence_ids
                        if evidence_id in evidence_by_id
                    ),
                )
            )
        return gaps

    @staticmethod
    def _summarize_round(
        question_set: ClarificationQuestionSet,
        answers: list[ClarificationAnswerEvent],
        validations: list[UserEvidenceValidation],
        *,
        skipped_question_ids: list[str] | None = None,
    ) -> ClarificationRoundSummary:
        resolved: list[str] = []
        partial: list[str] = []
        unresolved: list[str] = []
        conflicts: list[str] = []
        for validation in validations:
            if validation.status in {
                EvidenceValidationStatus.SUPPORTED,
                EvidenceValidationStatus.UNSUPPORTED,
            }:
                resolved.append(validation.question_id)
            elif validation.status == EvidenceValidationStatus.PARTIALLY_SUPPORTED:
                partial.append(validation.question_id)
            elif validation.status == EvidenceValidationStatus.CONFLICT:
                conflicts.append(validation.question_id)
            else:
                unresolved.append(validation.question_id)
        return ClarificationRoundSummary(
            round_number=question_set.round_number,
            question_set_version=question_set.version,
            referenced_answer_event_ids=[answer.event_id for answer in answers],
            referenced_validation_ids=[validation.validation_id for validation in validations],
            resolved_question_ids=resolved,
            partially_resolved_question_ids=partial,
            unresolved_question_ids=unresolved,
            conflict_question_ids=conflicts,
            skipped_question_ids=skipped_question_ids or [],
        )

    @staticmethod
    def _build_next_round_gaps(
        session: AgentSession,
        previous_question_set: ClarificationQuestionSet,
        validations: list[UserEvidenceValidation],
    ) -> list[ClarificationGap]:
        assert session.requirements is not None
        assert session.evidence is not None
        assert session.clarification is not None
        assert session.clarified_matches is not None
        requirement_by_id = {
            requirement.requirement_id: requirement
            for requirement in session.requirements.requirements
        }
        evidence_by_id = {
            evidence.evidence_id: evidence for evidence in session.evidence.evidences
        }
        match_by_requirement = {
            match.requirement_id: match for match in session.clarified_matches.matches
        }
        question_by_id = {
            question.question_id: question for question in previous_question_set.questions
        }
        gaps: list[ClarificationGap] = []
        included_requirements: set[str] = set()

        for validation in validations:
            if not validation.follow_up_recommended:
                continue
            parent = question_by_id[validation.question_id]
            match = match_by_requirement[parent.requirement_id]
            if not match.needs_clarification:
                continue
            gaps.append(
                ClarificationGap(
                    requirement=requirement_by_id[parent.requirement_id],
                    match=match,
                    related_evidence=tuple(
                        evidence_by_id[evidence_id]
                        for evidence_id in parent.related_evidence_ids
                        if evidence_id in evidence_by_id
                    ),
                    follow_up_of_question_id=parent.question_id,
                )
            )
            included_requirements.add(parent.requirement_id)

        already_asked_requirements = {
            question.requirement_id
            for question_set in session.clarification.question_sets
            for question in question_set.questions
        }
        for match in session.clarified_matches.matches:
            requirement = requirement_by_id[match.requirement_id]
            if (
                not match.needs_clarification
                or requirement.importance < 4
                or match.requirement_id in already_asked_requirements
                or match.requirement_id in included_requirements
            ):
                continue
            original_match = next(
                item for item in session.matches.matches
                if item.requirement_id == match.requirement_id
            )
            evidence_ids = (
                ([original_match.primary_evidence_id] if original_match.primary_evidence_id else [])
                + original_match.supporting_evidence_ids
            )
            gaps.append(
                ClarificationGap(
                    requirement=requirement,
                    match=match,
                    related_evidence=tuple(
                        evidence_by_id[evidence_id]
                        for evidence_id in evidence_ids
                        if evidence_id in evidence_by_id
                    ),
                )
            )
        return gaps

    def _refresh_clarified_results(self, session: AgentSession) -> AgentSession:
        assert session.requirements is not None
        assert session.evidence is not None
        assert session.clarification is not None
        session = self._run_tool(
            session,
            tool_name="match_requirements_to_evidence",
            stage=BusinessStage.CLARIFICATION,
            operation=lambda: match_requirements_to_evidence(
                session.requirements,
                session.evidence,
                version=session.state_version + 1,
                user_validations=session.clarification.validations,
                clarification_version=session.clarification.version,
            ),
            gate=lambda proposal: validate_match_proposal(
                proposal,
                session.requirements,
                session.evidence,
                user_validations=session.clarification.validations,
                clarification_version=session.clarification.version,
            ),
            commit=lambda working, proposal: self._commit_clarified_matches(working, proposal),
        )
        if session.run_status == RunStatus.BLOCKED:
            return session
        assert session.clarified_matches is not None
        return self._run_tool(
            session,
            tool_name="calculate_match_score",
            stage=BusinessStage.CLARIFICATION,
            operation=lambda: calculate_match_score(
                session.requirements,
                session.evidence,
                session.clarified_matches,
                policy_version=session.score_policy_version,
            ),
            gate=lambda proposal: validate_score_proposal(
                proposal,
                session.requirements,
                session.evidence,
                session.clarified_matches,
                expected_policy_version=session.score_policy_version,
            ),
            commit=lambda working, proposal: self._commit_clarified_score(working, proposal),
        )

    def _mark_clarification_complete(self, session: AgentSession, reason: str) -> AgentSession:
        assert session.clarification is not None
        input_version = session.state_version
        ledger_data = session.clarification.model_dump()
        ledger_data.update(completed=True, stop_reason=reason)
        session.clarification = ClarificationLedger.model_validate(ledger_data)
        session.run_status = RunStatus.WAITING_USER
        session.state_version += 1
        session.last_checkpoint = BusinessStage.CLARIFICATION
        self._append_event(
            session,
            stage=BusinessStage.CLARIFICATION,
            status=TraceStatus.WAITING_USER,
            message=f"澄清阶段已停止：{reason}",
        )
        return self.repository.save_if_version(session, expected_version=input_version)

    def _wait_for_conflict_resolution(self, session: AgentSession) -> AgentSession:
        input_version = session.state_version
        session.run_status = RunStatus.WAITING_USER
        session.state_version += 1
        self._append_event(
            session,
            stage=BusinessStage.CLARIFICATION,
            status=TraceStatus.WAITING_USER,
            message="用户回答存在冲突；系统已停止自动推进，等待后续纠正或撤回入口处理。",
        )
        return self.repository.save_if_version(session, expected_version=input_version)

    @staticmethod
    def _commit_question_set(session: AgentSession, proposal: object) -> None:
        question_set = proposal
        assert isinstance(question_set, ClarificationQuestionSet)
        current = session.clarification
        question_sets = ([] if current is None else current.question_sets) + [question_set]
        answer_events = [] if current is None else current.answer_events
        disposition_events = [] if current is None else current.disposition_events
        validations = [] if current is None else current.validations
        round_summaries = [] if current is None else current.round_summaries
        completed = False
        stop_reason = None
        if not question_set.questions:
            round_summaries = round_summaries + [
                ClarificationRoundSummary(
                    round_number=question_set.round_number,
                    question_set_version=question_set.version,
                    zero_question_reason=question_set.zero_question_reason,
                )
            ]
            completed = True
            stop_reason = question_set.zero_question_reason
        session.clarification = ClarificationLedger(
            version=1 if current is None else current.version + 1,
            question_sets=question_sets,
            answer_events=answer_events,
            disposition_events=disposition_events,
            validations=validations,
            round_summaries=round_summaries,
            completed=completed,
            stop_reason=stop_reason,
        )
        session.run_status = RunStatus.RUNNING if completed else RunStatus.WAITING_USER

    @staticmethod
    def _commit_clarified_matches(session: AgentSession, proposal: object) -> None:
        session.clarified_matches = proposal  # type: ignore[assignment]
        session.run_status = RunStatus.RUNNING

    @staticmethod
    def _commit_clarified_score(session: AgentSession, proposal: object) -> None:
        session.clarified_score = proposal  # type: ignore[assignment]
        session.run_status = RunStatus.RUNNING

    @staticmethod
    def _commit_optimization_plan(session: AgentSession, proposal: object) -> None:
        plan = proposal
        assert isinstance(plan, OptimizationPlan)
        session.optimization_plan = plan
        session.optimization_decisions = OptimizationDecisionLedger(
            version=1,
            plan_version=plan.version,
            action_ids=[action.change_id for action in plan.actions],
        )
        session.run_status = RunStatus.WAITING_USER

    @staticmethod
    def _commit_resume_draft(session: AgentSession, proposal: object) -> None:
        draft = proposal
        assert isinstance(draft, ResumeDraft)
        session.resume_drafts.append(draft)
        session.current_resume_draft_id = draft.draft_id
        session.coverage_score = None
        session.run_status = RunStatus.READY

    @staticmethod
    def _commit_review_report(session: AgentSession, proposal: object) -> None:
        result = proposal
        assert isinstance(result, ReviewToolResult)
        assert result.review_report is not None
        session.review_reports.append(result.review_report)
        session.run_status = RunStatus.RUNNING

    @staticmethod
    def _commit_resume_coverage_score(
        session: AgentSession,
        proposal: object,
    ) -> None:
        score = proposal
        assert isinstance(score, ResumeCoverageScore)
        session.coverage_score = score
        session.run_status = RunStatus.RUNNING

    @staticmethod
    def _commit_repaired_draft(session: AgentSession, proposal: object) -> None:
        draft = proposal
        assert isinstance(draft, ResumeDraft)
        session.resume_drafts.append(draft)
        session.current_resume_draft_id = draft.draft_id
        session.coverage_score = None
        session.run_status = RunStatus.READY

    @staticmethod
    def _commit_defense_pack(
        session: AgentSession,
        proposal: object,
    ) -> None:
        result = proposal
        assert isinstance(result, ReviewToolResult)
        assert result.defense_pack is not None
        pack = result.defense_pack
        session.defense_packs.append(pack)
        session.run_status = RunStatus.WAITING_USER

    def _run_tool(
        self,
        session: AgentSession,
        *,
        tool_name: str,
        stage: BusinessStage,
        operation: Callable[[], object],
        gate: Callable[[object], None],
        commit: Callable[[AgentSession, object], None],
    ) -> AgentSession:
        started = time.perf_counter()
        input_version = session.state_version
        try:
            proposal = operation()
            gate(proposal)
            working = session.model_copy(deep=True)
            commit(working, proposal)
            working.budget.tool_calls += 1
            working.state_version += 1
            working.stage = stage
            working.last_checkpoint = stage
            duration_ms = max(0, int((time.perf_counter() - started) * 1000))
            self._append_event(
                working,
                stage=stage,
                status=TraceStatus.SUCCEEDED,
                tool=tool_name,
                duration_ms=duration_ms,
                message=f"{tool_name} 的提案通过四层门禁并已原子提交。",
            )
            return self.repository.save_if_version(
                working,
                expected_version=input_version,
            )
        except StaleStateError:
            duration_ms = max(0, int((time.perf_counter() - started) * 1000))

            def record_stale(latest: AgentSession) -> None:
                self._append_event(
                    latest,
                    stage=stage,
                    status=TraceStatus.INFO,
                    tool=tool_name,
                    duration_ms=duration_ms,
                    message=f"{tool_name} 基于旧状态生成的提案已丢弃，未覆盖当前状态。",
                )

            return self.repository.update_atomic(session.session_id, record_stale)
        except (AgentServiceError, ValidationError, ValueError) as exc:
            duration_ms = max(0, int((time.perf_counter() - started) * 1000))
            message = exc.message if isinstance(exc, AgentServiceError) else "工具输出未通过核心契约校验。"

            def record_rejection(latest: AgentSession) -> None:
                if latest.state_version != input_version:
                    self._append_event(
                        latest,
                        stage=stage,
                        status=TraceStatus.INFO,
                        tool=tool_name,
                        duration_ms=duration_ms,
                        message=f"{tool_name} 的过期失败提案已丢弃，当前状态未被阻断。",
                    )
                    return
                latest.run_status = RunStatus.BLOCKED
                latest.state_version += 1
                self._append_event(
                    latest,
                    stage=stage,
                    status=TraceStatus.FAILED,
                    tool=tool_name,
                    duration_ms=duration_ms,
                    message=message,
                )

            return self.repository.update_atomic(session.session_id, record_rejection)

    @staticmethod
    def _commit_requirements(session: AgentSession, proposal: object) -> None:
        session.requirements = proposal  # type: ignore[assignment]
        session.run_status = RunStatus.WAITING_USER

    @staticmethod
    def _commit_evidence(session: AgentSession, proposal: object) -> None:
        session.evidence = proposal  # type: ignore[assignment]
        session.run_status = RunStatus.RUNNING

    @staticmethod
    def _commit_matches(session: AgentSession, proposal: object) -> None:
        session.matches = proposal  # type: ignore[assignment]
        session.run_status = RunStatus.RUNNING

    @staticmethod
    def _commit_score(session: AgentSession, proposal: object) -> None:
        session.initial_score = proposal  # type: ignore[assignment]
        session.run_status = RunStatus.WAITING_USER

    @staticmethod
    def _append_event(
        session: AgentSession,
        *,
        stage: BusinessStage,
        status: TraceStatus,
        message: str,
        tool: str | None = None,
        duration_ms: int = 0,
    ) -> None:
        session.trace.append(
            TraceEvent.now(
                sequence=len(session.trace) + 1,
                stage=stage,
                status=status,
                message=message,
                tool=tool,
                duration_ms=duration_ms,
            )
        )

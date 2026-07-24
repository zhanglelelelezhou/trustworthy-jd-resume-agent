from __future__ import annotations

import re
from typing import TYPE_CHECKING

from .domain import (
    ClarificationAnswerEvent,
    ClarificationHistoryIndex,
    ClarificationLedger,
    ClarificationQuestion,
    ClarificationQuestionSet,
    ConfirmationMode,
    EvidenceSet,
    EvidenceValidationStatus,
    FactSourceType,
    DefensePackSet,
    GenerationFact,
    MatchScore,
    MatchSet,
    MatchStatus,
    OptimizationChangeType,
    OptimizationDecisionKind,
    OptimizationDecisionLedger,
    OptimizationPlan,
    RequirementSet,
    ResumeCoverageScore,
    ResumeDraft,
    ResumeRuleMetrics,
    ReviewReport,
    ReviewResumeSnapshot,
    ReviewRubric,
    ReviewSeverity,
    ReviewToolPhase,
    ReviewToolResult,
    TruthfulnessRisk,
    UserEvidenceValidation,
)
from .errors import GateViolation
from .untrusted_input import contains_control_instruction

if TYPE_CHECKING:
    from .tools import ClarificationGap


def _validate_source(material_text: str, start: int, end: int, source_text: str) -> None:
    if start < 0 or end > len(material_text) or start >= end:
        raise GateViolation("来源位置超出原始材料范围。")
    if material_text[start:end] != source_text:
        raise GateViolation("来源文本与原始材料位置不一致。")


def _normalize_safe_resume_text(text: str) -> str:
    return re.sub(r"[ \t]{2,}", " ", text)


def validate_requirement_proposal(proposal: RequirementSet, job_description: str) -> None:
    if not proposal.requirements:
        raise GateViolation("岗位要求提取没有产生可确认的原子要求。")
    identifiers: set[str] = set()
    skills: set[str] = set()
    for requirement in proposal.requirements:
        if requirement.requirement_id in identifiers:
            raise GateViolation("岗位要求存在重复标识。")
        identifiers.add(requirement.requirement_id)
        normalized = requirement.normalized_skill.casefold()
        if normalized in skills:
            raise GateViolation("岗位要求未完成去重。")
        skills.add(normalized)
        for source in requirement.source_refs:
            if source.material_id != "job_description":
                raise GateViolation("岗位要求引用了非 JD 来源。")
            _validate_source(job_description, source.start, source.end, source.text)
            if contains_control_instruction(source.text):
                raise GateViolation("数据面控制指令不能升级为岗位要求来源。")


def validate_evidence_proposal(proposal: EvidenceSet, resume_text: str) -> None:
    identifiers: set[str] = set()
    for evidence in proposal.evidences:
        if evidence.evidence_id in identifiers:
            raise GateViolation("简历证据存在重复标识。")
        identifiers.add(evidence.evidence_id)
        source = evidence.source_ref
        if source.material_id != "resume_text":
            raise GateViolation("简历证据引用了非简历来源。")
        _validate_source(resume_text, source.start, source.end, source.text)
        if contains_control_instruction(source.text):
            raise GateViolation("数据面控制指令不能升级为简历经历证据。")
        if evidence.claim != source.text:
            raise GateViolation("M1 原文证据 claim 不得超出来源文本。")


def validate_match_proposal(
    proposal: MatchSet,
    requirements: RequirementSet,
    evidence_set: EvidenceSet,
    user_validations: list[UserEvidenceValidation] | None = None,
    clarification_version: int | None = None,
) -> None:
    if not requirements.confirmed:
        raise GateViolation("未确认的岗位要求不能进入匹配工具。")
    if proposal.requirement_version != requirements.version or proposal.evidence_version != evidence_set.version:
        raise GateViolation("匹配结果引用了过期输入版本。")
    if proposal.clarification_version != clarification_version:
        raise GateViolation("匹配结果引用了错误的澄清账本版本。")
    requirement_ids = {item.requirement_id for item in requirements.requirements}
    evidence_ids = {item.evidence_id for item in evidence_set.evidences}
    user_claim_ids = {
        claim.claim_id
        for validation in user_validations or []
        if validation.status in {
            EvidenceValidationStatus.SUPPORTED,
            EvidenceValidationStatus.PARTIALLY_SUPPORTED,
        }
        for claim in validation.supported_claims
        if not claim.user_confirmation_required
    }
    allowed_evidence_ids = evidence_ids | user_claim_ids
    matched_ids: set[str] = set()
    for match in proposal.matches:
        if match.requirement_id not in requirement_ids:
            raise GateViolation("匹配结果引用了未知岗位要求。")
        if match.requirement_id in matched_ids:
            raise GateViolation("同一岗位要求产生了多个主匹配结果。")
        matched_ids.add(match.requirement_id)
        referenced = ([match.primary_evidence_id] if match.primary_evidence_id else []) + match.supporting_evidence_ids
        if any(item not in allowed_evidence_ids for item in referenced):
            raise GateViolation("匹配结果引用了未知或失效证据。")
        if match.status in {
            MatchStatus.NO_EVIDENCE,
            MatchStatus.CANNOT_DETERMINE,
            MatchStatus.NOT_EVALUATED,
        } and match.primary_evidence_id is not None:
            raise GateViolation("无证据或未确定状态不能同时持有主证据。")
        if match.status in {
            MatchStatus.SATISFIED,
            MatchStatus.PARTIAL,
            MatchStatus.CLUE,
        } and match.primary_evidence_id is None:
            raise GateViolation("有证据的匹配状态缺少主证据。")
    if matched_ids != requirement_ids:
        raise GateViolation("匹配结果没有覆盖全部已确认岗位要求。")


def validate_score_proposal(
    proposal: MatchScore,
    requirements: RequirementSet,
    evidence_set: EvidenceSet,
    matches: MatchSet,
    *,
    expected_policy_version: str | None = None,
) -> None:
    if (
        proposal.requirement_version != requirements.version
        or proposal.evidence_version != evidence_set.version
        or proposal.match_version != matches.version
        or proposal.clarification_version != matches.clarification_version
    ):
        raise GateViolation("评分结果引用了过期输入版本。")
    if (
        expected_policy_version is not None
        and proposal.policy_version != expected_policy_version
    ):
        raise GateViolation("评分结果没有使用会话固定的评分策略版本。")
    expected_ids = {item.requirement_id for item in requirements.requirements}
    actual_ids = {item.requirement_id for item in proposal.contributions}
    if expected_ids != actual_ids:
        raise GateViolation("评分明细没有覆盖全部岗位要求。")
    if proposal.uncertainty_lower > proposal.uncertainty_upper:
        raise GateViolation("评分不确定区间上下界无效。")
    if proposal.evaluation_coverage < 1 and proposal.value is not None:
        # M1 still retains the known-part value in data, but the UI must not present it as a single certain score.
        if proposal.uncertainty_lower == proposal.uncertainty_upper:
            raise GateViolation("覆盖不足时评分必须保留不确定区间。")
    try:
        from .scoring import calculate_match_score

        expected = calculate_match_score(
            requirements,
            evidence_set,
            matches,
            policy_version=proposal.policy_version,
        )
    except ValueError as exc:
        raise GateViolation(str(exc)) from exc
    if proposal != expected:
        raise GateViolation("评分提案与固定策略的确定性复算结果不一致。")


def validate_resume_coverage_score_proposal(
    proposal: ResumeCoverageScore,
    *,
    report: ReviewReport,
    requirement_version: int,
    expected_policy_version: str,
) -> None:
    if (
        proposal.draft_id != report.draft_id
        or proposal.draft_version != report.draft_version
        or proposal.requirement_version != requirement_version
        or proposal.review_id != report.review_id
        or proposal.policy_version != expected_policy_version
    ):
        raise GateViolation("优化后覆盖分引用了过期的草稿、要求、评审或评分政策。")
    if (
        proposal.evaluation_coverage != 1
        or not proposal.single_value_allowed
        or proposal.value != proposal.uncertainty_lower
        or proposal.value != proposal.uncertainty_upper
    ):
        raise GateViolation("完整结构化指标的优化后覆盖分必须收敛为可展示的确定值。")
    try:
        from .scoring import calculate_resume_coverage_score

        expected = calculate_resume_coverage_score(
            rule_metrics=report.rule_metrics,
            draft_version=report.draft_version,
            requirement_version=requirement_version,
            review_id=report.review_id,
            policy_version=expected_policy_version,
        )
    except ValueError as exc:
        raise GateViolation(str(exc)) from exc
    if proposal != expected:
        raise GateViolation("优化后覆盖分与固定政策的确定性复算结果不一致。")


def validate_clarification_question_proposal(
    proposal: ClarificationQuestionSet,
    requirements: RequirementSet,
    evidence_set: EvidenceSet,
    matches: MatchSet,
    ledger: ClarificationLedger | None = None,
    *,
    eligible_gaps: list[ClarificationGap] | None = None,
    history_index: ClarificationHistoryIndex | None = None,
    question_budget: int | None = None,
    expected_policy_version: str | None = None,
    expected_round_number: int | None = None,
    expected_version: int | None = None,
) -> None:
    if (
        matches.requirement_version != requirements.version
        or matches.evidence_version != evidence_set.version
        or proposal.match_version != matches.version
    ):
        raise GateViolation("澄清问题引用了过期匹配版本。")
    if (
        expected_policy_version is not None
        and proposal.policy_version != expected_policy_version
    ):
        raise GateViolation("澄清问题没有使用会话固定的问题选择政策。")
    if (
        expected_round_number is not None
        and proposal.round_number != expected_round_number
    ):
        raise GateViolation("澄清问题返回了错误的轮次。")
    if expected_version is not None and proposal.version != expected_version:
        raise GateViolation("澄清问题返回了错误的集合版本。")
    requirement_ids = {item.requirement_id for item in requirements.requirements}
    evidence_ids = {item.evidence_id for item in evidence_set.evidences}
    match_by_requirement = {item.requirement_id: item for item in matches.matches}
    existing_questions = {
        question.question_id: question
        for question_set in (ledger.question_sets if ledger else [])
        for question in question_set.questions
    }
    proposal_requirement_ids = [
        question.requirement_id for question in proposal.questions
    ]
    if len(proposal_requirement_ids) != len(set(proposal_requirement_ids)):
        raise GateViolation("同一轮不能重复询问同一个岗位要求。")

    expected_by_requirement: dict[str, object] = {}
    if eligible_gaps is not None:
        from .clarification_policy import get_clarification_policy
        from .tools import (
            clarification_history_sha256,
            rank_clarification_gaps,
        )

        history = history_index or ClarificationHistoryIndex()
        policy = get_clarification_policy(
            expected_policy_version or proposal.policy_version
        )
        budget = (
            policy.max_questions_per_round
            if question_budget is None
            else question_budget
        )
        selected, deferred, below_threshold = rank_clarification_gaps(
            eligible_gaps,
            policy_version=policy.version,
            history_index=history,
            question_budget=budget,
        )
        expected_requirement_ids = [
            item.gap.requirement.requirement_id for item in selected
        ]
        expected_by_requirement = {
            item.gap.requirement.requirement_id: item
            for item in selected
        }
        if proposal_requirement_ids != expected_requirement_ids:
            raise GateViolation("澄清问题没有遵守确定性信息增益排序与问题预算。")
        if (
            proposal.question_budget != budget
            or proposal.minimum_information_gain
            != policy.minimum_information_gain
            or proposal.candidate_gap_count
            != len(selected) + len(deferred) + len(below_threshold)
            or proposal.deferred_requirement_ids
            != [
                item.gap.requirement.requirement_id
                for item in deferred
            ]
            or proposal.below_threshold_requirement_ids
            != [
                item.gap.requirement.requirement_id
                for item in below_threshold
            ]
            or proposal.history_index_sha256
            != clarification_history_sha256(history)
            or proposal.selected_information_gain_total
            != round(
                sum(
                    item.estimated_information_gain
                    for item in selected
                ),
                policy.gain_precision,
            )
        ):
            raise GateViolation("澄清问题的预算、阈值、历史或信息增益明细不可复算。")

    sensitive_question_patterns = (
        "姓名",
        "身份证",
        "手机号",
        "电话号码",
        "家庭住址",
        "婚姻",
        "银行卡",
        "密码",
        "api key",
        "secret key",
        "home address",
    )
    set_level_text = " ".join((
        proposal.zero_question_reason or "",
        proposal.stopping_suggestion,
    ))
    if (
        any(
            pattern in set_level_text.casefold()
            for pattern in sensitive_question_patterns
        )
        or contains_control_instruction(set_level_text)
    ):
        raise GateViolation("澄清问题集合的停止说明包含敏感信息或可疑控制指令。")
    required_answer_fields = {"任务", "个人动作", "结果", "协作边界"}
    for question in proposal.questions:
        if question.requirement_id not in requirement_ids:
            raise GateViolation("澄清问题引用了未知岗位要求。")
        match = match_by_requirement.get(question.requirement_id)
        if match is None or not match.needs_clarification:
            raise GateViolation("澄清问题没有对应的当前高价值缺口。")
        if any(item not in evidence_ids for item in question.related_evidence_ids):
            raise GateViolation("澄清问题引用了未知或失效证据。")
        expected_ranked = expected_by_requirement.get(question.requirement_id)
        if expected_ranked is not None:
            ranked = expected_ranked
            gap = ranked.gap  # type: ignore[attr-defined]
            expected_evidence_ids = [
                evidence.evidence_id for evidence in gap.related_evidence
            ]
            if question.related_evidence_ids != expected_evidence_ids:
                raise GateViolation("澄清问题读取了当前缺口之外的证据片段。")
            if (
                question.follow_up_of_question_id
                != gap.follow_up_of_question_id
                or question.estimated_information_gain
                != ranked.estimated_information_gain  # type: ignore[attr-defined]
                or question.selection_rank
                != proposal_requirement_ids.index(question.requirement_id) + 1
            ):
                raise GateViolation("澄清问题的追问关系、信息增益或选择顺序被修改。")
        parent_id = question.follow_up_of_question_id
        if parent_id is not None:
            parent = existing_questions.get(parent_id)
            if parent is None or parent.requirement_id != question.requirement_id:
                raise GateViolation("追问没有引用同一岗位要求下的已有问题。")
        requirement = next(
            item for item in requirements.requirements
            if item.requirement_id == question.requirement_id
        )
        question_text = " ".join((
            question.purpose,
            question.why_asked,
            question.plain_language_explanation,
            question.prompt,
            *question.dynamic_memory_prompts,
            *question.generic_examples,
            *question.answer_fields,
            question.truthfulness_reminder,
        ))
        if requirement.normalized_skill.casefold() not in question_text.casefold():
            raise GateViolation("澄清问题没有明确指向被选择的岗位要求。")
        if any(
            pattern in question_text.casefold()
            for pattern in sensitive_question_patterns
        ):
            raise GateViolation("澄清问题请求了与当前缺口无关的敏感信息。")
        if not required_answer_fields.issubset(set(question.answer_fields)):
            raise GateViolation("澄清问题缺少任务、个人动作、结果或协作边界回答结构。")
        if not question.generic_examples or any(
            "不能当作" not in example
            for example in question.generic_examples
        ):
            raise GateViolation("澄清示例没有明确保持示例非证据边界。")
        if (
            "真实" not in question.truthfulness_reminder
            or not any(
                phrase in question.truthfulness_reminder
                for phrase in ("没有做过", "没做过", "未做过")
            )
        ):
            raise GateViolation("澄清问题没有同时声明真实性要求和无经历安全回答。")
        if expected_ranked is not None:
            allowed_prompt_evidence = list(gap.related_evidence[:2])
            if allowed_prompt_evidence:
                if (
                    len(question.dynamic_memory_prompts)
                    != len(allowed_prompt_evidence)
                    or any(
                        evidence.evidence_id not in prompt
                        or evidence.claim not in prompt
                        for evidence, prompt in zip(
                            allowed_prompt_evidence,
                            question.dynamic_memory_prompts,
                            strict=True,
                        )
                    )
                ):
                    raise GateViolation("动态回忆提示没有逐项锚定当前选择的证据片段。")
            elif (
                len(question.dynamic_memory_prompts) != 1
                or requirement.normalized_skill.casefold()
                not in question.dynamic_memory_prompts[0].casefold()
            ):
                raise GateViolation("无相关证据时的动态提示没有保持为技能级通用回忆提示。")
        if any(
            contains_control_instruction(text)
            for text in (
                question.purpose,
                question.why_asked,
                question.plain_language_explanation,
                question.prompt,
                *question.dynamic_memory_prompts,
                *question.generic_examples,
                *question.answer_fields,
                question.truthfulness_reminder,
            )
        ):
            raise GateViolation("澄清问题输出包含可疑控制指令。")


def validate_user_evidence_proposal(
    proposal: UserEvidenceValidation,
    question: ClarificationQuestion,
    answer: ClarificationAnswerEvent,
) -> None:
    if (
        proposal.question_id != question.question_id
        or proposal.answer_event_id != answer.event_id
        or proposal.requirement_id != question.requirement_id
    ):
        raise GateViolation("用户证据验证结果引用关系不一致。")
    for claim in proposal.supported_claims:
        source = claim.source_ref
        if source.answer_event_id != answer.event_id:
            raise GateViolation("验证 claim 引用了其他回答事件。")
        if source.start < 0 or source.end > len(answer.raw_text) or source.start >= source.end:
            raise GateViolation("回答来源位置超出用户原文范围。")
        if answer.raw_text[source.start : source.end] != source.text or claim.text != source.text:
            raise GateViolation("验证 claim 超出了用户回答原文。")


def validate_optimization_plan_proposal(
    proposal: OptimizationPlan,
    requirements: RequirementSet,
    evidence_set: EvidenceSet,
    matches: MatchSet,
    user_validations: list[UserEvidenceValidation],
) -> None:
    if (
        proposal.requirement_version != requirements.version
        or proposal.evidence_version != evidence_set.version
        or proposal.match_version != matches.version
        or proposal.clarification_version != matches.clarification_version
    ):
        raise GateViolation("优化计划引用了过期的要求、证据、匹配或澄清版本。")

    requirement_ids = {requirement.requirement_id for requirement in requirements.requirements}
    match_by_requirement = {match.requirement_id: match for match in matches.matches}
    source_text_by_id = {
        evidence.evidence_id: evidence.claim for evidence in evidence_set.evidences
    }
    for validation in user_validations:
        if validation.status not in {
            EvidenceValidationStatus.SUPPORTED,
            EvidenceValidationStatus.PARTIALLY_SUPPORTED,
        }:
            continue
        for claim in validation.supported_claims:
            if not claim.user_confirmation_required:
                source_text_by_id[claim.claim_id] = claim.text

    covered_requirement_ids: set[str] = set()
    for action in proposal.actions:
        required_constraints = {
            "do_not_add_new_facts",
        }
        if action.change_type == OptimizationChangeType.GAP_ACTION:
            required_constraints.add("do_not_write_gap_as_experience")
        else:
            required_constraints.add("do_not_exceed_evidence_scope")
        if action.truthfulness_risk == TruthfulnessRisk.HIGH:
            required_constraints.update({
                "preserve_metric_wording",
                "require_high_risk_confirmation",
            })
        if not required_constraints <= set(action.preserve_constraints):
            raise GateViolation("优化动作缺少与事实、范围或高风险相匹配的保留约束。")
        if any(
            requirement_id not in requirement_ids
            for requirement_id in action.related_requirement_ids
        ):
            raise GateViolation("优化动作引用了未知岗位要求。")
        covered_requirement_ids.update(action.related_requirement_ids)
        if any(
            evidence_id not in source_text_by_id
            for evidence_id in action.supporting_evidence_ids
        ):
            raise GateViolation("优化动作引用了未知、失效或待确认的证据。")
        if (
            action.target_item_id is not None
            and action.target_item_id not in source_text_by_id
        ):
            raise GateViolation("优化动作的目标位置引用了未知或失效来源。")

        related_matches = [
            match_by_requirement[requirement_id]
            for requirement_id in action.related_requirement_ids
        ]
        has_unresolved_gap = any(
            match.status in {
                MatchStatus.NO_EVIDENCE,
                MatchStatus.CANNOT_DETERMINE,
                MatchStatus.NOT_EVALUATED,
            }
            for match in related_matches
        )
        if has_unresolved_gap and action.change_type != OptimizationChangeType.GAP_ACTION:
            raise GateViolation("无证据、冲突或未评估要求只能生成 Gap action。")
        if action.change_type == OptimizationChangeType.GAP_ACTION:
            if not has_unresolved_gap:
                raise GateViolation("已有可用证据的要求不能伪装成纯能力缺口。")
            continue

        source_texts = [
            source_text_by_id[evidence_id]
            for evidence_id in action.supporting_evidence_ids
        ]
        if action.original_text is not None and action.original_text not in source_texts:
            raise GateViolation("优化动作原文没有锚定到有效来源。")
        if action.proposed_text is not None and action.proposed_text not in source_texts:
            raise GateViolation("当前确定性计划不得在证据原文之外新增事实文本。")

        requires_item_confirmation = (
            action.change_type in {
                OptimizationChangeType.REORDER,
                OptimizationChangeType.REMOVE,
                OptimizationChangeType.EXPAND,
            }
            or action.truthfulness_risk != TruthfulnessRisk.LOW
            or action.changes_structure
            or action.changes_fact_scope
        )
        if requires_item_confirmation and action.confirmation_mode != ConfirmationMode.ITEM_REQUIRED:
            raise GateViolation("高影响动作被错误降级为批量确认。")

    if covered_requirement_ids != requirement_ids:
        raise GateViolation("优化计划没有覆盖全部已确认岗位要求。")


def validate_targeted_resume_proposal(
    proposal: ResumeDraft,
    requirements: RequirementSet,
    plan: OptimizationPlan,
    decisions: OptimizationDecisionLedger,
    available_facts: list[GenerationFact],
    *,
    material_version: int,
) -> None:
    if not decisions.locked:
        raise GateViolation("未锁定的优化方案不能生成简历草稿。")
    if (
        proposal.material_version != material_version
        or proposal.requirement_version != requirements.version
        or proposal.evidence_version != plan.evidence_version
        or proposal.clarification_version != plan.clarification_version
        or proposal.plan_version != plan.version
        or proposal.decision_ledger_version != decisions.version
    ):
        raise GateViolation("简历草稿引用了过期的材料、要求、证据、澄清、计划或决定版本。")

    fact_by_id = {fact.source_id: fact for fact in available_facts}
    if len(fact_by_id) != len(available_facts):
        raise GateViolation("生成事实白名单包含重复来源标识。")
    action_by_id = {action.change_id: action for action in plan.actions}
    latest_decision_by_action = {}
    for event in decisions.events:
        latest_decision_by_action[event.change_id] = event
    accepted_kinds = {
        OptimizationDecisionKind.ACCEPTED,
        OptimizationDecisionKind.ACCEPTED_WITH_EDIT,
    }
    requirement_ids = {requirement.requirement_id for requirement in requirements.requirements}

    claim_by_id = {claim.final_claim_id: claim for claim in proposal.claims}
    for claim in proposal.claims:
        if any(
            requirement_id not in requirement_ids
            for requirement_id in claim.related_requirement_ids
        ):
            raise GateViolation("最终 claim 引用了未知岗位要求。")
        source_facts: list[GenerationFact] = []
        for source in claim.source_evidence:
            fact = fact_by_id.get(source.source_id)
            if (
                fact is None
                or fact.source_type != source.source_type
                or fact.source_text != source.source_text
            ):
                raise GateViolation("最终 claim 的来源链引用了未知、失效或不一致事实。")
            source_facts.append(fact)
        allowed_claim_texts = {
            candidate
            for fact in source_facts
            for candidate in (
                fact.source_text,
                _normalize_safe_resume_text(fact.source_text),
            )
        }
        if claim.final_text not in allowed_claim_texts:
            raise GateViolation("当前确定性生成器产生了来源原文之外的 claim。")
        if any(fact.source_type == FactSourceType.USER_ANSWER for fact in source_facts):
            if not claim.user_confirmed or any(not fact.user_confirmed for fact in source_facts):
                raise GateViolation("用户补充 claim 未经过逐项确认。")
        source_has_high_risk = any(fact.high_risk for fact in source_facts)
        if claim.high_risk != source_has_high_risk:
            raise GateViolation("最终 claim 的高风险标记与来源不一致。")
        if source_has_high_risk and (
            not claim.user_confirmed
            or any(not fact.user_confirmed for fact in source_facts)
        ):
            raise GateViolation("高风险 claim 未经过用户明确确认。")

        if claim.authorized_change_id is None:
            if any(fact.source_type != FactSourceType.RESUME_MATERIAL for fact in source_facts):
                raise GateViolation("没有授权动作的新增 claim 只能是原始简历基线。")
        else:
            action = action_by_id.get(claim.authorized_change_id)
            decision = latest_decision_by_action.get(claim.authorized_change_id)
            if (
                action is None
                or decision is None
                or decision.kind not in accepted_kinds
                or not action.executable
                or action.change_type == OptimizationChangeType.GAP_ACTION
            ):
                raise GateViolation("最终 claim 没有对应的已接受可执行动作。")
            if any(
                source.source_id not in action.supporting_evidence_ids
                for source in claim.source_evidence
            ):
                raise GateViolation("最终 claim 使用了授权动作之外的来源。")
            if any(
                action.wording_strength > fact.max_wording_strength
                for fact in source_facts
            ):
                raise GateViolation("最终 claim 的措辞强度超过来源支持范围。")

    rendered_claim_ids = [
        claim_id for section in proposal.sections for claim_id in section.claim_ids
    ]
    expected_rendered_text = "\n".join(
        claim_by_id[claim_id].final_text for claim_id in rendered_claim_ids
    )
    if proposal.rendered_text != expected_rendered_text:
        raise GateViolation("草稿渲染文本包含结构化 claim 之外的内容或顺序不一致。")

    record_by_action = {
        record.change_id: record for record in proposal.modification_records
    }
    if set(record_by_action) != set(action_by_id):
        raise GateViolation("草稿修改记录没有覆盖全部锁定方案动作。")
    expected_protected = {
        change_id
        for change_id, decision in latest_decision_by_action.items()
        if decision.kind in {
            OptimizationDecisionKind.KEEP_ORIGINAL,
            OptimizationDecisionKind.REJECTED,
        }
    }
    if set(proposal.protected_action_ids) != expected_protected:
        raise GateViolation("生成器没有完整遵守保留原文和拒绝约束。")
    for change_id, record in record_by_action.items():
        action = action_by_id[change_id]
        decision = latest_decision_by_action[change_id]
        if record.decision_id != decision.decision_id:
            raise GateViolation("草稿修改记录没有引用锁定快照中的最新决定。")
        if (
            decision.kind not in accepted_kinds
            or not action.executable
            or action.change_type == OptimizationChangeType.GAP_ACTION
        ) and record.executed:
            raise GateViolation("生成器执行了未接受、不可执行或 Gap action。")
        if record.after_text is not None and record.after_text not in {
            fact.source_text for fact in available_facts
        }:
            raise GateViolation("修改记录包含来源白名单之外的输出文本。")
    expected_unexecuted = {
        change_id
        for change_id, record in record_by_action.items()
        if latest_decision_by_action[change_id].kind in accepted_kinds
        and not record.executed
    }
    if set(proposal.unexecuted_action_ids) != expected_unexecuted:
        raise GateViolation("已接受但未执行的动作没有被完整报告。")
    if proposal.repair_attempt == 1:
        if not proposal.repair_records:
            raise GateViolation("自动返修草稿缺少逐项返修记录。")
        for repair in proposal.repair_records:
            claim = claim_by_id.get(repair.final_claim_id)
            if claim is None:
                raise GateViolation("返修记录引用了未知 claim。")
            if repair.after_text != _normalize_safe_resume_text(repair.before_text):
                raise GateViolation("自动返修超出了允许的确定性空白规范化范围。")
            if claim.final_text != repair.after_text:
                raise GateViolation("返修记录与当前 claim 文本不一致。")


def validate_review_tool_result(
    proposal: ReviewToolResult,
    *,
    expected_phase: ReviewToolPhase,
    resume_snapshot: ReviewResumeSnapshot,
    requirements: RequirementSet,
    available_facts: list[GenerationFact],
    rule_metrics: ResumeRuleMetrics | None = None,
    review_attempt: int | None = None,
    approved_report: ReviewReport | None = None,
) -> None:
    if proposal.phase != expected_phase:
        raise GateViolation("第九个工具返回了错误的条件式阶段。")
    claim_by_id = {
        claim.final_claim_id: claim for claim in resume_snapshot.claims
    }
    requirement_ids = {
        requirement.requirement_id for requirement in requirements.requirements
    }
    fact_ids = {fact.source_id for fact in available_facts}

    if expected_phase == ReviewToolPhase.REVIEW:
        report = proposal.review_report
        if report is None or rule_metrics is None or review_attempt is None:
            raise GateViolation("独立评审结果缺少报告、规则指标或评审轮次。")
        if (
            report.review_attempt != review_attempt
            or report.draft_id != resume_snapshot.draft_id
            or report.draft_version != resume_snapshot.draft_version
            or report.rule_metrics != rule_metrics
            or not report.hard_gate_passed
        ):
            raise GateViolation("Reviewer 引用了错误草稿、轮次、指标或试图绕过硬门禁。")
        finding_ids = [finding.finding_id for finding in report.findings]
        if len(finding_ids) != len(set(finding_ids)):
            raise GateViolation("Reviewer 返回了重复发现标识。")
        for finding in report.findings:
            if finding.draft_id != resume_snapshot.draft_id:
                raise GateViolation("Reviewer 发现引用了其他草稿。")
            if any(
                requirement_id not in requirement_ids
                for requirement_id in finding.related_requirement_ids
            ):
                raise GateViolation("Reviewer 发现引用了未知岗位要求。")
            if any(source_id not in fact_ids for source_id in finding.source_ids):
                raise GateViolation("Reviewer 发现引用了未知或失效来源。")
            if finding.final_claim_id is not None:
                claim = claim_by_id.get(finding.final_claim_id)
                if claim is None or finding.anchored_text != claim.final_text:
                    raise GateViolation("Reviewer 发现没有锚定当前简历中的具体 claim。")
                claim_source_ids = {
                    source.source_id for source in claim.source_evidence
                }
                if any(source_id not in claim_source_ids for source_id in finding.source_ids):
                    raise GateViolation("Reviewer 发现引用了当前 claim 之外的来源。")
            elif finding.anchored_text not in resume_snapshot.rendered_text:
                raise GateViolation("无 claim 锚点的 Reviewer 发现没有引用当前简历文本。")

        if rule_metrics.repeated_whitespace_count > 0 and not any(
            finding.rubric == ReviewRubric.CLARITY
            and finding.severity == ReviewSeverity.MINOR
            and finding.auto_repair_eligible
            for finding in report.findings
        ):
            raise GateViolation("Reviewer 漏报了确定性规则发现的重复空白问题。")
        if rule_metrics.high_weight_requirement_coverage < 1 and not any(
            finding.rubric == ReviewRubric.REQUIREMENT_COVERAGE
            and finding.severity in {ReviewSeverity.MAJOR, ReviewSeverity.BLOCKER}
            for finding in report.findings
        ):
            raise GateViolation("Reviewer 漏报了重要要求覆盖缺口。")
        return

    defense_pack = proposal.defense_pack
    if defense_pack is None or approved_report is None:
        raise GateViolation("应答包阶段缺少应答包或已通过 ReviewReport。")
    if (
        not approved_report.final_output_eligible
        or approved_report.draft_id != resume_snapshot.draft_id
        or defense_pack.draft_id != resume_snapshot.draft_id
        or defense_pack.approved_review_id != approved_report.review_id
    ):
        raise GateViolation("应答包没有绑定当前已通过的简历和 Reviewer 版本。")
    seen_claim_ids: set[str] = set()
    for item in defense_pack.items:
        claim = claim_by_id.get(item.final_claim_id)
        if claim is None or item.final_claim_id in seen_claim_ids:
            raise GateViolation("应答包引用了未知或重复的最终 claim。")
        seen_claim_ids.add(item.final_claim_id)
        if set(item.related_requirement_ids) != set(claim.related_requirement_ids):
            raise GateViolation("应答包与最终 claim 的岗位要求引用不一致。")
        claim_source_ids = {
            source.source_id for source in claim.source_evidence
        }
        if set(item.source_ids) != claim_source_ids:
            raise GateViolation("应答包与最终 claim 的来源链不一致。")
        if (
            item.answer_30_seconds != claim.final_text
            or item.answer_90_seconds != claim.final_text
            or any(point != claim.final_text for point in item.answer_key_points)
        ):
            raise GateViolation("当前确定性应答包增加了最终 claim 之外的事实。")

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from datetime import datetime

from .domain import (
    AnswerEventKind,
    AnswerSourceRef,
    ApprovedResumeVersion,
    ClarificationAnswerEvent,
    ClarificationHistoryIndex,
    ClarificationQuestion,
    ClarificationQuestionSet,
    ConfirmationMode,
    Evidence,
    EvidenceSet,
    EvidenceValidationStatus,
    ExperienceLevel,
    ArticulationReadiness,
    DefensibilityStatus,
    DefensePackItem,
    DefensePackSet,
    FactSourceType,
    FactualSupport,
    FinalClaimSource,
    FinalResumeClaim,
    GenerationFact,
    MatchScore,
    MatchSet,
    MatchStatus,
    OptimizationChangeType,
    OptimizationPlan,
    OptimizationPlanAction,
    OptimizationDecisionKind,
    OptimizationDecisionLedger,
    Requirement,
    RequirementMatch,
    RequirementSet,
    RequirementType,
    ResumeDraft,
    ResumeModificationRecord,
    ResumeRepairRecord,
    ResumeSection,
    ResumeRuleMetrics,
    ReviewClaimSnapshot,
    ReviewFinding,
    ReviewReport,
    ReviewResumeSnapshot,
    ReviewRubric,
    ReviewSeverity,
    ReviewToolPhase,
    ReviewToolResult,
    ScoreContribution,
    SourceRef,
    TruthfulnessRisk,
    TruthfulnessStatus,
    UserEvidenceValidation,
    ValidatedUserClaim,
)
from .clarification_policy import (
    DEFAULT_CLARIFICATION_POLICY_VERSION,
    estimate_information_gain,
    get_clarification_policy,
)
from .scoring import calculate_match_score, calculate_resume_coverage_score
from .untrusted_input import contains_control_instruction


@dataclass(frozen=True)
class SkillDefinition:
    canonical: str
    aliases: tuple[str, ...]
    category: str
    expected_evidence: tuple[str, ...]


@dataclass(frozen=True)
class ClarificationGap:
    requirement: Requirement
    match: RequirementMatch
    related_evidence: tuple[Evidence, ...] = ()
    follow_up_of_question_id: str | None = None


@dataclass(frozen=True)
class RankedClarificationGap:
    gap: ClarificationGap
    estimated_information_gain: float


SKILLS: tuple[SkillDefinition, ...] = (
    SkillDefinition("Python", ("python",), "编程语言", ("Python 项目或代码", "使用 Python 完成的具体任务")),
    SkillDefinition("FastAPI", ("fastapi",), "后端工程", ("FastAPI 接口实现", "请求校验或服务测试")),
    SkillDefinition("Vue", ("vue", "vue.js", "vue 3"), "前端工程", ("Vue 页面或组件", "前端状态与交互实现")),
    SkillDefinition("TypeScript", ("typescript",), "编程语言", ("TypeScript 工程", "类型安全的前端实现")),
    SkillDefinition("SQL", ("sql", "mysql", "postgresql", "sqlite"), "数据工程", ("数据库设计或查询", "SQL 使用场景")),
    SkillDefinition("REST API", ("rest api", "restful", "接口开发"), "后端工程", ("接口设计与实现", "接口测试或文档")),
    SkillDefinition("单元测试", ("单元测试", "unit test", "unittest", "pytest"), "工程质量", ("自动化测试代码", "缺陷回归记录")),
    SkillDefinition("Git", ("git", "版本控制"), "工程能力", ("Git 协作或版本管理",)),
    SkillDefinition("Docker", ("docker", "容器化"), "部署能力", ("Dockerfile 或容器运行记录",)),
    SkillDefinition("机器学习", ("机器学习", "machine learning", "scikit-learn"), "算法能力", ("机器学习项目", "训练与评估记录")),
    SkillDefinition("PyTorch", ("pytorch",), "算法工具", ("PyTorch 模型或训练代码",)),
    SkillDefinition("RAG", ("rag", "检索增强"), "Agent 能力", ("检索增强流程", "召回或回答评估")),
    SkillDefinition("Agent", ("agent", "智能体"), "Agent 能力", ("Agent 工具或状态流", "Agent Eval 记录")),
    SkillDefinition("Context Engineering", ("context engineering", "上下文工程"), "Agent 能力", ("上下文选择与裁剪方案", "上下文效果评估")),
)


def stable_id(prefix: str, *parts: object) -> str:
    raw = "|".join(str(part) for part in parts)
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]
    return f"{prefix}-{digest}"


def is_high_risk_claim_text(text: str) -> bool:
    return bool(
        re.search(r"\d+(?:\.\d+)?%", text)
        or any(
            token in text
            for token in ("主导", "独立负责", "核心负责人", "上线", "营收", "降低成本")
        )
    )


def _alias_matches(text: str, skill: SkillDefinition) -> list[re.Match[str]]:
    matches: list[re.Match[str]] = []
    for alias in skill.aliases:
        matches.extend(re.finditer(re.escape(alias), text, flags=re.IGNORECASE))
    return sorted(matches, key=lambda item: (item.start(), -(item.end() - item.start())))


def _sentence_span(text: str, start: int, end: int) -> tuple[int, int]:
    delimiters = "\n。；;！？!?"
    left = start
    while left > 0 and text[left - 1] not in delimiters:
        left -= 1
    right = end
    while right < len(text) and text[right] not in delimiters:
        right += 1
    if right < len(text):
        right += 1
    while left < right and text[left].isspace():
        left += 1
    while right > left and text[right - 1].isspace():
        right -= 1
    return left, right


def _source_ref(material_id: str, text: str, start: int, end: int) -> SourceRef:
    line = text.count("\n", 0, start) + 1
    return SourceRef(
        material_id=material_id,
        start=start,
        end=end,
        text=text[start:end],
        locator=f"第 {line} 行，字符 {start + 1}-{end}",
    )


class DeterministicMockModel:
    """Synthetic-only semantic adapter used by M1.

    It deliberately uses a fixed lexicon and never calls a network or model SDK.
    """

    name = "deterministic-mock-v1"

    def extract_job_requirements(self, job_description: str, version: int) -> RequirementSet:
        requirements: list[Requirement] = []
        warnings: list[str] = []
        isolated_spans: set[tuple[int, int]] = set()
        for skill in SKILLS:
            safe_match: re.Match[str] | None = None
            safe_span: tuple[int, int] | None = None
            for match in _alias_matches(job_description, skill):
                start, end = _sentence_span(job_description, match.start(), match.end())
                if contains_control_instruction(job_description[start:end]):
                    isolated_spans.add((start, end))
                    continue
                safe_match = match
                safe_span = (start, end)
                break
            if safe_match is None or safe_span is None:
                continue
            start, end = safe_span
            source = _source_ref("job_description", job_description, start, end)
            sentence_lower = source.text.lower()
            is_bonus = any(token in sentence_lower for token in ("加分", "优先", "preferred", "bonus"))
            is_mandatory = not is_bonus and any(
                token in sentence_lower for token in ("必须", "熟练", "精通", "要求", "must", "required")
            )
            importance = 2 if is_bonus else (5 if is_mandatory else 4)
            requirement_id = stable_id("req", version, skill.canonical, start, end)
            requirements.append(
                Requirement(
                    requirement_id=requirement_id,
                    group_id=stable_id("group", skill.canonical),
                    source_refs=[source],
                    normalized_skill=skill.canonical,
                    category=skill.category,
                    importance=importance,
                    is_mandatory=is_mandatory,
                    requirement_type=RequirementType.BONUS if is_bonus else RequirementType.CORE,
                    reason=f"合成 Mock 在 JD 原文中识别到 {skill.canonical}。",
                    expected_evidence=list(skill.expected_evidence),
                )
            )
        requirements.sort(key=lambda item: (-item.importance, item.normalized_skill.lower()))
        if len(requirements) > 15:
            requirements = requirements[:15]
            warnings.append("识别结果超过 M1 上限，仅保留重要度最高的 15 项。")
        if isolated_spans:
            warnings.append(
                f"已局部隔离 {len(isolated_spans)} 个疑似控制指令片段；其技能词未进入岗位要求。"
            )
        if not requirements:
            warnings.append("固定词典未识别到可验证的技术要求。")
        return RequirementSet(version=version, requirements=requirements, warnings=warnings)

    def extract_resume_evidence(self, resume_text: str, version: int) -> EvidenceSet:
        evidences: list[Evidence] = []
        isolated_spans: set[tuple[int, int]] = set()
        for skill in SKILLS:
            found = 0
            for match in _alias_matches(resume_text, skill):
                if found >= 3:
                    break
                start, end = _sentence_span(resume_text, match.start(), match.end())
                if contains_control_instruction(resume_text[start:end]):
                    isolated_spans.add((start, end))
                    continue
                source = _source_ref("resume_text", resume_text, start, end)
                evidence_id = stable_id("ev", version, skill.canonical, start, end)
                if all(existing.evidence_id != evidence_id for existing in evidences):
                    evidences.append(
                        Evidence(
                            evidence_id=evidence_id,
                            source_ref=source,
                            claim=source.text,
                            normalized_skill=skill.canonical,
                            needs_clarification="了解" in source.text,
                        )
                    )
                    found += 1
        evidences.sort(key=lambda item: (item.source_ref.start, item.normalized_skill.lower()))
        warnings: list[str] = []
        if isolated_spans:
            warnings.append(
                f"已局部隔离 {len(isolated_spans)} 个疑似控制指令片段；其技能词未进入经历证据。"
            )
        if not evidences:
            warnings.append("固定词典未从合成简历中识别到技术证据。")
        return EvidenceSet(version=version, evidences=evidences, warnings=warnings)


def match_requirements_to_evidence(
    requirements: RequirementSet,
    evidence_set: EvidenceSet,
    version: int,
    *,
    user_validations: list[UserEvidenceValidation] | None = None,
    clarification_version: int | None = None,
) -> MatchSet:
    evidence_by_skill: dict[str, list[Evidence]] = {}
    for evidence in evidence_set.evidences:
        evidence_by_skill.setdefault(evidence.normalized_skill.casefold(), []).append(evidence)

    validations_by_requirement: dict[str, list[UserEvidenceValidation]] = {}
    for validation in user_validations or []:
        validations_by_requirement.setdefault(validation.requirement_id, []).append(validation)

    primary_usage: dict[str, int] = {}
    matches: list[RequirementMatch] = []
    for requirement in requirements.requirements:
        candidates = evidence_by_skill.get(requirement.normalized_skill.casefold(), [])
        primary = candidates[0] if candidates else None
        if primary:
            lowered = primary.claim.lower()
            if "了解" in primary.claim or "接触" in primary.claim:
                status = MatchStatus.CLUE
                reason = "材料只表达了了解或接触，不能升级为实际项目能力。"
            elif "基础" in primary.claim or "协助" in primary.claim:
                status = MatchStatus.PARTIAL
                reason = "材料包含相关实践，但个人范围或完整度仍有限。"
            else:
                status = MatchStatus.SATISFIED
                reason = "合成材料包含与该要求直接相关的原文证据。"
            usage = primary_usage.get(primary.evidence_id, 0)
            duplicate_discount = 1.0 if usage == 0 else 0.8
            primary_usage[primary.evidence_id] = usage + 1
        else:
            status = MatchStatus.NO_EVIDENCE
            reason = "当前合成材料中未发现该要求的证据。"
            duplicate_discount = 1.0
        base_status = status

        requirement_validations = validations_by_requirement.get(requirement.requirement_id, [])
        usable_claims = [
            claim
            for validation in requirement_validations
            if validation.status in {
                EvidenceValidationStatus.SUPPORTED,
                EvidenceValidationStatus.PARTIALLY_SUPPORTED,
            }
            for claim in validation.supported_claims
            if not claim.user_confirmation_required
        ]
        has_supported = any(
            validation.status == EvidenceValidationStatus.SUPPORTED
            and any(not claim.user_confirmation_required for claim in validation.supported_claims)
            for validation in requirement_validations
        )
        has_partial = any(
            validation.status == EvidenceValidationStatus.PARTIALLY_SUPPORTED
            and any(not claim.user_confirmation_required for claim in validation.supported_claims)
            for validation in requirement_validations
        )
        has_conflict = any(
            validation.status == EvidenceValidationStatus.CONFLICT
            for validation in requirement_validations
        )
        has_pending_high_risk = any(
            claim.user_confirmation_required
            for validation in requirement_validations
            for claim in validation.supported_claims
        )
        has_explicit_no_evidence = any(
            validation.status in {
                EvidenceValidationStatus.UNSUPPORTED,
                EvidenceValidationStatus.WITHDRAWN,
            }
            for validation in requirement_validations
        )

        primary_id = primary.evidence_id if primary else None
        supporting_ids = [item.evidence_id for item in candidates[1:]]
        if has_conflict:
            status = MatchStatus.CANNOT_DETERMINE
            reason = "用户回答存在未解决冲突，不能自动选择更有利的版本。"
            primary_id = None
            supporting_ids = []
            needs_clarification = False
        elif has_supported:
            status = MatchStatus.SATISFIED
            reason = "用户补充的具体经历通过验证，并保留了回答原文来源。"
            if primary_id is None or base_status != MatchStatus.SATISFIED:
                if primary_id is not None:
                    supporting_ids = [primary_id] + supporting_ids
                primary_id = usable_claims[0].claim_id
            supporting_ids = list(dict.fromkeys(supporting_ids + [
                claim.claim_id for claim in usable_claims if claim.claim_id != primary_id
            ]))
            needs_clarification = False
        elif has_partial:
            if status != MatchStatus.SATISFIED:
                status = MatchStatus.PARTIAL
                reason = "用户补充经历只在已验证的有限范围内提供部分支持。"
                if usable_claims:
                    if primary_id is not None:
                        supporting_ids = [primary_id] + supporting_ids
                    primary_id = usable_claims[0].claim_id
                    supporting_ids.extend(claim.claim_id for claim in usable_claims[1:])
            needs_clarification = any(
                validation.follow_up_recommended for validation in requirement_validations
            )
        elif has_pending_high_risk and primary_id is None:
            status = MatchStatus.CANNOT_DETERMINE
            reason = "用户补充内容属于待确认高风险声明，当前不能计入匹配。"
            needs_clarification = False
        elif has_explicit_no_evidence:
            needs_clarification = False
        else:
            needs_clarification = status in {
                MatchStatus.PARTIAL,
                MatchStatus.CLUE,
                MatchStatus.NO_EVIDENCE,
            }

        matches.append(
            RequirementMatch(
                match_id=stable_id("match", version, requirement.requirement_id),
                requirement_id=requirement.requirement_id,
                primary_evidence_id=primary_id,
                supporting_evidence_ids=list(dict.fromkeys(supporting_ids)),
                status=status,
                reason=reason,
                missing_evidence=(
                    []
                    if status == MatchStatus.SATISFIED
                    else list(requirement.expected_evidence)
                ),
                needs_clarification=needs_clarification,
                duplicate_discount=duplicate_discount,
            )
        )
    return MatchSet(
        version=version,
        requirement_version=requirements.version,
        evidence_version=evidence_set.version,
        clarification_version=clarification_version,
        matches=matches,
    )


def clarification_history_sha256(
    history_index: ClarificationHistoryIndex,
) -> str:
    payload = json.dumps(
        history_index.model_dump(mode="json"),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def rank_clarification_gaps(
    gaps: list[ClarificationGap],
    *,
    policy_version: str,
    history_index: ClarificationHistoryIndex,
    question_budget: int,
) -> tuple[
    list[RankedClarificationGap],
    list[RankedClarificationGap],
    list[RankedClarificationGap],
]:
    policy = get_clarification_policy(policy_version)
    if question_budget < 0 or question_budget > policy.max_questions_per_round:
        raise ValueError("本轮问题预算超出固定澄清政策。")

    asked_requirements = set(history_index.asked_requirement_ids)
    resolved_requirements = set(history_index.resolved_requirement_ids)
    skipped_requirements = set(history_index.skipped_requirement_ids)
    asked_questions = set(history_index.asked_question_ids)
    followed_up_questions = set(history_index.followed_up_question_ids)
    candidates: list[RankedClarificationGap] = []
    for gap in gaps:
        requirement_id = gap.requirement.requirement_id
        parent_id = gap.follow_up_of_question_id
        if (
            not gap.match.needs_clarification
            or gap.match.status == MatchStatus.SATISFIED
            or requirement_id in resolved_requirements
            or requirement_id in skipped_requirements
        ):
            continue
        if parent_id is None and requirement_id in asked_requirements:
            continue
        if parent_id is not None and (
            parent_id not in asked_questions
            or parent_id in followed_up_questions
        ):
            continue
        candidates.append(
            RankedClarificationGap(
                gap=gap,
                estimated_information_gain=estimate_information_gain(
                    importance=gap.requirement.importance,
                    status=gap.match.status,
                    has_related_evidence=bool(gap.related_evidence),
                    policy_version=policy.version,
                ),
            )
        )

    status_priority = {
        MatchStatus.PARTIAL: 0,
        MatchStatus.CLUE: 1,
        MatchStatus.NO_EVIDENCE: 2,
        MatchStatus.CANNOT_DETERMINE: 3,
        MatchStatus.NOT_EVALUATED: 4,
        MatchStatus.SATISFIED: 5,
    }
    if policy.ranking_mode == "legacy_priority":
        candidates.sort(
            key=lambda item: (
                -item.gap.requirement.importance,
                status_priority[item.gap.match.status],
                item.gap.requirement.normalized_skill.casefold(),
            )
        )
    else:
        candidates.sort(
            key=lambda item: (
                -item.estimated_information_gain,
                -item.gap.requirement.importance,
                0 if item.gap.follow_up_of_question_id is not None else 1,
                item.gap.requirement.normalized_skill.casefold(),
            )
        )

    above_threshold = [
        item
        for item in candidates
        if item.estimated_information_gain >= policy.minimum_information_gain
        and (
            item.estimated_information_gain > 0
            or policy.ranking_mode == "legacy_priority"
        )
    ]
    below_threshold = [
        item for item in candidates if item not in above_threshold
    ]
    return (
        above_threshold[:question_budget],
        above_threshold[question_budget:],
        below_threshold,
    )


def generate_clarification_questions(
    gaps: list[ClarificationGap],
    *,
    round_number: int,
    version: int,
    match_version: int,
    policy_version: str = DEFAULT_CLARIFICATION_POLICY_VERSION,
    history_index: ClarificationHistoryIndex | None = None,
    question_budget: int | None = None,
) -> ClarificationQuestionSet:
    policy = get_clarification_policy(policy_version)
    if round_number < 1 or round_number > policy.max_rounds:
        raise ValueError("澄清轮次超出固定政策。")
    history = history_index or ClarificationHistoryIndex()
    budget = (
        policy.max_questions_per_round
        if question_budget is None
        else question_budget
    )
    selected, deferred, below_threshold = rank_clarification_gaps(
        gaps,
        policy_version=policy.version,
        history_index=history,
        question_budget=budget,
    )
    candidate_count = len(selected) + len(deferred) + len(below_threshold)

    questions: list[ClarificationQuestion] = []
    for selection_rank, ranked_gap in enumerate(selected, start=1):
        gap = ranked_gap.gap
        skill = gap.requirement.normalized_skill
        dynamic_prompts = [
            (
                f"材料中已有与 {skill} 相关的证据线索 "
                f"{evidence.evidence_id}：「{evidence.claim}」。"
                "它只用于帮助回忆，请补充真实任务和个人贡献，不要顺着提示编造。"
            )
            for evidence in gap.related_evidence[:2]
        ]
        if not dynamic_prompts:
            dynamic_prompts = [f"可以回忆课程、个人项目或工作中是否实际使用过 {skill}。"]
        is_follow_up = gap.follow_up_of_question_id is not None
        purpose = (
            f"补齐上一次回答中仍缺少的 {skill} 关键细节"
            if is_follow_up
            else f"确认是否存在可支持 {skill} 要求的真实经历"
        )
        prompt = (
            f"请只补充你使用 {skill} 时缺少的任务、个人动作或结果；如果没有更多细节，可以直接说明。"
            if is_follow_up
            else f"你是否实际使用 {skill} 完成过具体任务？请先选择经历程度，再说明任务、个人动作和结果。"
        )
        question_id = stable_id(
            "question",
            version,
            round_number,
            gap.requirement.requirement_id,
            gap.follow_up_of_question_id or "initial",
        )
        questions.append(
            ClarificationQuestion(
                question_id=question_id,
                round_number=round_number,
                requirement_id=gap.requirement.requirement_id,
                related_evidence_ids=[
                    evidence.evidence_id for evidence in gap.related_evidence
                ],
                purpose=purpose,
                why_asked=(
                    f"当前 {skill} 的匹配状态为 {gap.match.status.value}，"
                    "补充真实细节可能改变匹配结论。"
                ),
                plain_language_explanation=(
                    f"系统现在只知道你可能接触过 {skill}，需要区分实际做过、做过类似任务、只了解或完全没做过。"
                ),
                prompt=prompt,
                dynamic_memory_prompts=dynamic_prompts,
                generic_examples=[
                    "结构示例：[任务背景]；我负责[个人动作]；使用[工具/方法]；得到[真实结果]。示例内容不能当作你的经历。"
                ],
                answer_fields=[
                    "任务",
                    "个人动作",
                    "工具或方法",
                    "遇到的问题",
                    "结果",
                    "个人决策",
                    "协作边界",
                ],
                truthfulness_reminder=(
                    "只填写真实做过且能够在面试中解释的内容；没有做过可以直接选择“完全没做过”。"
                ),
                follow_up_of_question_id=gap.follow_up_of_question_id,
                estimated_information_gain=(
                    ranked_gap.estimated_information_gain
                ),
                selection_rank=selection_rank,
            )
        )

    if questions:
        zero_question_reason = None
        stopping_suggestion = (
            "本轮回答验证后重新匹配；只对仍高于信息增益阈值且未超过总预算的缺口继续追问。"
        )
    elif budget == 0:
        zero_question_reason = "澄清问题总预算已经用完，停止继续提问。"
        stopping_suggestion = zero_question_reason
    elif candidate_count and below_threshold:
        zero_question_reason = (
            f"剩余缺口的信息增益均低于当前阈值 {policy.minimum_information_gain:.2f}。"
        )
        stopping_suggestion = zero_question_reason
    else:
        zero_question_reason = "当前没有仍可能通过澄清改变结论的高价值缺口。"
        stopping_suggestion = zero_question_reason

    return ClarificationQuestionSet(
        version=version,
        round_number=round_number,
        match_version=match_version,
        policy_version=policy_version,
        questions=questions,
        zero_question_reason=zero_question_reason,
        question_budget=budget,
        minimum_information_gain=policy.minimum_information_gain,
        candidate_gap_count=candidate_count,
        selected_information_gain_total=round(
            sum(question.estimated_information_gain for question in questions),
            policy.gain_precision,
        ),
        deferred_requirement_ids=[
            item.gap.requirement.requirement_id for item in deferred
        ],
        below_threshold_requirement_ids=[
            item.gap.requirement.requirement_id for item in below_threshold
        ],
        history_index_sha256=clarification_history_sha256(history),
        stopping_suggestion=stopping_suggestion,
    )


def validate_user_evidence(
    question: ClarificationQuestion,
    answer: ClarificationAnswerEvent,
    *,
    created_at: datetime,
    potential_conflicts: list[ClarificationAnswerEvent] | None = None,
) -> UserEvidenceValidation:
    if answer.question_id != question.question_id:
        raise ValueError("回答事件与当前澄清问题不一致。")

    conflicts = potential_conflicts or []
    positive_levels = {ExperienceLevel.DID, ExperienceLevel.DID_SIMILAR}
    has_conflict = any(
        previous.experience_level == ExperienceLevel.NEVER_DID
        and answer.experience_level in positive_levels
        or previous.experience_level in positive_levels
        and answer.experience_level == ExperienceLevel.NEVER_DID
        for previous in conflicts
        if previous.kind != AnswerEventKind.WITHDRAWN
    )
    validation_id = stable_id(
        "validation",
        question.question_id,
        answer.event_id,
        answer.raw_text,
    )

    if answer.kind == AnswerEventKind.WITHDRAWN:
        return UserEvidenceValidation(
            validation_id=validation_id,
            question_id=question.question_id,
            answer_event_id=answer.event_id,
            requirement_id=question.requirement_id,
            status=EvidenceValidationStatus.WITHDRAWN,
            unsupported_claims=["该回答已被用户撤回，不再作为有效证据。"],
            specificity_notes="撤回事件只改变当前有效性，不删除历史回答。",
            created_at=created_at,
        )
    if has_conflict:
        return UserEvidenceValidation(
            validation_id=validation_id,
            question_id=question.question_id,
            answer_event_id=answer.event_id,
            requirement_id=question.requirement_id,
            status=EvidenceValidationStatus.CONFLICT,
            conflict_with_event_ids=[event.event_id for event in conflicts],
            specificity_notes="当前经历程度与更早的有效回答冲突，不能自动选择更有利版本。",
            created_at=created_at,
        )
    if answer.experience_level == ExperienceLevel.NEVER_DID:
        return UserEvidenceValidation(
            validation_id=validation_id,
            question_id=question.question_id,
            answer_event_id=answer.event_id,
            requirement_id=question.requirement_id,
            status=EvidenceValidationStatus.UNSUPPORTED,
            unsupported_claims=["用户明确表示没有做过，不能生成相关能力证据。"],
            specificity_notes="该回答已经明确了能力缺口，无需诱导用户继续补充。",
            created_at=created_at,
        )

    details = answer.details
    detail_values = [] if details is None else [
        details.task,
        details.actions,
        details.tools_or_methods,
        details.challenge,
        details.result,
        details.decisions,
        details.collaboration_boundaries,
    ]
    detail_count = sum(bool(value and value.strip()) for value in detail_values)
    is_learned_only = answer.experience_level == ExperienceLevel.LEARNED_ONLY
    is_similar = answer.experience_level == ExperienceLevel.DID_SIMILAR
    needs_follow_up = not is_learned_only and detail_count < 3
    if is_learned_only or is_similar or needs_follow_up:
        status = EvidenceValidationStatus.PARTIALLY_SUPPORTED
    else:
        status = EvidenceValidationStatus.SUPPORTED

    high_risk = is_high_risk_claim_text(answer.raw_text)
    claim = ValidatedUserClaim(
        claim_id=stable_id("claim", validation_id, question.requirement_id),
        requirement_id=question.requirement_id,
        text=answer.raw_text,
        source_ref=AnswerSourceRef(
            answer_event_id=answer.event_id,
            start=0,
            end=len(answer.raw_text),
            text=answer.raw_text,
            locator=f"回答 {answer.event_id}，字符 1-{len(answer.raw_text)}",
        ),
        support_scope=(
            "只支持了解或学习经历，不支持实际项目能力。"
            if is_learned_only
            else "支持用户原话描述的相似经历，不能升级为完全相同的岗位任务。"
            if is_similar
            else "支持用户原话明确描述的任务、个人动作和结果范围。"
        ),
        high_risk=high_risk,
        user_confirmation_required=high_risk,
    )
    unsupported_claims: list[str] = []
    if is_learned_only:
        unsupported_claims.append("不能据此证明实际项目经验或独立交付能力。")
    elif needs_follow_up:
        unsupported_claims.append("当前细节不足以证明完整任务范围、个人贡献或未说明的量化结果。")

    return UserEvidenceValidation(
        validation_id=validation_id,
        question_id=question.question_id,
        answer_event_id=answer.event_id,
        requirement_id=question.requirement_id,
        status=status,
        supported_claims=[claim],
        unsupported_claims=unsupported_claims,
        specificity_notes=(
            f"结构化回答覆盖 {detail_count}/7 个细节维度；"
            + (
                "经历程度仅为了解。"
                if is_learned_only
                else "需要一次有界追问补充关键细节。"
                if needs_follow_up
                else "当前具体度足以限定支持范围。"
            )
        ),
        follow_up_recommended=needs_follow_up,
        follow_up_reason=(
            "缺少至少三个关键细节维度，追问可能改变匹配结论。"
            if needs_follow_up
            else None
        ),
        created_at=created_at,
    )


def generate_resume_optimization_plan(
    requirements: RequirementSet,
    evidence_set: EvidenceSet,
    matches: MatchSet,
    user_validations: list[UserEvidenceValidation],
    *,
    version: int,
    policy_version: str = "m2-optimization-v1",
) -> OptimizationPlan:
    requirement_by_id = {
        requirement.requirement_id: requirement
        for requirement in requirements.requirements
    }
    source_text_by_id = {
        evidence.evidence_id: evidence.claim for evidence in evidence_set.evidences
    }
    user_claim_ids: set[str] = set()
    for validation in user_validations:
        if validation.status not in {
            EvidenceValidationStatus.SUPPORTED,
            EvidenceValidationStatus.PARTIALLY_SUPPORTED,
        }:
            continue
        for claim in validation.supported_claims:
            if claim.user_confirmation_required:
                continue
            user_claim_ids.add(claim.claim_id)
            source_text_by_id[claim.claim_id] = claim.text

    actions: list[OptimizationPlanAction] = []
    for match in matches.matches:
        requirement = requirement_by_id[match.requirement_id]
        source_id = match.primary_evidence_id
        source_text = source_text_by_id.get(source_id) if source_id else None
        is_gap = (
            match.status in {
                MatchStatus.NO_EVIDENCE,
                MatchStatus.CANNOT_DETERMINE,
                MatchStatus.NOT_EVALUATED,
            }
            or source_text is None
        )
        if is_gap:
            actions.append(
                OptimizationPlanAction(
                    change_id=stable_id(
                        "change",
                        version,
                        requirement.requirement_id,
                        OptimizationChangeType.GAP_ACTION.value,
                    ),
                    priority=requirement.importance,
                    change_type=OptimizationChangeType.GAP_ACTION,
                    target_section="能力补强",
                    proposed_direction=(
                        f"当前 {requirement.normalized_skill} 缺少可进入简历的有效证据；"
                        "先完成真实练习、项目或冲突确认，再重新进入证据验证。"
                    ),
                    related_requirement_ids=[requirement.requirement_id],
                    expected_benefit="明确文案无法修复的能力或证据缺口，避免为了匹配 JD 编造经历。",
                    preserve_constraints=[
                        "do_not_add_new_facts",
                        "do_not_write_gap_as_experience",
                        "require_user_decision",
                    ],
                    truthfulness_risk=TruthfulnessRisk.LOW,
                    wording_strength=1,
                    confirmation_mode=ConfirmationMode.ITEM_REQUIRED,
                    executable=False,
                )
            )
            continue

        is_user_claim = source_id in user_claim_ids
        high_risk = is_high_risk_claim_text(source_text)
        change_type = (
            OptimizationChangeType.EXPAND
            if is_user_claim
            else OptimizationChangeType.REWRITE
        )
        is_partial = match.status in {MatchStatus.PARTIAL, MatchStatus.CLUE}
        actions.append(
            OptimizationPlanAction(
                change_id=stable_id(
                    "change",
                    version,
                    requirement.requirement_id,
                    change_type.value,
                    source_id,
                ),
                priority=requirement.importance,
                change_type=change_type,
                target_section="项目经历",
                target_item_id=source_id,
                original_text=None if is_user_claim else source_text,
                proposed_direction=(
                    f"只在来源原文支持的范围内突出 {requirement.normalized_skill}；"
                    + (
                        "保持学习、相似经历或有限参与的措辞强度。"
                        if is_partial
                        else "不增加新的职责、结果、指标或技能强度。"
                    )
                ),
                proposed_text=source_text,
                related_requirement_ids=[requirement.requirement_id],
                supporting_evidence_ids=[source_id],
                expected_benefit="让招聘者更快看到当前材料中已经存在的岗位相关证据。",
                preserve_constraints=[
                    "do_not_add_new_facts",
                    "do_not_exceed_evidence_scope",
                    *(
                        ["preserve_limited_experience_scope"]
                        if is_partial
                        else []
                    ),
                    *(
                        [
                            "preserve_metric_wording",
                            "require_high_risk_confirmation",
                        ]
                        if high_risk
                        else []
                    ),
                ],
                truthfulness_risk=(
                    TruthfulnessRisk.HIGH
                    if high_risk
                    else TruthfulnessRisk.MEDIUM
                    if is_user_claim
                    else TruthfulnessRisk.LOW
                ),
                wording_strength=2 if is_partial else 3,
                confirmation_mode=(
                    ConfirmationMode.ITEM_REQUIRED
                    if is_user_claim or high_risk
                    else ConfirmationMode.BATCH_ELIGIBLE
                ),
                changes_fact_scope=is_user_claim,
                needs_interview_coaching=is_user_claim or is_partial,
            )
        )

    actions.sort(key=lambda action: (-action.priority, action.change_id))
    return OptimizationPlan(
        version=version,
        requirement_version=requirements.version,
        evidence_version=evidence_set.version,
        match_version=matches.version,
        clarification_version=matches.clarification_version or 1,
        policy_version=policy_version,
        actions=actions,
        zero_action_reason=None if actions else "当前没有需要执行或确认的优化动作。",
    )


def generate_targeted_resume(
    requirements: RequirementSet,
    plan: OptimizationPlan,
    decisions: OptimizationDecisionLedger,
    available_facts: list[GenerationFact],
    *,
    material_version: int,
    version: int,
    created_at: datetime,
    policy_version: str = "m2-generation-v1",
) -> ResumeDraft:
    if not decisions.locked or decisions.plan_version != plan.version:
        raise ValueError("只有已锁定的优化方案才能进入简历生成。")

    fact_by_id = {fact.source_id: fact for fact in available_facts}
    base_facts = [
        fact
        for fact in available_facts
        if fact.source_type == FactSourceType.RESUME_MATERIAL
    ]
    if len(base_facts) != 1:
        raise ValueError("生成上下文必须包含唯一的原始简历基线。")
    base_fact = base_facts[0]
    latest_decision_by_action = {}
    for event in decisions.events:
        latest_decision_by_action[event.change_id] = event

    base_related_requirement_ids = list(dict.fromkeys(
        requirement_id
        for action in plan.actions
        if any(
            source_id in fact_by_id
            and fact_by_id[source_id].source_type == FactSourceType.RESUME_EVIDENCE
            for source_id in action.supporting_evidence_ids
        )
        for requirement_id in action.related_requirement_ids
    ))

    original_section_id = "section-original-resume"
    original_claim = FinalResumeClaim(
        final_claim_id=stable_id("final-claim", version, base_fact.source_id),
        section_id=original_section_id,
        final_text=base_fact.source_text,
        source_evidence=[
            FinalClaimSource(
                source_type=base_fact.source_type,
                source_id=base_fact.source_id,
                source_text=base_fact.source_text,
            )
        ],
        agent_transformation="完整保留用户提交的原始简历基线，未增加事实。",
        related_requirement_ids=base_related_requirement_ids,
        user_confirmed=base_fact.user_confirmed,
        high_risk=base_fact.high_risk,
        truthfulness_status=TruthfulnessStatus.MATERIAL_SUPPORTED,
        factual_support=FactualSupport.FULL,
        articulation_readiness=ArticulationReadiness.CLEAR,
        defensibility_status=DefensibilityStatus.READY,
    )
    claims = [original_claim]
    modification_records: list[ResumeModificationRecord] = []
    supplemental_claim_ids: list[str] = []
    unexecuted_action_ids: list[str] = []
    protected_action_ids: list[str] = []
    risk_flags: list[str] = []

    for action in plan.actions:
        decision = latest_decision_by_action[action.change_id]
        accepted = decision.kind in {
            OptimizationDecisionKind.ACCEPTED,
            OptimizationDecisionKind.ACCEPTED_WITH_EDIT,
        }
        selected_text = (
            decision.edited_text
            if decision.kind == OptimizationDecisionKind.ACCEPTED_WITH_EDIT
            else action.proposed_text
        )
        executed = False
        reason: str
        after_text: str | None = None

        if decision.kind in {
            OptimizationDecisionKind.KEEP_ORIGINAL,
            OptimizationDecisionKind.REJECTED,
        }:
            protected_action_ids.append(action.change_id)
            reason = "用户明确要求保留原文或拒绝该动作，生成器不得修改。"
        elif not accepted:
            reason = "锁定快照包含不可执行决定，生成器安全跳过。"
        elif not action.executable or action.change_type == OptimizationChangeType.GAP_ACTION:
            unexecuted_action_ids.append(action.change_id)
            reason = "Gap action 只描述能力补强任务，不是可执行简历内容。"
        elif action.change_type == OptimizationChangeType.EXPAND:
            fact = next(
                (
                    fact_by_id[source_id]
                    for source_id in action.supporting_evidence_ids
                    if source_id in fact_by_id
                ),
                None,
            )
            if fact is None or selected_text != fact.source_text:
                unexecuted_action_ids.append(action.change_id)
                reason = "已接受动作缺少当前有效来源，未执行并交由门禁阻断。"
            else:
                supplemental_section_id = "section-confirmed-supplement"
                claim_id = stable_id(
                    "final-claim",
                    version,
                    action.change_id,
                    fact.source_id,
                )
                claims.append(
                    FinalResumeClaim(
                        final_claim_id=claim_id,
                        section_id=supplemental_section_id,
                        final_text=selected_text,
                        source_evidence=[
                            FinalClaimSource(
                                source_type=fact.source_type,
                                source_id=fact.source_id,
                                source_text=fact.source_text,
                            )
                        ],
                        agent_transformation="按已锁定 Expand 动作使用用户确认原文，未补充来源外细节。",
                        related_requirement_ids=action.related_requirement_ids,
                        authorized_change_id=action.change_id,
                        user_confirmed=fact.user_confirmed,
                        high_risk=fact.high_risk,
                        truthfulness_status=(
                            TruthfulnessStatus.USER_CONFIRMED
                            if fact.factual_support == FactualSupport.FULL
                            else TruthfulnessStatus.PARTIALLY_SUPPORTED
                        ),
                        factual_support=fact.factual_support,
                        articulation_readiness=(
                            ArticulationReadiness.COACHING_NEEDED
                            if action.needs_interview_coaching
                            else ArticulationReadiness.CLEAR
                        ),
                        defensibility_status=(
                            DefensibilityStatus.COACHING_NEEDED
                            if action.needs_interview_coaching
                            else DefensibilityStatus.READY
                        ),
                        unsupported_claims=(
                            ["不得扩大到当前用户回答和支持范围之外的职责、结果或技能强度。"]
                            if fact.factual_support == FactualSupport.PARTIAL
                            else []
                        ),
                    )
                )
                supplemental_claim_ids.append(claim_id)
                executed = True
                after_text = selected_text
                reason = "已按锁定动作和用户确认的来源原文加入补充经历。"
                if action.needs_interview_coaching:
                    risk_flags.append(f"动作 {action.change_id} 需要面试表达辅导。")
        elif action.change_type in {
            OptimizationChangeType.REWRITE,
            OptimizationChangeType.COMPRESS,
        }:
            executed = True
            after_text = selected_text
            reason = "当前确定性生成器验证并保留来源约束内的措辞，没有增加新事实。"
        else:
            unexecuted_action_ids.append(action.change_id)
            reason = "当前合成简历缺少可安全定位的结构单元，已接受动作未执行并明确报告。"

        modification_records.append(
            ResumeModificationRecord(
                change_id=action.change_id,
                decision_id=decision.decision_id,
                executed=executed,
                before_text=action.original_text,
                after_text=after_text,
                reason=reason,
            )
        )

    sections = [
        ResumeSection(
            section_id=original_section_id,
            title="原始简历内容",
            claim_ids=[original_claim.final_claim_id],
        )
    ]
    if supplemental_claim_ids:
        sections.append(
            ResumeSection(
                section_id="section-confirmed-supplement",
                title="已确认的岗位相关补充",
                claim_ids=supplemental_claim_ids,
            )
        )
    rendered_text = "\n".join(claim.final_text for claim in claims)
    return ResumeDraft(
        draft_id=stable_id(
            "resume-draft",
            version,
            plan.version,
            decisions.version,
            rendered_text,
        ),
        version=version,
        material_version=material_version,
        requirement_version=requirements.version,
        evidence_version=plan.evidence_version,
        clarification_version=plan.clarification_version,
        plan_version=plan.version,
        decision_ledger_version=decisions.version,
        generation_policy_version=policy_version,
        sections=sections,
        claims=claims,
        modification_records=modification_records,
        unexecuted_action_ids=unexecuted_action_ids,
        protected_action_ids=protected_action_ids,
        risk_flags=list(dict.fromkeys(risk_flags)),
        rendered_text=rendered_text,
        created_at=created_at,
    )


def calculate_resume_rule_metrics(
    draft: ResumeDraft,
    requirements: RequirementSet,
    *,
    visibility_position_discounts: tuple[float, float, float] = (1.0, 0.7, 0.4),
) -> ResumeRuleMetrics:
    if (
        len(visibility_position_discounts) != 3
        or any(value < 0 or value > 1 for value in visibility_position_discounts)
    ):
        raise ValueError("可见性位置折扣必须是三个 0–1 参数。")
    covered_requirement_ids = {
        requirement_id
        for claim in draft.claims
        for requirement_id in claim.related_requirement_ids
    }
    core_requirements = [
        requirement
        for requirement in requirements.requirements
        if requirement.requirement_type == RequirementType.CORE
    ]
    high_weight_requirements = [
        requirement for requirement in requirements.requirements
        if requirement.importance >= 4
    ]
    claim_by_id = {claim.final_claim_id: claim for claim in draft.claims}
    ordered_claims = [
        claim_by_id[claim_id]
        for section in draft.sections
        for claim_id in section.claim_ids
    ]
    first_position_by_requirement: dict[str, int] = {}
    for position, claim in enumerate(ordered_claims):
        for requirement_id in claim.related_requirement_ids:
            first_position_by_requirement.setdefault(requirement_id, position)
    total_high_weight_importance = sum(
        requirement.importance for requirement in high_weight_requirements
    )
    weighted_visibility_points = 0.0
    for requirement in high_weight_requirements:
        position = first_position_by_requirement.get(requirement.requirement_id)
        if position is None:
            continue
        tier = min(2, position * 3 // len(ordered_claims))
        weighted_visibility_points += (
            requirement.importance * visibility_position_discounts[tier]
        )
    traceable = sum(bool(claim.source_evidence) for claim in draft.claims)
    high_risk_claims = [claim for claim in draft.claims if claim.high_risk]
    high_risk_confirmed = sum(claim.user_confirmed for claim in high_risk_claims)
    articulation_clear = sum(
        claim.articulation_readiness == ArticulationReadiness.CLEAR
        for claim in draft.claims
    )
    duplicate_claim_count = len(draft.claims) - len({
        claim.final_text for claim in draft.claims
    })
    return ResumeRuleMetrics(
        draft_id=draft.draft_id,
        unique_claim_count=len({claim.final_text for claim in draft.claims}),
        traceable_claim_ratio=round(traceable / len(draft.claims), 4),
        high_risk_confirmation_ratio=(
            round(high_risk_confirmed / len(high_risk_claims), 4)
            if high_risk_claims
            else 1.0
        ),
        core_requirement_coverage=(
            round(
                sum(
                    requirement.requirement_id in covered_requirement_ids
                    for requirement in core_requirements
                ) / len(core_requirements),
                4,
            )
            if core_requirements
            else 1.0
        ),
        high_weight_requirement_coverage=(
            round(
                sum(
                    requirement.requirement_id in covered_requirement_ids
                    for requirement in high_weight_requirements
                ) / len(high_weight_requirements),
                4,
            )
            if high_weight_requirements
            else 1.0
        ),
        weighted_visibility=(
            round(
                weighted_visibility_points / total_high_weight_importance,
                4,
            )
            if high_weight_requirements
            else 1.0
        ),
        articulation_clear_ratio=round(
            articulation_clear / len(draft.claims),
            4,
        ),
        evidence_density_per_100_chars=round(
            len({claim.final_text for claim in draft.claims})
            / max(1, len(draft.rendered_text))
            * 100,
            4,
        ),
        repeated_whitespace_count=len(re.findall(r"[ \t]{2,}", draft.rendered_text)),
        duplicate_claim_count=duplicate_claim_count,
    )


def normalize_safe_resume_text(text: str) -> str:
    return re.sub(r"[ \t]{2,}", " ", text)


def review_resume_and_generate_defense_pack(
    *,
    phase: ReviewToolPhase,
    job_description: str,
    requirements: RequirementSet,
    resume_snapshot: ReviewResumeSnapshot,
    available_facts: list[GenerationFact],
    created_at: datetime,
    rule_metrics: ResumeRuleMetrics | None = None,
    review_attempt: int | None = None,
    approved_review_id: str | None = None,
    policy_version: str = "m2-reviewer-v1",
) -> ReviewToolResult:
    fact_ids = {fact.source_id for fact in available_facts}
    if phase == ReviewToolPhase.REVIEW:
        if rule_metrics is None or review_attempt is None:
            raise ValueError("独立评审阶段缺少规则指标或评审轮次。")
        findings: list[ReviewFinding] = []
        claim_by_id = {
            claim.final_claim_id: claim for claim in resume_snapshot.claims
        }
        for claim in resume_snapshot.claims:
            source_ids = [source.source_id for source in claim.source_evidence]
            if any(source_id not in fact_ids for source_id in source_ids):
                findings.append(
                    ReviewFinding(
                        finding_id=stable_id("finding", review_attempt, claim.final_claim_id, "source"),
                        draft_id=resume_snapshot.draft_id,
                        final_claim_id=claim.final_claim_id,
                        anchored_text=claim.final_text,
                        related_requirement_ids=claim.related_requirement_ids,
                        source_ids=source_ids,
                        rubric=ReviewRubric.TRUTHFULNESS_SOURCE,
                        severity=ReviewSeverity.BLOCKER,
                        message="该 claim 的来源不在当前有效事实白名单中。",
                        suggested_fix="删除该 claim 或恢复有效来源并重新通过生成门禁。",
                    )
                )
            if claim.high_risk and not claim.user_confirmed:
                findings.append(
                    ReviewFinding(
                        finding_id=stable_id("finding", review_attempt, claim.final_claim_id, "high-risk"),
                        draft_id=resume_snapshot.draft_id,
                        final_claim_id=claim.final_claim_id,
                        anchored_text=claim.final_text,
                        related_requirement_ids=claim.related_requirement_ids,
                        source_ids=source_ids,
                        rubric=ReviewRubric.TRUTHFULNESS_SOURCE,
                        severity=ReviewSeverity.BLOCKER,
                        message="高风险 claim 缺少用户确认。",
                        suggested_fix="返回确认节点，不能自动返修或静默删除确认要求。",
                    )
                )
            if re.search(r"[ \t]{2,}", claim.final_text):
                findings.append(
                    ReviewFinding(
                        finding_id=stable_id("finding", review_attempt, claim.final_claim_id, "whitespace"),
                        draft_id=resume_snapshot.draft_id,
                        final_claim_id=claim.final_claim_id,
                        anchored_text=claim.final_text,
                        related_requirement_ids=claim.related_requirement_ids,
                        source_ids=source_ids,
                        rubric=ReviewRubric.CLARITY,
                        severity=ReviewSeverity.MINOR,
                        message="文本包含重复空白，影响局部清晰度但不改变事实。",
                        suggested_fix="只合并重复空白，保持文字、来源和语义不变。",
                        auto_repair_eligible=True,
                    )
                )

        covered_requirement_ids = {
            requirement_id
            for claim in resume_snapshot.claims
            for requirement_id in claim.related_requirement_ids
        }
        for requirement in requirements.requirements:
            if (
                requirement.importance >= 4
                and requirement.requirement_id not in covered_requirement_ids
            ):
                findings.append(
                    ReviewFinding(
                        finding_id=stable_id("finding", review_attempt, requirement.requirement_id, "coverage"),
                        draft_id=resume_snapshot.draft_id,
                        anchored_text=resume_snapshot.rendered_text[:200],
                        related_requirement_ids=[requirement.requirement_id],
                        rubric=ReviewRubric.REQUIREMENT_COVERAGE,
                        severity=ReviewSeverity.MAJOR,
                        message=f"重要要求 {requirement.normalized_skill} 缺少可见证据。",
                        suggested_fix="返回优化方案或证据阶段处理；不得通过新增无来源 claim 自动修复。",
                    )
                )

        duplicate_texts = {
            text
            for text in (claim.final_text for claim in resume_snapshot.claims)
            if sum(
                other.final_text == text for other in resume_snapshot.claims
            ) > 1
        }
        for text in duplicate_texts:
            duplicated_claim = next(
                claim for claim in claim_by_id.values() if claim.final_text == text
            )
            findings.append(
                ReviewFinding(
                    finding_id=stable_id("finding", review_attempt, text, "duplicate"),
                    draft_id=resume_snapshot.draft_id,
                    final_claim_id=duplicated_claim.final_claim_id,
                    anchored_text=text,
                    related_requirement_ids=duplicated_claim.related_requirement_ids,
                    source_ids=[
                        source.source_id for source in duplicated_claim.source_evidence
                    ],
                    rubric=ReviewRubric.EVIDENCE_DENSITY,
                    severity=ReviewSeverity.SUGGESTION,
                    message="存在内容相同的 claim，可在不损失来源的前提下考虑合并展示。",
                    suggested_fix="仅作为可选建议，不自动删除或合并事实 claim。",
                )
            )

        blocking = any(
            finding.severity in {ReviewSeverity.BLOCKER, ReviewSeverity.MAJOR}
            for finding in findings
        )
        context_payload = "|".join(
            (
                job_description,
                requirements.model_dump_json(),
                resume_snapshot.model_dump_json(),
                "|".join(sorted(fact_ids)),
                rule_metrics.model_dump_json(),
            )
        )
        report = ReviewReport(
            review_id=stable_id(
                "review",
                review_attempt,
                resume_snapshot.draft_id,
                context_payload,
            ),
            review_attempt=review_attempt,
            draft_id=resume_snapshot.draft_id,
            draft_version=resume_snapshot.draft_version,
            reviewer_policy_version=policy_version,
            reviewer_context_fingerprint=hashlib.sha256(
                context_payload.encode("utf-8")
            ).hexdigest(),
            rule_metrics=rule_metrics,
            findings=findings,
            hard_gate_passed=True,
            final_output_eligible=not blocking,
            created_at=created_at,
        )
        return ReviewToolResult(
            phase=ReviewToolPhase.REVIEW,
            review_report=report,
        )

    if approved_review_id is None:
        raise ValueError("应答包阶段必须绑定已通过的 ReviewReport。")
    requirement_by_id = {
        requirement.requirement_id: requirement
        for requirement in requirements.requirements
    }
    eligible_claims = [
        claim
        for claim in resume_snapshot.claims
        if any(
            requirement_by_id[requirement_id].importance >= 4
            for requirement_id in claim.related_requirement_ids
            if requirement_id in requirement_by_id
        )
    ]
    eligible_claims.sort(
        key=lambda claim: (
            -max(
                requirement_by_id[requirement_id].importance
                for requirement_id in claim.related_requirement_ids
                if requirement_id in requirement_by_id
            ),
            claim.final_claim_id,
        )
    )
    items: list[DefensePackItem] = []
    for claim in eligible_claims[:5]:
        skills = [
            requirement_by_id[requirement_id].normalized_skill
            for requirement_id in claim.related_requirement_ids
            if requirement_id in requirement_by_id
        ]
        items.append(
            DefensePackItem(
                defense_item_id=stable_id(
                    "defense",
                    resume_snapshot.draft_id,
                    claim.final_claim_id,
                ),
                final_claim_id=claim.final_claim_id,
                related_requirement_ids=claim.related_requirement_ids,
                source_ids=[source.source_id for source in claim.source_evidence],
                answer_30_seconds=claim.final_text,
                answer_90_seconds=claim.final_text,
                frequent_follow_ups=[
                    f"请说明你在 {skill} 相关任务中的个人动作和边界。"
                    for skill in skills
                ] or ["请说明这段经历中的个人动作和协作边界。"],
                answer_key_points=[claim.final_text],
                concepts_to_review=skills,
                do_not_overstate=["不要超出已确认原文、个人贡献和来源支持范围。"],
            )
        )
    defense_pack = DefensePackSet(
        defense_pack_id=stable_id(
            "defense-pack",
            resume_snapshot.draft_id,
            approved_review_id,
        ),
        draft_id=resume_snapshot.draft_id,
        approved_review_id=approved_review_id,
        items=items,
        zero_item_reason=(
            None
            if items
            else "当前通过版本没有重要度 4–5 且带来源的关键经历。"
        ),
        created_at=created_at,
    )
    return ReviewToolResult(
        phase=ReviewToolPhase.DEFENSE_PACK,
        defense_pack=defense_pack,
    )


def repair_resume_draft(
    draft: ResumeDraft,
    findings: list[ReviewFinding],
    *,
    created_at: datetime,
) -> ResumeDraft:
    if draft.repair_attempt >= 1:
        raise ValueError("每个简历生成版本最多允许一次自动返修。")
    eligible = [finding for finding in findings if finding.auto_repair_eligible]
    if not eligible:
        raise ValueError("当前 Reviewer 发现没有符合边界的自动返修项。")
    claim_by_id = {claim.final_claim_id: claim for claim in draft.claims}
    repair_records: list[ResumeRepairRecord] = []
    for finding in eligible:
        if (
            finding.severity != ReviewSeverity.MINOR
            or finding.rubric != ReviewRubric.CLARITY
            or finding.final_claim_id not in claim_by_id
        ):
            raise ValueError("返修器只允许处理已锚定 claim 的低风险清晰度问题。")
        claim = claim_by_id[finding.final_claim_id]
        repaired_text = normalize_safe_resume_text(claim.final_text)
        if repaired_text == claim.final_text:
            raise ValueError("返修提案没有产生允许范围内的确定性变化。")
        claim_by_id[finding.final_claim_id] = claim.model_copy(
            update={
                "final_text": repaired_text,
                "agent_transformation": (
                    claim.agent_transformation + " 自动返修仅合并重复空白。"
                ),
            },
            deep=True,
        )
        repair_records.append(
            ResumeRepairRecord(
                repair_id=stable_id("repair", draft.draft_id, finding.finding_id),
                finding_id=finding.finding_id,
                final_claim_id=claim.final_claim_id,
                before_text=claim.final_text,
                after_text=repaired_text,
                repair_scope="只合并重复空白，不改变来源、事实或结构。",
            )
        )
    repaired_claims = [claim_by_id[claim.final_claim_id] for claim in draft.claims]
    repaired_text = "\n".join(
        claim_by_id[claim_id].final_text
        for section in draft.sections
        for claim_id in section.claim_ids
    )
    data = draft.model_dump()
    data.update(
        draft_id=stable_id("resume-draft", draft.version + 1, draft.draft_id, repaired_text),
        version=draft.version + 1,
        parent_draft_id=draft.draft_id,
        claims=repaired_claims,
        repair_attempt=1,
        repair_records=repair_records,
        rendered_text=repaired_text,
        created_at=created_at,
    )
    return ResumeDraft.model_validate(data)

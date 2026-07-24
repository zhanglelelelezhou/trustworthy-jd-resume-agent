from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping

from .domain import (
    CoverageScoreComponent,
    CoverageScoreContribution,
    EvidenceSet,
    MatchScore,
    MatchScoreStage,
    MatchSet,
    MatchStatus,
    RequirementSet,
    ResumeCoverageScore,
    ResumeRuleMetrics,
    ScoreContribution,
    ScoreEvidenceClass,
)


@dataclass(frozen=True)
class MatchScorePolicy:
    version: str
    base_scores: Mapping[MatchStatus, float]
    evidence_coefficients: Mapping[ScoreEvidenceClass, float]
    duplicate_discounts: tuple[float, ...]
    minimum_single_value_coverage: float
    coverage_weights: Mapping[CoverageScoreComponent, float]
    visibility_position_discounts: tuple[float, float, float]
    specificity_density_target_per_100_chars: float
    value_precision: int
    coverage_precision: int
    change_reason: str
    calibration_status: str


def _policy(
    *,
    version: str,
    evidence_coefficients: Mapping[ScoreEvidenceClass, float],
    duplicate_discounts: tuple[float, ...],
    minimum_single_value_coverage: float,
    change_reason: str,
    calibration_status: str,
) -> MatchScorePolicy:
    policy = MatchScorePolicy(
        version=version,
        base_scores=MappingProxyType({
            MatchStatus.SATISFIED: 100.0,
            MatchStatus.PARTIAL: 60.0,
            MatchStatus.CLUE: 30.0,
            MatchStatus.NO_EVIDENCE: 0.0,
            MatchStatus.CANNOT_DETERMINE: 0.0,
            MatchStatus.NOT_EVALUATED: 0.0,
        }),
        evidence_coefficients=MappingProxyType(dict(evidence_coefficients)),
        duplicate_discounts=duplicate_discounts,
        minimum_single_value_coverage=minimum_single_value_coverage,
        coverage_weights=MappingProxyType({
            CoverageScoreComponent.CORE_COVERAGE: 0.4,
            CoverageScoreComponent.WEIGHTED_VISIBILITY: 0.2,
            CoverageScoreComponent.SPECIFICITY_DENSITY: 0.2,
            CoverageScoreComponent.TRUTHFULNESS_TRACEABILITY: 0.2,
        }),
        visibility_position_discounts=(1.0, 0.7, 0.4),
        specificity_density_target_per_100_chars=1.0,
        value_precision=1,
        coverage_precision=4,
        change_reason=change_reason,
        calibration_status=calibration_status,
    )
    _validate_policy(policy)
    return policy


def _validate_policy(policy: MatchScorePolicy) -> None:
    base = policy.base_scores
    if not (
        base[MatchStatus.SATISFIED]
        >= base[MatchStatus.PARTIAL]
        >= base[MatchStatus.CLUE]
        >= base[MatchStatus.NO_EVIDENCE]
    ):
        raise ValueError("评分状态基础分必须保持单调。")
    coefficients = policy.evidence_coefficients
    if not (
        coefficients[ScoreEvidenceClass.MATERIAL_EXPLICIT]
        >= coefficients[ScoreEvidenceClass.USER_SPECIFIC]
        >= coefficients[ScoreEvidenceClass.USER_AMBIGUOUS]
        >= coefficients[ScoreEvidenceClass.LEARNED_ONLY]
        >= coefficients[ScoreEvidenceClass.NONE_OR_UNUSABLE]
    ):
        raise ValueError("证据来源系数必须保持单调。")
    if (
        not policy.duplicate_discounts
        or any(value < 0 or value > 1 for value in policy.duplicate_discounts)
        or any(
            earlier < later
            for earlier, later in zip(
                policy.duplicate_discounts,
                policy.duplicate_discounts[1:],
                strict=False,
            )
        )
    ):
        raise ValueError("重复证据折扣必须位于 0–1 且单调不增。")
    if not 0 <= policy.minimum_single_value_coverage <= 1:
        raise ValueError("单值展示覆盖门槛必须位于 0–1。")


    if (
        set(policy.coverage_weights) != set(CoverageScoreComponent)
        or any(weight < 0 or weight > 1 for weight in policy.coverage_weights.values())
        or abs(sum(policy.coverage_weights.values()) - 1.0) > 1e-9
    ):
        raise ValueError("优化后覆盖分的四项权重必须非负且总和为 1。")
    if (
        len(policy.visibility_position_discounts) != 3
        or any(
            value < 0 or value > 1
            for value in policy.visibility_position_discounts
        )
        or any(
            earlier < later
            for earlier, later in zip(
                policy.visibility_position_discounts,
                policy.visibility_position_discounts[1:],
                strict=False,
            )
        )
    ):
        raise ValueError("可见性位置折扣必须包含三个单调不增的 0–1 参数。")
    if policy.specificity_density_target_per_100_chars <= 0:
        raise ValueError("具体性密度目标必须大于 0。")


_LEGACY_COEFFICIENTS = {
    evidence_class: 1.0
    for evidence_class in ScoreEvidenceClass
}
_LEGACY_COEFFICIENTS[ScoreEvidenceClass.NONE_OR_UNUSABLE] = 0.0

_M4_COEFFICIENTS = {
    ScoreEvidenceClass.MATERIAL_EXPLICIT: 1.0,
    ScoreEvidenceClass.USER_SPECIFIC: 0.8,
    ScoreEvidenceClass.USER_AMBIGUOUS: 0.4,
    ScoreEvidenceClass.LEARNED_ONLY: 0.2,
    ScoreEvidenceClass.NONE_OR_UNUSABLE: 0.0,
}

LEGACY_SCORE_POLICY_VERSION = "m1-score-v1"
M4_SCORE_POLICY_V1 = "m4-score-policy-v1"
DEFAULT_SCORE_POLICY_VERSION = "m4-score-policy-v2"

_POLICIES = MappingProxyType({
    LEGACY_SCORE_POLICY_VERSION: _policy(
        version=LEGACY_SCORE_POLICY_VERSION,
        evidence_coefficients=_LEGACY_COEFFICIENTS,
        duplicate_discounts=(1.0, 0.8),
        minimum_single_value_coverage=1.0,
        change_reason="保留 M1 已提交会话的原始确定性计算语义。",
        calibration_status="legacy_reproducibility_only",
    ),
    M4_SCORE_POLICY_V1: _policy(
        version=M4_SCORE_POLICY_V1,
        evidence_coefficients=_M4_COEFFICIENTS,
        duplicate_discounts=(1.0, 0.7, 0.4),
        minimum_single_value_coverage=1.0,
        change_reason=(
            "M4.3K 将基础分、证据系数、重复折扣、覆盖门槛和舍入规则"
            "纳入不可变策略，并补齐逐项可复算明细。"
        ),
        calibration_status="mvp_initial_parameters_pending_offline_calibration",
    ),
    DEFAULT_SCORE_POLICY_VERSION: _policy(
        version=DEFAULT_SCORE_POLICY_VERSION,
        evidence_coefficients=_M4_COEFFICIENTS,
        duplicate_discounts=(1.0, 0.7, 0.4),
        minimum_single_value_coverage=1.0,
        change_reason=(
            "M4.3L 在不改变前两阶段计分参数的前提下，加入版本化的最终覆盖分"
            "四项权重、可见性位置折扣与具体性密度目标。"
        ),
        calibration_status="mvp_initial_parameters_pending_offline_calibration",
    ),
})


def get_match_score_policy(version: str) -> MatchScorePolicy:
    try:
        return _POLICIES[version]
    except KeyError as exc:
        raise ValueError(f"未知或未批准的评分策略版本：{version}") from exc


def registered_match_score_policy_versions() -> tuple[str, ...]:
    return tuple(_POLICIES)


def _score_stage(matches: MatchSet) -> MatchScoreStage:
    return (
        MatchScoreStage.CLARIFIED
        if matches.clarification_version is not None
        else MatchScoreStage.INITIAL
    )


def _evidence_class(
    *,
    stage: MatchScoreStage,
    status: MatchStatus,
    primary_evidence_id: str | None,
    original_evidence_ids: set[str],
) -> ScoreEvidenceClass:
    if primary_evidence_id is None or status in {
        MatchStatus.NO_EVIDENCE,
        MatchStatus.CANNOT_DETERMINE,
        MatchStatus.NOT_EVALUATED,
    }:
        return ScoreEvidenceClass.NONE_OR_UNUSABLE
    if stage == MatchScoreStage.INITIAL or primary_evidence_id in original_evidence_ids:
        return ScoreEvidenceClass.MATERIAL_EXPLICIT
    if status == MatchStatus.SATISFIED:
        return ScoreEvidenceClass.USER_SPECIFIC
    if status == MatchStatus.PARTIAL:
        return ScoreEvidenceClass.USER_AMBIGUOUS
    return ScoreEvidenceClass.LEARNED_ONLY


def _duplicate_discount(policy: MatchScorePolicy, usage_index: int) -> float:
    return policy.duplicate_discounts[
        min(usage_index, len(policy.duplicate_discounts) - 1)
    ]


def calculate_match_score(
    requirements: RequirementSet,
    evidence_set: EvidenceSet,
    matches: MatchSet,
    policy_version: str = DEFAULT_SCORE_POLICY_VERSION,
) -> MatchScore:
    if (
        matches.requirement_version != requirements.version
        or matches.evidence_version != evidence_set.version
    ):
        raise ValueError("评分输入引用了不一致的要求、证据或匹配版本。")

    policy = get_match_score_policy(policy_version)
    stage = _score_stage(matches)
    match_by_requirement = {item.requirement_id: item for item in matches.matches}
    if len(match_by_requirement) != len(matches.matches):
        raise ValueError("评分输入包含重复的要求匹配。")
    requirement_ids = {item.requirement_id for item in requirements.requirements}
    if set(match_by_requirement) != requirement_ids:
        raise ValueError("评分输入没有且仅覆盖全部已确认要求。")

    original_evidence_ids = {item.evidence_id for item in evidence_set.evidences}
    primary_usage: dict[str, int] = {}
    contributions: list[ScoreContribution] = []
    known_weight = 0
    unknown_weight = 0
    total_weight = sum(item.importance for item in requirements.requirements)
    weighted_points = 0.0
    important_unknown_ids: list[str] = []
    not_evaluated_ids: list[str] = []

    for requirement in requirements.requirements:
        match = match_by_requirement[requirement.requirement_id]
        usage_index = 0
        if match.primary_evidence_id is not None:
            usage_index = primary_usage.get(match.primary_evidence_id, 0)
            primary_usage[match.primary_evidence_id] = usage_index + 1
        duplicate_discount = _duplicate_discount(policy, usage_index)
        evidence_class = _evidence_class(
            stage=stage,
            status=match.status,
            primary_evidence_id=match.primary_evidence_id,
            original_evidence_ids=original_evidence_ids,
        )
        evidence_coefficient = (
            1.0
            if stage == MatchScoreStage.INITIAL
            else policy.evidence_coefficients[evidence_class]
        )
        base_score = policy.base_scores[match.status]
        points = (
            base_score
            * requirement.importance
            * evidence_coefficient
            * duplicate_discount
        )
        is_uncertain = match.status in {
            MatchStatus.CANNOT_DETERMINE,
            MatchStatus.NOT_EVALUATED,
        }
        if is_uncertain:
            unknown_weight += requirement.importance
            if requirement.importance >= 4 or requirement.is_mandatory:
                important_unknown_ids.append(requirement.requirement_id)
            if match.status == MatchStatus.NOT_EVALUATED:
                not_evaluated_ids.append(requirement.requirement_id)
        else:
            known_weight += requirement.importance
            weighted_points += points
        contributions.append(
            ScoreContribution(
                requirement_id=requirement.requirement_id,
                status=match.status,
                base_score=base_score,
                importance=requirement.importance,
                evidence_class=evidence_class,
                evidence_coefficient=evidence_coefficient,
                duplicate_discount=duplicate_discount,
                denominator_disposition="uncertain" if is_uncertain else "known",
                weighted_points=round(points, 2),
            )
        )

    known_denominator = known_weight * 100
    total_denominator = total_weight * 100
    value = (
        round(weighted_points / known_denominator * 100, policy.value_precision)
        if known_denominator
        else None
    )
    coverage = (
        round(known_weight / total_weight, policy.coverage_precision)
        if total_weight
        else 0.0
    )
    lower = (
        round(weighted_points / total_denominator * 100, policy.value_precision)
        if total_denominator
        else 0.0
    )
    upper_points = weighted_points + unknown_weight * 100
    upper = (
        round(upper_points / total_denominator * 100, policy.value_precision)
        if total_denominator
        else 100.0
    )
    warnings: list[str] = []
    if not_evaluated_ids:
        warnings.append(
            "评估未完成，以下要求尚未处理："
            + "、".join(not_evaluated_ids)
        )
    if important_unknown_ids:
        warnings.append(
            "高重要度或硬性要求存在未知结论："
            + "、".join(important_unknown_ids)
        )
    return MatchScore(
        policy_version=policy.version,
        score_stage=stage,
        match_version=matches.version,
        requirement_version=requirements.version,
        evidence_version=evidence_set.version,
        clarification_version=matches.clarification_version,
        value=value,
        evaluation_coverage=coverage,
        uncertainty_lower=lower,
        uncertainty_upper=upper,
        known_weight=known_weight,
        unknown_weight=unknown_weight,
        total_weight=total_weight,
        single_value_allowed=(
            value is not None
            and coverage >= policy.minimum_single_value_coverage
        ),
        contributions=contributions,
        warnings=warnings,
        explanation=(
            "该分数衡量当前材料中可见且可追溯的岗位相关证据，"
            "不代表候选人的能力总量、面试表现或录取概率。"
        ),
    )


_COVERAGE_EXPLANATIONS = {
    CoverageScoreComponent.CORE_COVERAGE: "核心岗位要求是否在最终简历中得到证据化呈现。",
    CoverageScoreComponent.WEIGHTED_VISIBILITY: "高权重要求是否被覆盖，并出现在更容易被看到的位置。",
    CoverageScoreComponent.SPECIFICITY_DENSITY: "表达是否清楚、信息是否足够具体且没有靠重复堆砌。",
    CoverageScoreComponent.TRUTHFULNESS_TRACEABILITY: "每项表述是否可追溯，且高风险事实是否已经用户确认。",
}

_COVERAGE_LABELS = {
    CoverageScoreComponent.CORE_COVERAGE: "核心要求覆盖",
    CoverageScoreComponent.WEIGHTED_VISIBILITY: "高权重可见性",
    CoverageScoreComponent.SPECIFICITY_DENSITY: "具体性与信息密度",
    CoverageScoreComponent.TRUTHFULNESS_TRACEABILITY: "真实性与可追溯",
}


def _metrics_sha256(rule_metrics: ResumeRuleMetrics) -> str:
    payload = json.dumps(
        rule_metrics.model_dump(mode="json"),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def calculate_resume_coverage_score(
    *,
    rule_metrics: ResumeRuleMetrics,
    draft_version: int,
    requirement_version: int,
    review_id: str,
    policy_version: str = DEFAULT_SCORE_POLICY_VERSION,
) -> ResumeCoverageScore:
    if draft_version < 1 or requirement_version < 1 or not review_id:
        raise ValueError("优化后覆盖分缺少有效的草稿、要求或评审版本。")

    policy = get_match_score_policy(policy_version)
    total_claim_count = (
        rule_metrics.unique_claim_count + rule_metrics.duplicate_claim_count
    )
    unique_claim_ratio = (
        rule_metrics.unique_claim_count / total_claim_count
        if total_claim_count
        else 0.0
    )
    normalized_density = min(
        rule_metrics.evidence_density_per_100_chars
        / policy.specificity_density_target_per_100_chars,
        1.0,
    )
    component_values = {
        CoverageScoreComponent.CORE_COVERAGE: (
            rule_metrics.core_requirement_coverage
        ),
        CoverageScoreComponent.WEIGHTED_VISIBILITY: (
            rule_metrics.weighted_visibility
        ),
        CoverageScoreComponent.SPECIFICITY_DENSITY: (
            rule_metrics.articulation_clear_ratio
            * normalized_density
            * unique_claim_ratio
        ),
        CoverageScoreComponent.TRUTHFULNESS_TRACEABILITY: min(
            rule_metrics.traceable_claim_ratio,
            rule_metrics.high_risk_confirmation_ratio,
        ),
    }

    contributions: list[CoverageScoreContribution] = []
    total_points = 0.0
    warnings: list[str] = []
    for component in CoverageScoreComponent:
        raw_value = round(component_values[component], policy.coverage_precision)
        weight = policy.coverage_weights[component]
        weighted_points = round(
            raw_value * weight * 100,
            policy.value_precision + 1,
        )
        total_points += weighted_points
        contributions.append(
            CoverageScoreContribution(
                component=component,
                raw_value=raw_value,
                weight=weight,
                weighted_points=weighted_points,
                explanation=_COVERAGE_EXPLANATIONS[component],
            )
        )
        if raw_value < 1:
            warnings.append(
                f"{_COVERAGE_LABELS[component]}尚未达到当前评分政策的完整状态。"
            )

    value = round(total_points, policy.value_precision)
    metrics_hash = _metrics_sha256(rule_metrics)
    identity_payload = "|".join((
        policy.version,
        rule_metrics.draft_id,
        str(draft_version),
        str(requirement_version),
        review_id,
        metrics_hash,
    ))
    coverage_score_id = "coverage-" + hashlib.sha256(
        identity_payload.encode("utf-8")
    ).hexdigest()[:20]
    return ResumeCoverageScore(
        coverage_score_id=coverage_score_id,
        policy_version=policy.version,
        draft_id=rule_metrics.draft_id,
        draft_version=draft_version,
        requirement_version=requirement_version,
        review_id=review_id,
        metrics_sha256=metrics_hash,
        value=value,
        evaluation_coverage=1.0,
        uncertainty_lower=value,
        uncertainty_upper=value,
        single_value_allowed=True,
        contributions=contributions,
        warnings=warnings,
        explanation=(
            "该分数衡量最终简历对已确认岗位要求的真实、具体、可见呈现质量；"
            "它不代表候选人的能力总量、面试表现或录取概率。"
        ),
    )

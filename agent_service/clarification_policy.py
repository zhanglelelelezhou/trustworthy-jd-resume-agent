from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal, Mapping

from .domain import MatchStatus


@dataclass(frozen=True)
class ClarificationPolicy:
    version: str
    ranking_mode: Literal["legacy_priority", "information_gain"]
    max_rounds: int
    max_questions_per_round: int
    max_total_questions: int
    minimum_information_gain: float
    status_gain_factors: Mapping[MatchStatus, float]
    no_related_evidence_factor: float
    gain_precision: int
    change_reason: str
    calibration_status: str


def _policy(
    *,
    version: str,
    ranking_mode: Literal["legacy_priority", "information_gain"],
    minimum_information_gain: float,
    change_reason: str,
    calibration_status: str,
) -> ClarificationPolicy:
    policy = ClarificationPolicy(
        version=version,
        ranking_mode=ranking_mode,
        max_rounds=2,
        max_questions_per_round=3,
        max_total_questions=6,
        minimum_information_gain=minimum_information_gain,
        status_gain_factors=MappingProxyType({
            MatchStatus.SATISFIED: 0.0,
            MatchStatus.PARTIAL: 0.65,
            MatchStatus.CLUE: 0.85,
            MatchStatus.NO_EVIDENCE: 1.0,
            MatchStatus.CANNOT_DETERMINE: 0.95,
            MatchStatus.NOT_EVALUATED: 0.0,
        }),
        no_related_evidence_factor=0.85,
        gain_precision=4,
        change_reason=change_reason,
        calibration_status=calibration_status,
    )
    _validate_policy(policy)
    return policy


def _validate_policy(policy: ClarificationPolicy) -> None:
    if (
        policy.max_rounds < 1
        or policy.max_questions_per_round < 1
        or policy.max_total_questions < policy.max_questions_per_round
    ):
        raise ValueError("澄清轮次和问题预算必须为正，且总预算不能小于单轮预算。")
    if not 0 <= policy.minimum_information_gain <= 1:
        raise ValueError("澄清信息增益阈值必须位于 0–1。")
    if (
        set(policy.status_gain_factors) != set(MatchStatus)
        or any(value < 0 or value > 1 for value in policy.status_gain_factors.values())
    ):
        raise ValueError("每种匹配状态都必须具有有效的信息增益系数。")
    if not 0 <= policy.no_related_evidence_factor <= 1:
        raise ValueError("无相关证据的信息增益折扣必须位于 0–1。")


LEGACY_CLARIFICATION_POLICY_VERSION = "m2-clarification-v1"
DEFAULT_CLARIFICATION_POLICY_VERSION = "m4-clarification-policy-v1"

_POLICIES = MappingProxyType({
    LEGACY_CLARIFICATION_POLICY_VERSION: _policy(
        version=LEGACY_CLARIFICATION_POLICY_VERSION,
        ranking_mode="legacy_priority",
        minimum_information_gain=0.0,
        change_reason="保留 M2 已提交会话的 importance 与状态优先级排序。",
        calibration_status="legacy_reproducibility_only",
    ),
    DEFAULT_CLARIFICATION_POLICY_VERSION: _policy(
        version=DEFAULT_CLARIFICATION_POLICY_VERSION,
        ranking_mode="information_gain",
        minimum_information_gain=0.35,
        change_reason=(
            "M4.3M 将问题选择升级为可版本化的信息增益、单轮预算、"
            "总预算和历史去重策略。"
        ),
        calibration_status="mvp_initial_parameters_pending_offline_calibration",
    ),
})


def get_clarification_policy(version: str) -> ClarificationPolicy:
    try:
        return _POLICIES[version]
    except KeyError as exc:
        raise ValueError(f"未知或未批准的澄清政策版本：{version}") from exc


def registered_clarification_policy_versions() -> tuple[str, ...]:
    return tuple(_POLICIES)


def estimate_information_gain(
    *,
    importance: int,
    status: MatchStatus,
    has_related_evidence: bool,
    policy_version: str,
) -> float:
    if importance < 1 or importance > 5:
        raise ValueError("岗位要求 importance 必须位于 1–5。")
    policy = get_clarification_policy(policy_version)
    value = importance / 5 * policy.status_gain_factors[status]
    if not has_related_evidence:
        value *= policy.no_related_evidence_factor
    return round(min(max(value, 0.0), 1.0), policy.gain_precision)


def question_budget_for(
    *,
    policy_version: str,
    already_asked_count: int,
) -> int:
    if already_asked_count < 0:
        raise ValueError("已提问数量不能为负数。")
    policy = get_clarification_policy(policy_version)
    return max(
        0,
        min(
            policy.max_questions_per_round,
            policy.max_total_questions - already_asked_count,
        ),
    )

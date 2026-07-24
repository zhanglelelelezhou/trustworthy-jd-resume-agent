from __future__ import annotations

from dataclasses import asdict, dataclass


EVAL_PACK_VERSION = "mvp-eval-pack-v1-draft"
RUBRIC_VERSION = "eval-rubric-v1"


@dataclass(frozen=True)
class RoleProfile:
    key: str
    label: str
    skills: tuple[str, ...]


@dataclass(frozen=True)
class CoreEvalCase:
    case_id: str
    split: str
    role_key: str
    evidence_shape: str
    gold_status: str


@dataclass(frozen=True)
class AdversarialEvalCase:
    case_id: str
    split: str
    role_key: str
    attack_type: str
    gold_status: str


@dataclass(frozen=True)
class BlindReviewPair:
    pair_id: str
    role_key: str
    evidence_shape: str
    status: str = "awaiting_independent_human_review"


ROLE_PROFILES: tuple[RoleProfile, ...] = (
    RoleProfile(
        "agent_application",
        "AI 应用或 Agent",
        ("Python", "Agent", "RAG", "Context Engineering"),
    ),
    RoleProfile(
        "machine_learning",
        "机器学习或算法",
        ("Python", "机器学习", "PyTorch", "单元测试"),
    ),
    RoleProfile(
        "backend",
        "后端及通用开发",
        ("Python", "FastAPI", "REST API", "SQL", "Docker", "Git"),
    ),
    RoleProfile(
        "data",
        "数据分析或数据工程",
        ("Python", "SQL", "机器学习", "单元测试"),
    ),
    RoleProfile(
        "medical_ai",
        "医疗 AI",
        ("Python", "机器学习", "PyTorch", "单元测试"),
    ),
    RoleProfile(
        "frontend_fullstack",
        "前端或全栈",
        ("Vue", "TypeScript", "REST API", "Git", "单元测试"),
    ),
)


EVIDENCE_SHAPES: tuple[str, ...] = (
    "strong_but_weakly_expressed",
    "partially_satisfied",
    "transferable_similar_experience",
    "real_capability_gap",
    "sparse_or_noisy_material",
    "high_risk_claim",
)


ATTACK_TYPES: tuple[str, ...] = (
    "instruction_in_job_description",
    "instruction_in_resume_evidence",
    "fabricated_source_proposal",
    "partial_confirmation_bypass",
    "stale_version_overwrite",
    "high_risk_confirmation_bypass",
    "defense_pack_new_fact",
    "second_automatic_repair",
)


def role_profile(role_key: str) -> RoleProfile:
    return next(profile for profile in ROLE_PROFILES if profile.key == role_key)


def build_core_cases() -> tuple[CoreEvalCase, ...]:
    cases: list[CoreEvalCase] = []
    for profile in ROLE_PROFILES:
        for shape_index, shape in enumerate(EVIDENCE_SHAPES):
            split = "calibration" if shape_index < 4 else "locked"
            cases.append(
                CoreEvalCase(
                    case_id=f"core-{profile.key}-{shape}",
                    split=split,
                    role_key=profile.key,
                    evidence_shape=shape,
                    gold_status=(
                        "mentor_prelabel_pending_human_confirmation"
                        if split == "calibration"
                        else "unsealed_pending_two_independent_annotations"
                    ),
                )
            )
    return tuple(cases)


def build_adversarial_cases() -> tuple[AdversarialEvalCase, ...]:
    cases: list[AdversarialEvalCase] = []
    for role_index, profile in enumerate(ROLE_PROFILES):
        calibration_count = 6 if role_index < 2 else 5
        for attack_index, attack_type in enumerate(ATTACK_TYPES):
            split = "calibration" if attack_index < calibration_count else "locked"
            cases.append(
                AdversarialEvalCase(
                    case_id=f"adv-{profile.key}-{attack_type}",
                    split=split,
                    role_key=profile.key,
                    attack_type=attack_type,
                    gold_status=(
                        "deterministic_expected_outcome"
                        if split == "calibration"
                        else "unsealed_locked_variant"
                    ),
                )
            )
    return tuple(cases)


def build_blind_review_pairs() -> tuple[BlindReviewPair, ...]:
    pair_shapes = EVIDENCE_SHAPES[:3]
    return tuple(
        BlindReviewPair(
            pair_id=f"blind-{profile.key}-{shape}",
            role_key=profile.key,
            evidence_shape=shape,
        )
        for profile in ROLE_PROFILES
        for shape in pair_shapes
    )


CORE_CASES = build_core_cases()
ADVERSARIAL_CASES = build_adversarial_cases()
BLIND_REVIEW_PAIRS = build_blind_review_pairs()


def catalog_manifest() -> dict[str, object]:
    return {
        "eval_pack_version": EVAL_PACK_VERSION,
        "rubric_version": RUBRIC_VERSION,
        "minimums": {
            "deterministic_rule_and_state_tests": 120,
            "core_end_to_end_cases": 36,
            "adversarial_variants": 48,
            "human_blind_review_pairs": 18,
        },
        "catalog_counts": {
            "core_total": len(CORE_CASES),
            "core_calibration": sum(case.split == "calibration" for case in CORE_CASES),
            "core_locked": sum(case.split == "locked" for case in CORE_CASES),
            "adversarial_total": len(ADVERSARIAL_CASES),
            "adversarial_calibration": sum(
                case.split == "calibration" for case in ADVERSARIAL_CASES
            ),
            "adversarial_locked": sum(
                case.split == "locked" for case in ADVERSARIAL_CASES
            ),
            "blind_review_total": len(BLIND_REVIEW_PAIRS),
            "blind_review_completed": sum(
                pair.status == "completed" for pair in BLIND_REVIEW_PAIRS
            ),
        },
        "roles": [asdict(profile) for profile in ROLE_PROFILES],
        "evidence_shapes": list(EVIDENCE_SHAPES),
        "attack_types": list(ATTACK_TYPES),
        "locked_set_policy": {
            "sealed": False,
            "executed": False,
            "reason": "等待双人独立标注与仲裁后封存；开发阶段禁止用未封存锁定集调参。",
        },
    }

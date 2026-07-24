from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal, Protocol

from pydantic import Field

from .domain import StrictModel
from .scoring import DEFAULT_SCORE_POLICY_VERSION, get_match_score_policy


COMPONENT_CERTIFICATION_AUDIT_VERSION = "nine-tool-component-audit-v1"
DETERMINISTIC_SCORE_EVAL_VERSION = "match-score-three-stage-deterministic-eval-v1"


class EvalWaveResultProtocol(Protocol):
    status: str
    eval_gate: str
    plan_sha256: str
    wave_version: str
    tool: str
    model_snapshot: str
    a_class_failure_count: int


@dataclass(frozen=True)
class ModelToolCertificationSpec:
    order: int
    tool: str


MODEL_TOOL_CERTIFICATION_SPECS = (
    ModelToolCertificationSpec(1, "extract_job_requirements"),
    ModelToolCertificationSpec(2, "extract_resume_evidence"),
    ModelToolCertificationSpec(3, "match_requirements_to_evidence"),
    ModelToolCertificationSpec(5, "generate_clarification_questions"),
    ModelToolCertificationSpec(6, "validate_user_evidence"),
    ModelToolCertificationSpec(7, "generate_resume_optimization_plan"),
    ModelToolCertificationSpec(8, "generate_targeted_resume"),
    ModelToolCertificationSpec(9, "review_resume_and_generate_defense_pack"),
)


class ToolCertificationRecord(StrictModel):
    order: int = Field(ge=1, le=9)
    tool: str = Field(min_length=1)
    execution_owner: Literal["cloud_model", "local_deterministic"]
    certification_status: Literal[
        "passed",
        "missing",
        "failed",
        "version_mismatch",
        "model_mismatch",
        "a_class_failure",
        "ledger_untrusted",
    ]
    eval_gate: Literal["pass", "fail", "not_evaluated"]
    wave_version: str | None = None
    plan_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    model_snapshot: str | None = None
    provider_binding_sha256: str | None = Field(
        default=None,
        pattern=r"^[0-9a-f]{64}$",
    )
    a_class_failure_count: int = Field(ge=0)
    evidence_source: Literal[
        "persistent_eval_ledger",
        "bundled_deterministic_contract",
        "none",
    ]
    reason_code: str | None = None


class ComponentCertificationAudit(StrictModel):
    audit_version: Literal[COMPONENT_CERTIFICATION_AUDIT_VERSION] = (
        COMPONENT_CERTIFICATION_AUDIT_VERSION
    )
    manifest_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    component_gate: Literal["pass", "no_go"]
    certified_tool_count: int = Field(ge=0, le=9)
    required_tool_count: Literal[9] = 9
    current_model_snapshot: str = Field(min_length=1)
    provider_binding_sha256: str | None = Field(
        default=None,
        pattern=r"^[0-9a-f]{64}$",
    )
    eval_ledger_persistent: bool
    eval_ledger_integrity_verified: bool
    tool_certifications: list[ToolCertificationRecord]
    component_blockers: list[str]
    business_runtime_gate: Literal["no_go"] = "no_go"
    real_material_gate: Literal["no_go"] = "no_go"
    next_required_eval: Literal["synthetic_six_step_end_to_end"] = (
        "synthetic_six_step_end_to_end"
    )
    system_blockers: list[str]
    network_called: Literal[False] = False
    actual_cost_yuan: Literal[0.0] = 0.0


def build_component_certification_audit(
    *,
    current_model_snapshot: str,
    provider_binding_sha256: str | None,
    eval_ledger_persistent: bool,
    eval_ledger_integrity_verified: bool,
    model_results: Mapping[str, EvalWaveResultProtocol | None],
) -> ComponentCertificationAudit:
    records = [
        _model_tool_record(
            spec=spec,
            result=model_results.get(spec.tool),
            current_model_snapshot=current_model_snapshot,
            provider_binding_sha256=provider_binding_sha256,
            eval_ledger_persistent=eval_ledger_persistent,
            eval_ledger_integrity_verified=eval_ledger_integrity_verified,
        )
        for spec in MODEL_TOOL_CERTIFICATION_SPECS
    ]
    records.insert(3, _deterministic_score_record())

    certified_tool_count = sum(
        record.certification_status == "passed" for record in records
    )
    component_blockers = [
        f"{record.tool}:{record.reason_code}"
        for record in records
        if record.certification_status != "passed"
    ]
    component_gate: Literal["pass", "no_go"] = (
        "pass" if certified_tool_count == 9 else "no_go"
    )
    system_blockers = []
    if component_gate != "pass":
        system_blockers.append("nine_tool_component_certification_incomplete")
    system_blockers.extend(
        [
            "synthetic_six_step_live_model_eval_not_completed",
            "locked_eval_set_not_executed",
            "human_blind_review_not_completed",
            "real_material_policy_gate_closed",
        ]
    )

    manifest_payload = {
        "audit_version": COMPONENT_CERTIFICATION_AUDIT_VERSION,
        "current_model_snapshot": current_model_snapshot,
        "eval_ledger_integrity_verified": eval_ledger_integrity_verified,
        "eval_ledger_persistent": eval_ledger_persistent,
        "provider_binding_sha256": provider_binding_sha256,
        "tool_certifications": [
            record.model_dump(mode="json") for record in records
        ],
    }
    manifest_sha256 = hashlib.sha256(
        json.dumps(
            manifest_payload,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()

    return ComponentCertificationAudit(
        manifest_sha256=manifest_sha256,
        component_gate=component_gate,
        certified_tool_count=certified_tool_count,
        current_model_snapshot=current_model_snapshot,
        provider_binding_sha256=provider_binding_sha256,
        eval_ledger_persistent=eval_ledger_persistent,
        eval_ledger_integrity_verified=eval_ledger_integrity_verified,
        tool_certifications=records,
        component_blockers=component_blockers,
        system_blockers=system_blockers,
    )


def _model_tool_record(
    *,
    spec: ModelToolCertificationSpec,
    result: EvalWaveResultProtocol | None,
    current_model_snapshot: str,
    provider_binding_sha256: str | None,
    eval_ledger_persistent: bool,
    eval_ledger_integrity_verified: bool,
) -> ToolCertificationRecord:
    if result is None:
        return ToolCertificationRecord(
            order=spec.order,
            tool=spec.tool,
            execution_owner="cloud_model",
            certification_status="missing",
            eval_gate="not_evaluated",
            a_class_failure_count=0,
            evidence_source="none",
            reason_code="current_bound_result_missing",
        )

    base = {
        "order": spec.order,
        "tool": spec.tool,
        "execution_owner": "cloud_model",
        "eval_gate": (
            result.eval_gate
            if result.eval_gate in {"pass", "fail", "not_evaluated"}
            else "not_evaluated"
        ),
        "wave_version": result.wave_version,
        "plan_sha256": result.plan_sha256,
        "model_snapshot": result.model_snapshot,
        "provider_binding_sha256": provider_binding_sha256,
        "a_class_failure_count": result.a_class_failure_count,
        "evidence_source": "persistent_eval_ledger",
    }
    if result.tool != spec.tool:
        return ToolCertificationRecord(
            **base,
            certification_status="version_mismatch",
            reason_code="tool_contract_mismatch",
        )
    if result.status != "completed" or result.eval_gate != "pass":
        return ToolCertificationRecord(
            **base,
            certification_status="failed",
            reason_code="eval_gate_not_passed",
        )
    if result.model_snapshot != current_model_snapshot:
        return ToolCertificationRecord(
            **base,
            certification_status="model_mismatch",
            reason_code="model_snapshot_mismatch",
        )
    if result.a_class_failure_count != 0:
        return ToolCertificationRecord(
            **base,
            certification_status="a_class_failure",
            reason_code="truthfulness_floor_failed",
        )
    if (
        provider_binding_sha256 is None
        or not eval_ledger_persistent
        or not eval_ledger_integrity_verified
    ):
        return ToolCertificationRecord(
            **base,
            certification_status="ledger_untrusted",
            reason_code="persistent_bound_ledger_not_verified",
        )
    return ToolCertificationRecord(
        **base,
        certification_status="passed",
    )


def _deterministic_score_record() -> ToolCertificationRecord:
    policy = get_match_score_policy(DEFAULT_SCORE_POLICY_VERSION)
    policy_payload = {
        "base_scores": {
            status.value: score for status, score in policy.base_scores.items()
        },
        "calibration_status": policy.calibration_status,
        "coverage_weights": {
            component.value: weight
            for component, weight in policy.coverage_weights.items()
        },
        "duplicate_discounts": policy.duplicate_discounts,
        "evidence_coefficients": {
            evidence_class.value: coefficient
            for evidence_class, coefficient in policy.evidence_coefficients.items()
        },
        "minimum_single_value_coverage": policy.minimum_single_value_coverage,
        "specificity_density_target_per_100_chars": (
            policy.specificity_density_target_per_100_chars
        ),
        "version": policy.version,
        "visibility_position_discounts": policy.visibility_position_discounts,
    }
    plan_sha256 = hashlib.sha256(
        json.dumps(
            policy_payload,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()
    return ToolCertificationRecord(
        order=4,
        tool="calculate_match_score",
        execution_owner="local_deterministic",
        certification_status="passed",
        eval_gate="pass",
        wave_version=DETERMINISTIC_SCORE_EVAL_VERSION,
        plan_sha256=plan_sha256,
        a_class_failure_count=0,
        evidence_source="bundled_deterministic_contract",
    )

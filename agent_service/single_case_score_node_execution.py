from __future__ import annotations

import hashlib
import json
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Literal

from pydantic import Field, ValidationError

from .domain import (
    Evidence,
    EvidenceSet,
    MatchScore,
    MatchSet,
    MatchStatus,
    Requirement,
    RequirementMatch,
    RequirementSet,
    SourceRef,
    StrictModel,
)
from .errors import AgentServiceError, PersistenceError
from .eval_ledger import EvalLedgerProtocol
from .eval_state_artifact import SyntheticEvalNodeState, SyntheticStateObject
from .execution_control import NodeExecutionIntentRecord, NodeExecutionTokenPreview
from .extract_requirements_eval import (
    ExtractRequirementsProviderOutput,
    evaluate_extract_requirements_output,
    extract_requirements_case_for_scenario,
)
from .match_requirements_eval import (
    MatchRequirementsProviderOutput,
    SyntheticMatchEvidence,
    SyntheticRequirementMatchCase,
    apply_match_requirements_policy,
    evaluate_match_requirements_output,
    match_requirements_case_for_scenario,
)
from .node_transaction import NodeTransactionEvent
from .resume_evidence_eval import (
    ResumeEvidenceProviderOutput,
    evaluate_resume_evidence_output,
    resume_evidence_case_for_scenario,
)
from .scoring import (
    DEFAULT_SCORE_POLICY_VERSION,
    calculate_match_score,
    get_match_score_policy,
)
from .single_case_checkpoint_handoff import SingleCaseCheckpointHandoffService
from .single_case_execution_bootstrap import SINGLE_CASE_LIVE_LEDGER_ACCOUNT_ID
from .single_case_executor import (
    SingleCaseExecutorSnapshot,
    SingleCaseNodeCommitAuthorization,
)
from .single_case_match_node_execution import SingleCaseMatchNodeRunResult
from .single_case_six_step_preflight import (
    SELECTED_CASE_ID,
    SYNTHETIC_JOB_DESCRIPTION,
    SYNTHETIC_RESUME_TEXT,
)


SINGLE_CASE_SCORE_NODE_PREVIEW_VERSION = "single-case-score-node-preview-v1"
SINGLE_CASE_SCORE_NODE_EXECUTION_VERSION = "single-case-score-node-local-v1"
SINGLE_CASE_SCORE_NODE_TRANSACTION_VERSION = "single-case-score-node-transaction-v1"
SINGLE_CASE_SCORE_NODE_TOOL = "calculate_match_score"


def _sha256_json(value: object) -> str:
    return hashlib.sha256(
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()


def _scope_limitations(claim: str) -> list[str]:
    lowered = claim.lower()
    limitations: list[str] = []
    if "课程" in claim or "course" in lowered:
        limitations.append("course")
    if "练习" in claim or "practice" in lowered:
        limitations.append("practice")
    return limitations


def _only_state_object(
    state: SyntheticEvalNodeState,
    object_type: str,
) -> SyntheticStateObject:
    objects = [item for item in state.state_objects if item.object_type == object_type]
    if len(objects) != 1:
        raise AgentServiceError(
            "single_case_score_node_upstream_output_missing",
            f"评分节点需要且仅允许一个 {object_type} 上游对象。",
            409,
        )
    return objects[0]


def _source_ref(*, material_id: Literal["job_description", "resume_text"], material: str, quote: str) -> SourceRef:
    start = material.find(quote)
    if start < 0:
        raise AgentServiceError(
            "single_case_score_node_source_quote_invalid",
            "已验收的结构化对象无法重新定位到合成材料。",
            409,
        )
    end = start + len(quote)
    return SourceRef(
        material_id=material_id,
        start=start,
        end=end,
        text=quote,
        locator=f"char:{start}-{end}",
    )


class ScorePolicySnapshot(StrictModel):
    version: str
    base_scores: dict[str, float]
    evidence_coefficients: dict[str, float]
    duplicate_discounts: list[float]
    minimum_single_value_coverage: float
    calibration_status: str


class InitialScoreInputProjection(StrictModel):
    requirements: RequirementSet
    evidence: EvidenceSet
    matches: MatchSet
    score: MatchScore
    requirements_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    evidence_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    matches_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    score_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    trusted_projection_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    match_eval_passed: Literal[True] = True


def build_initial_score_projection(
    *,
    state: SyntheticEvalNodeState,
    upstream_checkpoint_artifact_id: str,
    upstream_checkpoint_state_sha256: str,
    expected_trusted_projection_sha256: str,
) -> InitialScoreInputProjection:
    """Rebuilds the trusted node-3 projection and converts it to score domains."""

    if (
        state.case_id != SELECTED_CASE_ID
        or state.completed_node_keys
        != ["extract_requirements", "extract_evidence", "match_initial"]
        or state.next_node_keys != ["score_initial"]
    ):
        raise AgentServiceError(
            "single_case_score_node_source_projection_stale",
            "加密状态没有停在唯一的第 4 评分节点之前。",
            409,
        )

    requirements_object = _only_state_object(
        state, "staged_single_node_provider_output"
    )
    evidence_object = _only_state_object(
        state, "accepted_resume_evidence_provider_output"
    )
    match_object = _only_state_object(
        state, "accepted_match_requirements_provider_output"
    )

    extract_case = extract_requirements_case_for_scenario(SELECTED_CASE_ID)
    evidence_case = resume_evidence_case_for_scenario(SELECTED_CASE_ID)
    requirements_eval = evaluate_extract_requirements_output(
        case=extract_case,
        output_text=requirements_object.synthetic_value,
        attempt_id="score-checkpoint-revalidation-requirements",
        provider_request_id="local-score-revalidation",
        input_tokens=0,
        output_tokens=0,
        actual_cost_yuan=0,
    )
    evidence_eval = evaluate_resume_evidence_output(
        case=evidence_case,
        output_text=evidence_object.synthetic_value,
        attempt_id="score-checkpoint-revalidation-evidence",
        provider_request_id="local-score-revalidation",
        input_tokens=0,
        output_tokens=0,
        actual_cost_yuan=0,
    )
    if not requirements_eval.passed or not evidence_eval.passed:
        raise AgentServiceError(
            "single_case_score_node_upstream_eval_stale",
            "要求或证据输出没有通过当前 Eval 的重新验证。",
            409,
        )

    try:
        requirements_output = ExtractRequirementsProviderOutput.model_validate_json(
            requirements_object.synthetic_value
        )
        evidence_output = ResumeEvidenceProviderOutput.model_validate_json(
            evidence_object.synthetic_value
        )
        match_output = MatchRequirementsProviderOutput.model_validate_json(
            match_object.synthetic_value
        )
    except (ValidationError, ValueError) as exc:
        raise AgentServiceError(
            "single_case_score_node_upstream_contract_invalid",
            "上游输出无法转换为确定性评分输入。",
            409,
        ) from exc

    template = match_requirements_case_for_scenario(SELECTED_CASE_ID)
    expected_skills = [item.normalized_skill for item in template.requirements]
    requirement_by_skill = {
        item.normalized_skill: item for item in requirements_output.requirements
    }
    evidence_by_skill = {
        item.normalized_skill: item for item in evidence_output.evidence_units
        if item.normalized_skill is not None
    }
    if (
        len(requirement_by_skill) != len(requirements_output.requirements)
        or set(requirement_by_skill) != set(expected_skills)
        or len(evidence_by_skill) != len(evidence_output.evidence_units)
        or set(evidence_by_skill) != set(expected_skills)
    ):
        raise AgentServiceError(
            "single_case_score_node_projection_mapping_invalid",
            "要求或证据不能唯一映射到已认证的稳定技能 ID。",
            409,
        )

    template_evidence_by_skill = {
        item.normalized_skill: item for item in template.evidence
    }
    projected_evidence: list[SyntheticMatchEvidence] = []
    for skill in expected_skills:
        unit = evidence_by_skill[skill]
        template_item = template_evidence_by_skill[skill]
        quote_hash = hashlib.sha256(unit.source_quote.encode("utf-8")).hexdigest()
        projected_evidence.append(SyntheticMatchEvidence(
            evidence_id=template_item.evidence_id,
            atomic_claim=unit.atomic_claim,
            normalized_skill=skill,
            explicit_skill_mentions=[skill],
            scope_limitations=_scope_limitations(
                f"{unit.source_quote}\n{unit.atomic_claim}"
            ),
            support_scope=unit.support_scope,
            needs_clarification=unit.needs_clarification,
            source_ref=(
                f"checkpoint:{upstream_checkpoint_artifact_id}:"
                f"quote:{quote_hash[:16]}"
            ),
        ))
    suffix = upstream_checkpoint_state_sha256[:16]
    trusted_case = SyntheticRequirementMatchCase.model_validate(
        template.model_copy(
            update={
                "requirement_version": (
                    f"{template.requirement_version}:checkpoint:{suffix}"
                ),
                "evidence_version": (
                    f"{template.evidence_version}:checkpoint:{suffix}"
                ),
                "evidence": projected_evidence,
            },
            deep=True,
        ).model_dump(mode="json")
    )
    trusted_projection_sha256 = _sha256_json(
        trusted_case.model_dump(mode="json")
    )
    if trusted_projection_sha256 != expected_trusted_projection_sha256:
        raise AgentServiceError(
            "single_case_score_node_trusted_projection_changed",
            "第 3 节点绑定的受信任投影无法被原样复算。",
            409,
        )

    match_eval = evaluate_match_requirements_output(
        case=trusted_case,
        output_text=match_object.synthetic_value,
        attempt_id="score-checkpoint-revalidation-match",
        provider_request_id="local-score-revalidation",
        input_tokens=0,
        output_tokens=0,
        actual_cost_yuan=0,
    )
    if not match_eval.passed:
        raise AgentServiceError(
            "single_case_score_node_match_eval_stale",
            "匹配结果没有通过当前关系 Eval 的重新验证。",
            409,
        )
    finalized_matches, _ = apply_match_requirements_policy(
        case=trusted_case,
        output=match_output,
    )

    template_requirement_by_skill = {
        item.normalized_skill: item for item in trusted_case.requirements
    }
    requirements = RequirementSet(
        version=1,
        requirements=[
            Requirement(
                requirement_id=template_requirement_by_skill[skill].requirement_id,
                group_id=(
                    f"group:{template_requirement_by_skill[skill].requirement_id}"
                ),
                source_refs=[_source_ref(
                    material_id="job_description",
                    material=SYNTHETIC_JOB_DESCRIPTION,
                    quote=requirement_by_skill[skill].source_quote,
                )],
                normalized_skill=skill,
                category="technical_skill",
                importance=requirement_by_skill[skill].importance,
                is_mandatory=requirement_by_skill[skill].is_mandatory,
                requirement_type=requirement_by_skill[skill].requirement_type,
                reason=requirement_by_skill[skill].reason,
                expected_evidence=requirement_by_skill[skill].expected_evidence,
            )
            for skill in expected_skills
        ],
        warnings=list(requirements_output.warnings),
        confirmed=True,
    )
    evidence = EvidenceSet(
        version=1,
        evidences=[
            Evidence(
                evidence_id=template_evidence_by_skill[skill].evidence_id,
                source_ref=_source_ref(
                    material_id="resume_text",
                    material=SYNTHETIC_RESUME_TEXT,
                    quote=evidence_by_skill[skill].source_quote,
                ),
                claim=evidence_by_skill[skill].atomic_claim,
                normalized_skill=skill,
                needs_clarification=evidence_by_skill[skill].needs_clarification,
            )
            for skill in expected_skills
        ],
        warnings=list(evidence_output.warnings),
    )
    matches = MatchSet(
        version=1,
        requirement_version=requirements.version,
        evidence_version=evidence.version,
        matches=[
            RequirementMatch(
                match_id=f"match:{item.requirement_id}",
                requirement_id=item.requirement_id,
                primary_evidence_id=item.primary_evidence_id,
                supporting_evidence_ids=item.supporting_evidence_ids,
                status=MatchStatus(item.match_status),
                reason=item.reason_code,
                missing_evidence=item.missing_evidence,
                needs_clarification=item.needs_clarification,
                duplicate_discount=1.0,
            )
            for item in finalized_matches
        ],
    )
    score = calculate_match_score(
        requirements,
        evidence,
        matches,
        policy_version=DEFAULT_SCORE_POLICY_VERSION,
    )
    return InitialScoreInputProjection(
        requirements=requirements,
        evidence=evidence,
        matches=matches,
        score=score,
        requirements_sha256=_sha256_json(requirements.model_dump(mode="json")),
        evidence_sha256=_sha256_json(evidence.model_dump(mode="json")),
        matches_sha256=_sha256_json(matches.model_dump(mode="json")),
        score_sha256=_sha256_json(score.model_dump(mode="json")),
        trusted_projection_sha256=trusted_projection_sha256,
    )


class SingleCaseScoreNodePreflightCheck(StrictModel):
    check_id: str = Field(min_length=1)
    status: Literal["pass"] = "pass"


class SingleCaseScoreNodeExecutionPreview(StrictModel):
    preview_version: Literal[SINGLE_CASE_SCORE_NODE_PREVIEW_VERSION] = SINGLE_CASE_SCORE_NODE_PREVIEW_VERSION
    execution_version: Literal[SINGLE_CASE_SCORE_NODE_EXECUTION_VERSION] = SINGLE_CASE_SCORE_NODE_EXECUTION_VERSION
    execution_confirmation: NodeExecutionTokenPreview
    execution_plan_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    run_id: str
    case_id: Literal[SELECTED_CASE_ID] = SELECTED_CASE_ID
    node_key: Literal["score_initial"] = "score_initial"
    node_order: Literal[4] = 4
    tool: Literal["calculate_match_score"] = SINGLE_CASE_SCORE_NODE_TOOL
    source_checkpoint_artifact_id: str = Field(min_length=36, max_length=36)
    source_checkpoint_state_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    source_checkpoint_envelope_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    source_match_transaction_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    upstream_checkpoint_artifact_id: str = Field(min_length=36, max_length=36)
    trusted_projection_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    requirements_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    evidence_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    matches_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    score_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    score_policy: ScorePolicySnapshot
    score: MatchScore
    plan_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    execution_envelope_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    component_manifest_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    provider_binding_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    check_count: Literal[24] = 24
    passed_check_count: Literal[24] = 24
    checks: list[SingleCaseScoreNodePreflightCheck] = Field(min_length=24, max_length=24)
    upstream_outputs_revalidated: Literal[True] = True
    match_eval_revalidated: Literal[True] = True
    deterministic_score_recomputed: Literal[True] = True
    encrypted_result_staging_required: Literal[True] = True
    next_graph_node_execution_forbidden: Literal[True] = True
    provider_dispatch_allowed: Literal[False] = False
    budget_mutation_allowed: Literal[False] = False
    network_called: Literal[False] = False
    model_called: Literal[False] = False
    input_tokens: Literal[0] = 0
    output_tokens: Literal[0] = 0
    actual_cost_yuan: Literal[0] = 0
    real_material_included: Literal[False] = False


class RunSingleCaseScoreNodeRequest(StrictModel):
    execution_token: str = Field(pattern=r"^[0-9a-f]{64}$")
    execution_plan_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    run_id: str
    case_id: Literal[SELECTED_CASE_ID] = SELECTED_CASE_ID
    source_checkpoint_artifact_id: str = Field(min_length=36, max_length=36)
    source_checkpoint_state_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    source_checkpoint_envelope_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    source_match_transaction_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    upstream_checkpoint_artifact_id: str = Field(min_length=36, max_length=36)
    trusted_projection_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    requirements_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    evidence_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    matches_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    score_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    plan_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    execution_envelope_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    component_manifest_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    provider_binding_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    confirm_visible_score_breakdown: Literal[True]
    confirm_local_deterministic_commit: Literal[True]
    confirm_no_model_network_or_fee: Literal[True]
    confirm_no_next_node_execution: Literal[True]


class SingleCaseScoreNodeRunResult(StrictModel):
    execution_version: Literal[SINGLE_CASE_SCORE_NODE_EXECUTION_VERSION] = SINGLE_CASE_SCORE_NODE_EXECUTION_VERSION
    transaction_version: Literal[SINGLE_CASE_SCORE_NODE_TRANSACTION_VERSION] = SINGLE_CASE_SCORE_NODE_TRANSACTION_VERSION
    status: Literal["completed", "failed_before_commit"]
    deterministic_gate: Literal["pass", "fail"]
    completed_at: datetime
    run_id: str
    case_id: Literal[SELECTED_CASE_ID] = SELECTED_CASE_ID
    node_key: Literal["score_initial"] = "score_initial"
    node_order: Literal[4] = 4
    tool: Literal["calculate_match_score"] = SINGLE_CASE_SCORE_NODE_TOOL
    intent_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    transaction_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    execution_plan_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    source_checkpoint_artifact_id: str = Field(min_length=36, max_length=36)
    checkpoint_after_artifact_id: str | None = Field(default=None, min_length=36, max_length=36)
    score: MatchScore | None = None
    score_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    failure_code: str | None = None
    provider_dispatch_attempted: Literal[False] = False
    network_called: Literal[False] = False
    model_called: Literal[False] = False
    budget_mutated: Literal[False] = False
    input_tokens: Literal[0] = 0
    output_tokens: Literal[0] = 0
    actual_cost_yuan: Literal[0] = 0
    provider_result_durably_staged: Literal[False] = False
    deterministic_result_durably_staged: bool
    formal_checkpoint_committed: bool
    completed_node_keys: list[str]
    next_node_keys: list[str] = Field(max_length=1)
    next_graph_node_executed: Literal[False] = False
    automatic_retry_count: Literal[0] = 0
    real_material_included: Literal[False] = False


@dataclass(frozen=True)
class _PreparedScoreNodeExecution:
    preview: SingleCaseScoreNodeExecutionPreview
    projection: InitialScoreInputProjection
    source_snapshot: SingleCaseExecutorSnapshot
    runtime: SingleCaseCheckpointHandoffService
    upstream_checkpoint_state_sha256: str


class SingleCaseScoreNodeExecutionService:
    def __init__(
        self,
        *,
        eval_ledger: EvalLedgerProtocol,
        ledger_account_id: str = SINGLE_CASE_LIVE_LEDGER_ACCOUNT_ID,
    ) -> None:
        self.eval_ledger = eval_ledger
        self.ledger_account_id = ledger_account_id
        self._prepared: dict[str, _PreparedScoreNodeExecution] = {}
        self._last_result: SingleCaseScoreNodeRunResult | None = None
        self._lock = threading.RLock()

    def invalidate(self) -> None:
        with self._lock:
            self._prepared.clear()
            self._last_result = None

    def last_result(self) -> SingleCaseScoreNodeRunResult | None:
        with self._lock:
            return self._last_result.model_copy(deep=True) if self._last_result else None

    def restore_last_result(
        self, *, provider_binding_sha256: str, plan_sha256: str
    ) -> SingleCaseScoreNodeRunResult | None:
        with self._lock:
            if self._last_result is not None:
                return self._last_result.model_copy(deep=True)
        raw = self.eval_ledger.load_last_wave_result(
            account_id=self.ledger_account_id,
            provider_binding_sha256=provider_binding_sha256,
            wave_version=SINGLE_CASE_SCORE_NODE_EXECUTION_VERSION,
            plan_sha256=plan_sha256,
            tool=SINGLE_CASE_SCORE_NODE_TOOL,
        )
        if raw is None:
            return None
        try:
            result = SingleCaseScoreNodeRunResult.model_validate_json(raw)
        except ValueError as exc:
            raise AgentServiceError(
                "single_case_score_node_result_invalid",
                "持久账本中的第 4 节点评分结果不符合当前合同。",
                409,
            ) from exc
        with self._lock:
            self._last_result = result.model_copy(deep=True)
        return result

    def prepare(
        self,
        *,
        source_result: SingleCaseMatchNodeRunResult,
        runtime: SingleCaseCheckpointHandoffService,
    ) -> SingleCaseScoreNodeExecutionPreview:
        if not self.eval_ledger.persistent or not self.eval_ledger.verify_integrity():
            raise AgentServiceError(
                "single_case_score_node_ledger_unavailable",
                "第 4 节点需要完整性通过的持久账本。",
                409,
            )
        if (
            source_result.status != "completed"
            or source_result.eval_gate != "pass"
            or not source_result.formal_eval_checkpoint_committed
            or source_result.checkpoint_after_artifact_id is None
        ):
            raise AgentServiceError(
                "single_case_score_node_source_result_invalid",
                "第 4 节点需要已通过 Eval 并提交检查点的第 3 节点结果。",
                409,
            )
        source_snapshot = runtime.executor.recover(
            run_id=source_result.run_id,
            case_id=source_result.case_id,
        )
        if self.restore_last_result(
            provider_binding_sha256=source_snapshot.checkpoint.provider_binding_sha256,
            plan_sha256=source_snapshot.checkpoint.plan_sha256,
        ) is not None:
            raise AgentServiceError(
                "single_case_score_node_result_already_exists",
                "第 4 节点已经存在终态结果，不能重复提交。",
                409,
            )
        if (
            source_snapshot.completed_node_keys
            != ["extract_requirements", "extract_evidence", "match_initial"]
            or source_snapshot.next_node_keys != ["score_initial"]
            or source_snapshot.checkpoint.artifact_id
            != source_result.checkpoint_after_artifact_id
        ):
            raise AgentServiceError(
                "single_case_score_node_checkpoint_not_at_node_four",
                "正式检查点没有停在唯一的第 4 评分节点前。",
                409,
            )
        try:
            source_receipt = runtime.executor.artifact_store.load_receipt(
                source_snapshot.checkpoint.artifact_id
            )
            state = runtime.executor.artifact_store.load_checkpoint(source_receipt)
            upstream_receipt = runtime.executor.artifact_store.load_receipt(
                source_result.source_checkpoint_artifact_id
            )
            runtime.executor.artifact_store.load_checkpoint(upstream_receipt)
        except PersistenceError as exc:
            raise AgentServiceError(
                "single_case_score_node_checkpoint_authentication_failed",
                "第 3 节点或其上游检查点没有通过认证解密。",
                409,
            ) from exc
        projection = build_initial_score_projection(
            state=state,
            upstream_checkpoint_artifact_id=source_result.source_checkpoint_artifact_id,
            upstream_checkpoint_state_sha256=upstream_receipt.state_sha256,
            expected_trusted_projection_sha256=source_result.trusted_projection_sha256,
        )
        confirmation = runtime.execution_control.prepare_token(snapshot=source_snapshot)
        policy = get_match_score_policy(DEFAULT_SCORE_POLICY_VERSION)
        policy_snapshot = ScorePolicySnapshot(
            version=policy.version,
            base_scores={key.value: value for key, value in policy.base_scores.items()},
            evidence_coefficients={
                key.value: value for key, value in policy.evidence_coefficients.items()
            },
            duplicate_discounts=list(policy.duplicate_discounts),
            minimum_single_value_coverage=policy.minimum_single_value_coverage,
            calibration_status=policy.calibration_status,
        )
        binding = {
            "execution_token_sha256": confirmation.execution_token_sha256,
            "source_checkpoint_artifact_id": source_snapshot.checkpoint.artifact_id,
            "source_checkpoint_state_sha256": source_snapshot.checkpoint.state_sha256,
            "source_match_transaction_id": source_result.transaction_id,
            "trusted_projection_sha256": projection.trusted_projection_sha256,
            "requirements_sha256": projection.requirements_sha256,
            "evidence_sha256": projection.evidence_sha256,
            "matches_sha256": projection.matches_sha256,
            "score_sha256": projection.score_sha256,
            "policy_version": policy.version,
        }
        execution_plan_sha256 = _sha256_json(binding)
        check_ids = [
            "formal_checkpoint_recovered",
            "formal_checkpoint_aead_authenticated",
            "formal_checkpoint_at_unique_node_four",
            "node_three_terminal_result_bound",
            "node_three_eval_pass_bound",
            "node_three_checkpoint_commit_bound",
            "node_one_requirements_revalidated",
            "node_two_evidence_revalidated",
            "node_three_matches_revalidated",
            "trusted_projection_hash_recomputed",
            "stable_requirement_ids_preserved",
            "stable_evidence_ids_preserved",
            "requirement_source_refs_relocated",
            "evidence_source_refs_relocated",
            "match_policy_finalization_replayed",
            "score_policy_version_bound",
            "base_scores_loaded_from_policy",
            "evidence_coefficients_loaded_from_policy",
            "duplicate_discounts_loaded_from_policy",
            "requirement_contributions_recomputed",
            "score_hash_bound",
            "provider_and_network_path_closed",
            "budget_mutation_path_closed",
            "single_use_token_checkpoint_bound",
        ]
        preview = SingleCaseScoreNodeExecutionPreview(
            execution_confirmation=confirmation,
            execution_plan_sha256=execution_plan_sha256,
            run_id=source_result.run_id,
            source_checkpoint_artifact_id=source_snapshot.checkpoint.artifact_id,
            source_checkpoint_state_sha256=source_snapshot.checkpoint.state_sha256,
            source_checkpoint_envelope_sha256=source_snapshot.checkpoint.artifact_envelope_sha256,
            source_match_transaction_id=source_result.transaction_id,
            upstream_checkpoint_artifact_id=source_result.source_checkpoint_artifact_id,
            trusted_projection_sha256=projection.trusted_projection_sha256,
            requirements_sha256=projection.requirements_sha256,
            evidence_sha256=projection.evidence_sha256,
            matches_sha256=projection.matches_sha256,
            score_sha256=projection.score_sha256,
            score_policy=policy_snapshot,
            score=projection.score,
            plan_sha256=source_snapshot.checkpoint.plan_sha256,
            execution_envelope_sha256=source_snapshot.checkpoint.execution_envelope_sha256,
            component_manifest_sha256=source_snapshot.checkpoint.component_manifest_sha256,
            provider_binding_sha256=source_snapshot.checkpoint.provider_binding_sha256,
            checks=[SingleCaseScoreNodePreflightCheck(check_id=item) for item in check_ids],
        )
        with self._lock:
            self._prepared[confirmation.execution_token] = _PreparedScoreNodeExecution(
                preview=preview,
                projection=projection,
                source_snapshot=source_snapshot,
                runtime=runtime,
                upstream_checkpoint_state_sha256=upstream_receipt.state_sha256,
            )
        return preview.model_copy(deep=True)

    def run(self, request: RunSingleCaseScoreNodeRequest) -> SingleCaseScoreNodeRunResult:
        prepared = self._consume(request)
        preview = prepared.preview
        current_snapshot = prepared.runtime.executor.recover(
            run_id=preview.run_id,
            case_id=preview.case_id,
        )
        intent = prepared.runtime.execution_control.authorize(
            execution_token=request.execution_token,
            snapshot=current_snapshot,
        )
        transaction_id = hashlib.sha256(
            f"{SINGLE_CASE_SCORE_NODE_TRANSACTION_VERSION}:{intent.intent_id}".encode("utf-8")
        ).hexdigest()
        try:
            receipt = prepared.runtime.executor.artifact_store.load_receipt(
                current_snapshot.checkpoint.artifact_id
            )
            state = prepared.runtime.executor.artifact_store.load_checkpoint(receipt)
            projection = build_initial_score_projection(
                state=state,
                upstream_checkpoint_artifact_id=preview.upstream_checkpoint_artifact_id,
                upstream_checkpoint_state_sha256=prepared.upstream_checkpoint_state_sha256,
                expected_trusted_projection_sha256=preview.trusted_projection_sha256,
            )
            if projection != prepared.projection or projection.score_sha256 != preview.score_sha256:
                raise AgentServiceError(
                    "single_case_score_node_preflight_changed",
                    "最终提交前的确定性评分与用户看到的预检不一致。",
                    409,
                )
            staged = prepared.runtime.executor.stage_authorized_deterministic_output(
                authorization=self._authorization(preview, intent, transaction_id),
                output=SyntheticStateObject(
                    object_id=f"local-output:score_initial:{transaction_id[:24]}",
                    object_type="accepted_deterministic_match_score",
                    synthetic_value=projection.score.model_dump_json(),
                ),
            )
            advanced = prepared.runtime.executor.commit_staged_result(staged=staged)
            self._record(
                preview=preview,
                intent=intent,
                transaction_id=transaction_id,
                status="checkpoint_committed",
                checkpoint_artifact_id=advanced.checkpoint.artifact_id,
            )
            self._record(
                preview=preview,
                intent=intent,
                transaction_id=transaction_id,
                status="transaction_committed",
            )
            result = self._result(
                preview=preview,
                intent=intent,
                transaction_id=transaction_id,
                status="completed",
                deterministic_gate="pass",
                snapshot=advanced,
                score=projection.score,
                checkpoint_after_artifact_id=advanced.checkpoint.artifact_id,
                staged=True,
                committed=True,
            )
        except (AgentServiceError, PersistenceError) as exc:
            failure_code = exc.code if isinstance(exc, AgentServiceError) else "single_case_score_node_persistence_failed"
            self._record(
                preview=preview,
                intent=intent,
                transaction_id=transaction_id,
                status="transaction_failed",
                failure_code=failure_code,
            )
            result = self._result(
                preview=preview,
                intent=intent,
                transaction_id=transaction_id,
                status="failed_before_commit",
                deterministic_gate="fail",
                snapshot=current_snapshot,
                failure_code=failure_code,
            )
        self._persist_result(preview, result)
        with self._lock:
            self._last_result = result.model_copy(deep=True)
        return result

    def _consume(self, request: RunSingleCaseScoreNodeRequest) -> _PreparedScoreNodeExecution:
        with self._lock:
            prepared = self._prepared.pop(request.execution_token, None)
        if prepared is None:
            raise AgentServiceError(
                "single_case_score_node_token_invalid_or_used",
                "第 4 节点执行令牌不存在或已经使用。",
                409,
            )
        preview = prepared.preview
        expected = {
            key: getattr(preview, key)
            for key in (
                "execution_plan_sha256", "run_id", "case_id",
                "source_checkpoint_artifact_id", "source_checkpoint_state_sha256",
                "source_checkpoint_envelope_sha256", "source_match_transaction_id",
                "upstream_checkpoint_artifact_id", "trusted_projection_sha256",
                "requirements_sha256", "evidence_sha256", "matches_sha256",
                "score_sha256", "plan_sha256", "execution_envelope_sha256",
                "component_manifest_sha256", "provider_binding_sha256",
            )
        }
        if any(getattr(request, key) != value for key, value in expected.items()):
            raise AgentServiceError(
                "single_case_score_node_confirmation_changed",
                "最终确认与第 4 节点预检不一致，旧令牌已作废。",
                409,
            )
        current = prepared.runtime.executor.recover(
            run_id=preview.run_id,
            case_id=preview.case_id,
        )
        if (
            current.checkpoint.artifact_id != preview.source_checkpoint_artifact_id
            or current.checkpoint.state_sha256 != preview.source_checkpoint_state_sha256
        ):
            raise AgentServiceError(
                "single_case_score_node_confirmation_stale",
                "正式检查点已经变化，必须重新生成评分预检。",
                409,
            )
        return prepared

    @staticmethod
    def _authorization(
        preview: SingleCaseScoreNodeExecutionPreview,
        intent: NodeExecutionIntentRecord,
        transaction_id: str,
    ) -> SingleCaseNodeCommitAuthorization:
        return SingleCaseNodeCommitAuthorization(
            transaction_id=transaction_id,
            intent_id=intent.intent_id,
            run_id=preview.run_id,
            case_id=preview.case_id,
            node_key=preview.node_key,
            node_order=preview.node_order,
            source_checkpoint_artifact_id=preview.source_checkpoint_artifact_id,
            source_checkpoint_state_sha256=preview.source_checkpoint_state_sha256,
            source_checkpoint_envelope_sha256=preview.source_checkpoint_envelope_sha256,
            plan_sha256=preview.plan_sha256,
            execution_envelope_sha256=preview.execution_envelope_sha256,
            component_manifest_sha256=preview.component_manifest_sha256,
            provider_binding_sha256=preview.provider_binding_sha256,
        )

    def _record(
        self,
        *,
        preview: SingleCaseScoreNodeExecutionPreview,
        intent: NodeExecutionIntentRecord,
        transaction_id: str,
        status: Literal["checkpoint_committed", "transaction_committed", "transaction_failed"],
        checkpoint_artifact_id: str | None = None,
        failure_code: str | None = None,
    ) -> None:
        event = NodeTransactionEvent(
            transaction_id=transaction_id,
            intent_id=intent.intent_id,
            status=status,
            recorded_at=datetime.now(timezone.utc),
            checkpoint_artifact_id=checkpoint_artifact_id,
            failure_code=failure_code,
        )
        self.eval_ledger.record_node_transaction_event(
            account_id=self.ledger_account_id,
            provider_binding_sha256=preview.provider_binding_sha256,
            wave_version=SINGLE_CASE_SCORE_NODE_EXECUTION_VERSION,
            plan_sha256=preview.plan_sha256,
            tool=preview.tool,
            case_id=preview.case_id,
            run_id=preview.run_id,
            transaction_id=transaction_id,
            transaction_event_id=status,
            transaction_status=status,
            transaction_json=event.model_dump_json(),
        )

    @staticmethod
    def _result(
        *,
        preview: SingleCaseScoreNodeExecutionPreview,
        intent: NodeExecutionIntentRecord,
        transaction_id: str,
        status: Literal["completed", "failed_before_commit"],
        deterministic_gate: Literal["pass", "fail"],
        snapshot: SingleCaseExecutorSnapshot,
        score: MatchScore | None = None,
        checkpoint_after_artifact_id: str | None = None,
        failure_code: str | None = None,
        staged: bool = False,
        committed: bool = False,
    ) -> SingleCaseScoreNodeRunResult:
        return SingleCaseScoreNodeRunResult(
            status=status,
            deterministic_gate=deterministic_gate,
            completed_at=datetime.now(timezone.utc),
            run_id=preview.run_id,
            intent_id=intent.intent_id,
            transaction_id=transaction_id,
            execution_plan_sha256=preview.execution_plan_sha256,
            source_checkpoint_artifact_id=preview.source_checkpoint_artifact_id,
            checkpoint_after_artifact_id=checkpoint_after_artifact_id,
            score=score,
            score_sha256=preview.score_sha256,
            failure_code=failure_code,
            deterministic_result_durably_staged=staged,
            formal_checkpoint_committed=committed,
            completed_node_keys=snapshot.completed_node_keys,
            next_node_keys=snapshot.next_node_keys,
        )

    def _persist_result(
        self,
        preview: SingleCaseScoreNodeExecutionPreview,
        result: SingleCaseScoreNodeRunResult,
    ) -> None:
        self.eval_ledger.record_wave_result(
            account_id=self.ledger_account_id,
            provider_binding_sha256=preview.provider_binding_sha256,
            wave_version=SINGLE_CASE_SCORE_NODE_EXECUTION_VERSION,
            plan_sha256=preview.plan_sha256,
            tool=preview.tool,
            run_id=f"{preview.run_id}-node-4-result",
            result_json=result.model_dump_json(),
        )

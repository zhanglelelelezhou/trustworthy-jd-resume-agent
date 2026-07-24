from __future__ import annotations

import hashlib
import json
import threading
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Literal

from pydantic import Field, ValidationError

from .bailian_provider import BailianCertificationProfile, BailianProviderAdapter
from .credential_store import CredentialVault
from .domain import BusinessStage, StrictModel
from .errors import AgentServiceError, PersistenceError
from .eval_ledger import EvalLedgerProtocol
from .eval_state_artifact import SyntheticStateObject
from .execution_control import NodeExecutionIntentRecord, NodeExecutionTokenPreview
from .extract_requirements_eval import (
    EvalProviderSnapshot,
    ExtractRequirementsProviderOutput,
    evaluate_extract_requirements_output,
    extract_requirements_case_for_scenario,
)
from .match_requirements_eval import (
    MATCH_REQUIREMENTS_EVAL_POLICY_VERSION,
    MATCH_REQUIREMENTS_EVAL_TOOL,
    MATCH_REQUIREMENTS_MAX_OUTPUT_TOKENS,
    MATCH_REQUIREMENTS_OUTPUT_CONTRACT,
    MATCH_REQUIREMENTS_PROMPT_VERSION,
    MatchRequirementsCaseResult,
    SyntheticMatchEvidence,
    SyntheticRequirementMatchCase,
    evaluate_match_requirements_output,
    match_requirements_case_for_scenario,
    materialize_match_requirements_inputs,
)
from .node_transaction import NodeTransactionEvent
from .outbound_preflight import inspect_outbound_request_read_only
from .privacy_gateway import (
    BudgetManager,
    ConsentRegistry,
    GatewayCallRequest,
    GatewayResponse,
    InMemoryOutboundAuditLedger,
    LocalIdentityVault,
    ModelExecutionKind,
    OutboundField,
    OutboundPrivacyGateway,
    PrivacyDataClass,
)
from .provider import ApprovedProviderRequest, ProviderAdapter, ProviderResponse
from .resume_evidence_eval import (
    ResumeEvidenceProviderOutput,
    evaluate_resume_evidence_output,
    resume_evidence_case_for_scenario,
)
from .security_events import InMemorySecurityEventLedger
from .single_case_checkpoint_handoff import SingleCaseCheckpointHandoffService
from .single_case_execution_bootstrap import SINGLE_CASE_LIVE_LEDGER_ACCOUNT_ID
from .single_case_executor import (
    SingleCaseExecutorSnapshot,
    SingleCaseNodeCommitAuthorization,
)
from .single_case_next_node_execution import SingleCaseNextNodeRunResult
from .single_case_six_step_preflight import SELECTED_CASE_ID


SINGLE_CASE_MATCH_NODE_PREVIEW_VERSION = (
    "single-case-match-node-execution-preview-v1"
)
SINGLE_CASE_MATCH_NODE_EXECUTION_VERSION = "single-case-match-node-live-v1"
SINGLE_CASE_MATCH_NODE_TRANSACTION_VERSION = (
    "single-case-match-node-transaction-v1"
)
SINGLE_CASE_MATCH_NODE_SESSION_ID = "m4-5n-single-case-match-node"


class SingleCaseMatchNodePreflightCheck(StrictModel):
    check_id: str = Field(min_length=1)
    status: Literal["pass"] = "pass"


class SingleCaseMatchNodeExecutionPreview(StrictModel):
    preview_version: Literal[SINGLE_CASE_MATCH_NODE_PREVIEW_VERSION] = (
        SINGLE_CASE_MATCH_NODE_PREVIEW_VERSION
    )
    execution_version: Literal[SINGLE_CASE_MATCH_NODE_EXECUTION_VERSION] = (
        SINGLE_CASE_MATCH_NODE_EXECUTION_VERSION
    )
    execution_confirmation: NodeExecutionTokenPreview
    execution_plan_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    run_id: str = Field(min_length=1, max_length=200)
    case_id: Literal[SELECTED_CASE_ID] = SELECTED_CASE_ID
    calibration_case_id: str = Field(min_length=1, max_length=200)
    source_checkpoint_artifact_id: str = Field(min_length=36, max_length=36)
    source_checkpoint_state_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    source_checkpoint_envelope_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    upstream_requirements_object_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    upstream_evidence_object_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    trusted_projection_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    node_key: Literal["match_initial"] = "match_initial"
    node_order: Literal[3] = 3
    tool: Literal["match_requirements_to_evidence"] = MATCH_REQUIREMENTS_EVAL_TOOL
    prompt_contract_version: Literal[MATCH_REQUIREMENTS_PROMPT_VERSION] = (
        MATCH_REQUIREMENTS_PROMPT_VERSION
    )
    eval_policy_version: Literal[MATCH_REQUIREMENTS_EVAL_POLICY_VERSION] = (
        MATCH_REQUIREMENTS_EVAL_POLICY_VERSION
    )
    materialized_requirements: str = Field(min_length=1)
    materialized_evidence: str = Field(min_length=1)
    materialized_output_contract: str = Field(min_length=1)
    materialized_payload: str = Field(min_length=1)
    payload_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    output_contract_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    payload_utf8_bytes: int = Field(gt=0)
    estimated_input_tokens: int = Field(gt=0)
    budgeted_input_tokens: int = Field(gt=0)
    maximum_output_tokens: Literal[1024] = MATCH_REQUIREMENTS_MAX_OUTPUT_TOKENS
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
    check_count: Literal[28] = 28
    passed_check_count: Literal[28] = 28
    checks: list[SingleCaseMatchNodePreflightCheck] = Field(
        min_length=28,
        max_length=28,
    )
    upstream_provider_outputs_revalidated: Literal[True] = True
    deterministic_state_projection_used: Literal[True] = True
    exact_checkpoint_bound: Literal[True] = True
    one_billable_call_maximum: Literal[True] = True
    semantic_eval_required_before_checkpoint_commit: Literal[True] = True
    encrypted_result_staging_required: Literal[True] = True
    next_graph_node_execution_forbidden: Literal[True] = True
    raw_upstream_output_exposed: Literal[False] = False
    raw_token_persisted: Literal[False] = False
    automatic_retry_enabled: Literal[False] = False
    real_material_included: Literal[False] = False
    locked_set_included: Literal[False] = False
    network_called: Literal[False] = False
    model_called: Literal[False] = False
    budget_reservation_created: Literal[False] = False
    request_audit_written: Literal[False] = False
    actual_cost_yuan: Literal[0] = 0
    execution_endpoint_available: Literal[True] = True


class RunSingleCaseMatchNodeRequest(StrictModel):
    execution_token: str = Field(pattern=r"^[0-9a-f]{64}$")
    execution_plan_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    run_id: str = Field(min_length=1, max_length=200)
    case_id: Literal[SELECTED_CASE_ID] = SELECTED_CASE_ID
    calibration_case_id: str = Field(min_length=1, max_length=200)
    source_checkpoint_artifact_id: str = Field(min_length=36, max_length=36)
    source_checkpoint_state_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    source_checkpoint_envelope_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    upstream_requirements_object_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    upstream_evidence_object_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    trusted_projection_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    payload_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    output_contract_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    plan_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    execution_envelope_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    component_manifest_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    provider_binding_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    endpoint: str = Field(min_length=1)
    model_snapshot: str = Field(min_length=1)
    consent_id: str = Field(min_length=1)
    privacy_policy_version: str = Field(min_length=1)
    price_version: str = Field(min_length=1)
    worst_case_reservation_yuan: float = Field(gt=0)
    confirm_exact_visible_structured_payload: Literal[True]
    confirm_single_billable_model_call: Literal[True]
    confirm_cost_ceiling: Literal[True]
    confirm_semantic_eval_before_commit: Literal[True]
    confirm_no_automatic_retry_or_next_node: Literal[True]


class SingleCaseMatchNodeRunResult(StrictModel):
    execution_version: Literal[SINGLE_CASE_MATCH_NODE_EXECUTION_VERSION] = (
        SINGLE_CASE_MATCH_NODE_EXECUTION_VERSION
    )
    transaction_version: Literal[SINGLE_CASE_MATCH_NODE_TRANSACTION_VERSION] = (
        SINGLE_CASE_MATCH_NODE_TRANSACTION_VERSION
    )
    status: Literal["completed", "failed_before_dispatch", "uncertain"]
    eval_gate: Literal["pass", "fail", "not_evaluated"]
    completed_at: datetime
    run_id: str = Field(min_length=1, max_length=200)
    case_id: Literal[SELECTED_CASE_ID] = SELECTED_CASE_ID
    calibration_case_id: str = Field(min_length=1, max_length=200)
    node_key: Literal["match_initial"] = "match_initial"
    node_order: Literal[3] = 3
    tool: Literal["match_requirements_to_evidence"] = MATCH_REQUIREMENTS_EVAL_TOOL
    intent_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    transaction_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    execution_plan_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    payload_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    trusted_projection_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    source_checkpoint_artifact_id: str = Field(min_length=36, max_length=36)
    checkpoint_after_artifact_id: str | None = Field(
        default=None,
        min_length=36,
        max_length=36,
    )
    provider_request_id: str | None = None
    model_snapshot: str = Field(min_length=1)
    case_result: MatchRequirementsCaseResult | None = None
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    actual_cost_yuan: float | None = Field(default=None, ge=0)
    worst_case_reservation_yuan: float = Field(gt=0)
    reservation_status: Literal["committed", "released", "held"]
    failure_code: str | None = None
    provider_dispatch_attempted: bool
    provider_result_durably_staged: bool
    formal_eval_checkpoint_committed: bool
    completed_node_keys: list[str]
    next_node_keys: list[str] = Field(max_length=1)
    automatic_retry_count: Literal[0] = 0
    retry_permitted: Literal[False] = False
    real_material_included: Literal[False] = False
    locked_set_included: Literal[False] = False
    business_agent_state_committed: Literal[False] = False
    next_graph_node_executed: Literal[False] = False


@dataclass(frozen=True)
class _PreparedMatchNodeExecution:
    preview: SingleCaseMatchNodeExecutionPreview
    gateway_request: GatewayCallRequest
    calibration_case: SyntheticRequirementMatchCase
    provider_snapshot: EvalProviderSnapshot
    source_snapshot: SingleCaseExecutorSnapshot
    runtime: SingleCaseCheckpointHandoffService


class SingleCaseMatchNodeExecutionService:
    def __init__(
        self,
        *,
        credential_vault: CredentialVault,
        consent_registry: ConsentRegistry,
        budget_manager: BudgetManager,
        budget_account_id: str,
        ledger_account_id: str = SINGLE_CASE_LIVE_LEDGER_ACCOUNT_ID,
        audit_ledger: InMemoryOutboundAuditLedger,
        security_event_ledger: InMemorySecurityEventLedger,
        identity_vault: LocalIdentityVault,
        adapter_factory: Callable[
            [BailianCertificationProfile, CredentialVault],
            BailianProviderAdapter,
        ],
        snapshot_resolver: Callable[[], EvalProviderSnapshot],
        state_version_resolver: Callable[[str], int],
        provider_binding_resolver: Callable[[], str | None],
        eval_ledger: EvalLedgerProtocol,
    ) -> None:
        self.credential_vault = credential_vault
        self.consent_registry = consent_registry
        self.budget_manager = budget_manager
        self.budget_account_id = budget_account_id
        self.ledger_account_id = ledger_account_id
        self.audit_ledger = audit_ledger
        self.security_event_ledger = security_event_ledger
        self.identity_vault = identity_vault
        self.adapter_factory = adapter_factory
        self.snapshot_resolver = snapshot_resolver
        self.state_version_resolver = state_version_resolver
        self.provider_binding_resolver = provider_binding_resolver
        self.eval_ledger = eval_ledger
        self._prepared: dict[str, _PreparedMatchNodeExecution] = {}
        self._last_result: SingleCaseMatchNodeRunResult | None = None
        self._lock = threading.RLock()

    def invalidate(self) -> None:
        with self._lock:
            self._prepared.clear()
            self._last_result = None

    def last_result(self) -> SingleCaseMatchNodeRunResult | None:
        with self._lock:
            return self._last_result.model_copy(deep=True) if self._last_result else None

    def restore_last_result(
        self,
        *,
        provider_binding_sha256: str,
        plan_sha256: str,
    ) -> SingleCaseMatchNodeRunResult | None:
        with self._lock:
            if self._last_result is not None:
                return self._last_result.model_copy(deep=True)
        raw = self.eval_ledger.load_last_wave_result(
            account_id=self.ledger_account_id,
            provider_binding_sha256=provider_binding_sha256,
            wave_version=SINGLE_CASE_MATCH_NODE_EXECUTION_VERSION,
            plan_sha256=plan_sha256,
            tool=MATCH_REQUIREMENTS_EVAL_TOOL,
        )
        if raw is None:
            return None
        try:
            result = SingleCaseMatchNodeRunResult.model_validate_json(raw)
        except ValueError as exc:
            raise AgentServiceError(
                "single_case_match_node_result_invalid",
                "持久账本中的第 3 节点结果不符合当前合同。",
                409,
            ) from exc
        with self._lock:
            self._last_result = result.model_copy(deep=True)
        return result

    def prepare(
        self,
        *,
        source_result: SingleCaseNextNodeRunResult,
        runtime: SingleCaseCheckpointHandoffService,
    ) -> SingleCaseMatchNodeExecutionPreview:
        if not self.eval_ledger.persistent or not self.eval_ledger.verify_integrity():
            raise AgentServiceError(
                "single_case_match_node_ledger_unavailable",
                "第 3 节点真实执行需要完整性通过的持久账本。",
                409,
            )
        if (
            source_result.status != "completed"
            or source_result.eval_gate != "pass"
            or not source_result.formal_eval_checkpoint_committed
            or source_result.checkpoint_after_artifact_id is None
        ):
            raise AgentServiceError(
                "single_case_match_node_source_result_invalid",
                "第 3 节点需要已通过 Eval 并提交检查点的第 2 节点结果。",
                409,
            )
        source_snapshot = runtime.executor.recover(
            run_id=source_result.run_id,
            case_id=source_result.case_id,
        )
        if self.restore_last_result(
            provider_binding_sha256=(
                source_snapshot.checkpoint.provider_binding_sha256
            ),
            plan_sha256=source_snapshot.checkpoint.plan_sha256,
        ) is not None:
            raise AgentServiceError(
                "single_case_match_node_result_already_exists",
                "第 3 节点已经存在终态结果，不能再次调用。",
                409,
            )
        if (
            source_snapshot.completed_node_keys
            != ["extract_requirements", "extract_evidence"]
            or source_snapshot.next_node_keys != ["match_initial"]
            or source_snapshot.checkpoint.artifact_id
            != source_result.checkpoint_after_artifact_id
        ):
            raise AgentServiceError(
                "single_case_match_node_checkpoint_not_at_node_three",
                "正式检查点没有停在唯一的第 3 节点前。",
                409,
            )
        snapshot = self.snapshot_resolver()
        provider_binding = self.provider_binding_resolver()
        if provider_binding != source_snapshot.checkpoint.provider_binding_sha256:
            raise AgentServiceError(
                "single_case_match_node_provider_binding_changed",
                "当前 Provider 与第 2 节点检查点绑定不一致。",
                409,
            )
        (
            calibration_case,
            requirements_object_sha256,
            evidence_object_sha256,
            trusted_projection_sha256,
        ) = self._trusted_projection(
            runtime=runtime,
            source_snapshot=source_snapshot,
        )
        requirements, evidence = materialize_match_requirements_inputs(
            calibration_case
        )
        gateway_request = self._gateway_request(
            snapshot=snapshot,
            case=calibration_case,
            requirements=requirements,
            evidence=evidence,
            source_checkpoint_artifact_id=(
                source_snapshot.checkpoint.artifact_id
            ),
            call_id="m4-5n-read-only-preflight",
        )
        consent = self.consent_registry.get(snapshot.consent_id)
        inspected = inspect_outbound_request_read_only(
            request=gateway_request,
            policy=snapshot.profile.gateway_policy(),
            consent=consent,
            current_state_version=snapshot.configuration_version,
        )
        budget = self.budget_manager.snapshot(self.budget_account_id)
        remaining = max(
            0.0,
            budget.hard_limit_yuan - budget.spent_yuan - budget.reserved_yuan,
        )
        if inspected.worst_case_cost_yuan > remaining + 1e-9:
            raise AgentServiceError(
                "model_budget_exceeded",
                "第 3 节点费用上限超过当前 Eval 剩余预算。",
                409,
            )
        confirmation = runtime.execution_control.prepare_token(
            snapshot=source_snapshot
        )
        output_contract_sha256 = hashlib.sha256(
            MATCH_REQUIREMENTS_OUTPUT_CONTRACT.encode("utf-8")
        ).hexdigest()
        binding = {
            "calibration_case_id": calibration_case.case_id,
            "checkpoint_artifact_id": source_snapshot.checkpoint.artifact_id,
            "checkpoint_state_sha256": source_snapshot.checkpoint.state_sha256,
            "consent_id": snapshot.consent_id,
            "execution_token_sha256": confirmation.execution_token_sha256,
            "payload_sha256": inspected.payload_sha256,
            "price_version": snapshot.profile.price_version,
            "provider_binding_sha256": provider_binding,
            "run_id": source_result.run_id,
            "trusted_projection_sha256": trusted_projection_sha256,
            "worst_case_reservation_yuan": inspected.worst_case_cost_yuan,
        }
        execution_plan_sha256 = _sha256_json(binding)
        check_ids = [
            "formal_checkpoint_recovered",
            "formal_checkpoint_aead_authenticated",
            "formal_checkpoint_at_unique_node_three",
            "node_two_terminal_result_bound",
            "node_two_eval_pass_bound",
            "node_two_checkpoint_commit_bound",
            "requirements_provider_output_revalidated",
            "evidence_provider_output_revalidated",
            "requirements_stable_ids_projected",
            "evidence_stable_ids_projected",
            "trusted_projection_hash_bound",
            "raw_job_description_excluded",
            "raw_resume_text_excluded",
            "chat_history_excluded",
            "locked_set_excluded",
            "scoring_context_excluded",
            "output_contract_version_bound",
            "prompt_payload_exactly_serialized",
            "context_field_allowlist_verified",
            "source_refs_synthetic_only",
            "provider_snapshot_bound",
            "consent_snapshot_bound",
            "privacy_policy_bound",
            "price_version_bound",
            "budget_ceiling_available",
            "single_use_token_checkpoint_bound",
            "semantic_eval_before_commit_required",
            "automatic_retry_and_next_node_closed",
        ]
        preview = SingleCaseMatchNodeExecutionPreview(
            execution_confirmation=confirmation,
            execution_plan_sha256=execution_plan_sha256,
            run_id=source_result.run_id,
            calibration_case_id=calibration_case.case_id,
            source_checkpoint_artifact_id=(
                source_snapshot.checkpoint.artifact_id
            ),
            source_checkpoint_state_sha256=(
                source_snapshot.checkpoint.state_sha256
            ),
            source_checkpoint_envelope_sha256=(
                source_snapshot.checkpoint.artifact_envelope_sha256
            ),
            upstream_requirements_object_sha256=requirements_object_sha256,
            upstream_evidence_object_sha256=evidence_object_sha256,
            trusted_projection_sha256=trusted_projection_sha256,
            materialized_requirements=requirements,
            materialized_evidence=evidence,
            materialized_output_contract=MATCH_REQUIREMENTS_OUTPUT_CONTRACT,
            materialized_payload=inspected.materialized_payload,
            payload_sha256=inspected.payload_sha256,
            output_contract_sha256=output_contract_sha256,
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
            privacy_policy_version=snapshot.profile.privacy_policy_version,
            price_version=snapshot.profile.price_version,
            configuration_version=snapshot.configuration_version,
            worst_case_reservation_yuan=inspected.worst_case_cost_yuan,
            eval_budget_spent_yuan=budget.spent_yuan,
            eval_budget_preexisting_reserved_yuan=budget.reserved_yuan,
            eval_budget_remaining_yuan=remaining,
            checks=[
                SingleCaseMatchNodePreflightCheck(check_id=item)
                for item in check_ids
            ],
        )
        with self._lock:
            self._prepared[confirmation.execution_token] = (
                _PreparedMatchNodeExecution(
                    preview=preview,
                    gateway_request=gateway_request.model_copy(
                        update={"call_id": "pending-intent"}
                    ),
                    calibration_case=calibration_case,
                    provider_snapshot=snapshot,
                    source_snapshot=source_snapshot,
                    runtime=runtime,
                )
            )
        return preview.model_copy(deep=True)

    def run(
        self,
        request: RunSingleCaseMatchNodeRequest,
    ) -> SingleCaseMatchNodeRunResult:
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
            f"{SINGLE_CASE_MATCH_NODE_TRANSACTION_VERSION}:{intent.intent_id}".encode(
                "utf-8"
            )
        ).hexdigest()
        profile = prepared.provider_snapshot.profile
        adapter: BailianProviderAdapter | None = None
        tracker: _MatchNodeDispatchTrackingAdapter | None = None
        response: GatewayResponse | None = None
        case_result: MatchRequirementsCaseResult | None = None
        staged_artifact_id: str | None = None
        budget_closed = False
        try:
            adapter = self.adapter_factory(profile, self.credential_vault)
            tracker = _MatchNodeDispatchTrackingAdapter(
                underlying=adapter,
                on_dispatch=lambda status: self._record_dispatch_boundary(
                    preview=preview,
                    intent=intent,
                    transaction_id=transaction_id,
                    status=status,
                ),
            )
            gateway = OutboundPrivacyGateway(
                policy=profile.gateway_policy(),
                provider_adapter=tracker,
                consent_registry=self.consent_registry,
                budget_manager=self.budget_manager,
                audit_ledger=self.audit_ledger,
                security_event_ledger=self.security_event_ledger,
                identity_vault=self.identity_vault,
                state_version_resolver=self.state_version_resolver,
            )
            response = gateway.invoke(
                prepared.gateway_request.model_copy(
                    update={"call_id": transaction_id}
                )
            )
            case_result = evaluate_match_requirements_output(
                case=prepared.calibration_case,
                output_text=response.output_text,
                attempt_id=transaction_id,
                provider_request_id=response.provider_request_id,
                input_tokens=response.input_tokens,
                output_tokens=response.output_tokens,
                actual_cost_yuan=response.actual_cost_yuan,
            )
            provider_request_hash = hashlib.sha256(
                response.provider_request_id.encode("utf-8")
            ).hexdigest()
            if not case_result.passed:
                self._record(
                    preview=preview,
                    intent=intent,
                    transaction_id=transaction_id,
                    status="provider_rejected",
                    actual_cost_yuan=response.actual_cost_yuan,
                    input_tokens=response.input_tokens,
                    output_tokens=response.output_tokens,
                    provider_request_id_sha256=provider_request_hash,
                    failure_code="match_requirements_eval_gate_failed",
                )
                self._close_reservation(
                    preview,
                    intent,
                    transaction_id,
                    response.actual_cost_yuan,
                )
                budget_closed = True
                self._record(
                    preview=preview,
                    intent=intent,
                    transaction_id=transaction_id,
                    status="transaction_failed",
                    failure_code="match_requirements_eval_gate_failed",
                )
                result = self._result(
                    preview=preview,
                    intent=intent,
                    transaction_id=transaction_id,
                    status="completed",
                    eval_gate="fail",
                    case_result=case_result,
                    response=response,
                    reservation_status="committed",
                    failure_code="match_requirements_eval_gate_failed",
                    source_snapshot=current_snapshot,
                )
            else:
                staged = prepared.runtime.executor.stage_authorized_output(
                    authorization=self._authorization(
                        preview=preview,
                        intent=intent,
                        transaction_id=transaction_id,
                    ),
                    output=SyntheticStateObject(
                        object_id=(
                            f"live-output:match_initial:{transaction_id[:24]}"
                        ),
                        object_type="accepted_match_requirements_provider_output",
                        synthetic_value=response.output_text,
                    ),
                    input_tokens=response.input_tokens,
                    output_tokens=response.output_tokens,
                    actual_cost_yuan=response.actual_cost_yuan,
                )
                staged_artifact_id = staged.checkpoint.artifact_id
                self._record(
                    preview=preview,
                    intent=intent,
                    transaction_id=transaction_id,
                    status="provider_succeeded",
                    actual_cost_yuan=response.actual_cost_yuan,
                    input_tokens=response.input_tokens,
                    output_tokens=response.output_tokens,
                    provider_request_id_sha256=provider_request_hash,
                    staged_result=staged,
                )
                advanced = prepared.runtime.executor.commit_staged_result(
                    staged=staged
                )
                self._record(
                    preview=preview,
                    intent=intent,
                    transaction_id=transaction_id,
                    status="checkpoint_committed",
                    checkpoint_artifact_id=advanced.checkpoint.artifact_id,
                )
                self._close_reservation(
                    preview,
                    intent,
                    transaction_id,
                    response.actual_cost_yuan,
                )
                budget_closed = True
                self._record(
                    preview=preview,
                    intent=intent,
                    transaction_id=transaction_id,
                    status="transaction_committed",
                    actual_cost_yuan=response.actual_cost_yuan,
                )
                result = self._result(
                    preview=preview,
                    intent=intent,
                    transaction_id=transaction_id,
                    status="completed",
                    eval_gate="pass",
                    case_result=case_result,
                    response=response,
                    reservation_status="committed",
                    source_snapshot=advanced,
                    checkpoint_after_artifact_id=advanced.checkpoint.artifact_id,
                    staged=True,
                    checkpoint_committed=True,
                )
        except AgentServiceError as exc:
            result = self._handle_failure(
                preview=preview,
                intent=intent,
                transaction_id=transaction_id,
                current_snapshot=current_snapshot,
                runtime=prepared.runtime,
                profile=profile,
                tracker=tracker,
                response=response,
                staged_artifact_id=staged_artifact_id,
                budget_closed=budget_closed,
                failure_code=exc.code,
            )
        except Exception:
            result = self._handle_failure(
                preview=preview,
                intent=intent,
                transaction_id=transaction_id,
                current_snapshot=current_snapshot,
                runtime=prepared.runtime,
                profile=profile,
                tracker=tracker,
                response=response,
                staged_artifact_id=staged_artifact_id,
                budget_closed=budget_closed,
                failure_code="single_case_match_node_internal_error",
            )
        finally:
            if adapter is not None:
                try:
                    adapter.close()
                except Exception:
                    pass
        self._persist_result(preview, result)
        with self._lock:
            self._last_result = result.model_copy(deep=True)
        return result

    def _trusted_projection(
        self,
        *,
        runtime: SingleCaseCheckpointHandoffService,
        source_snapshot: SingleCaseExecutorSnapshot,
    ) -> tuple[SyntheticRequirementMatchCase, str, str, str]:
        try:
            receipt = runtime.executor.artifact_store.load_receipt(
                source_snapshot.checkpoint.artifact_id
            )
            state = runtime.executor.artifact_store.load_checkpoint(receipt)
        except PersistenceError as exc:
            raise AgentServiceError(
                "single_case_match_node_checkpoint_authentication_failed",
                "第 2 节点检查点没有通过第 3 节点接力认证。",
                409,
            ) from exc
        if (
            state.case_id != SELECTED_CASE_ID
            or state.completed_node_keys
            != ["extract_requirements", "extract_evidence"]
            or state.next_node_keys != ["match_initial"]
        ):
            raise AgentServiceError(
                "single_case_match_node_source_projection_stale",
                "第 2 节点加密状态与正式检查点路由不一致。",
                409,
            )
        requirements_objects = [
            item
            for item in state.state_objects
            if item.object_type == "staged_single_node_provider_output"
        ]
        evidence_objects = [
            item
            for item in state.state_objects
            if item.object_type == "accepted_resume_evidence_provider_output"
        ]
        if len(requirements_objects) != 1 or len(evidence_objects) != 1:
            raise AgentServiceError(
                "single_case_match_node_upstream_output_missing",
                "第 3 节点需要唯一的已验收岗位要求和简历证据输出。",
                409,
            )
        requirements_object = requirements_objects[0]
        evidence_object = evidence_objects[0]
        requirements_sha256 = _sha256_json(
            requirements_object.model_dump(mode="json")
        )
        evidence_sha256 = _sha256_json(
            evidence_object.model_dump(mode="json")
        )
        extract_case = extract_requirements_case_for_scenario(SELECTED_CASE_ID)
        resume_case = resume_evidence_case_for_scenario(SELECTED_CASE_ID)
        revalidated_requirements = evaluate_extract_requirements_output(
            case=extract_case,
            output_text=requirements_object.synthetic_value,
            attempt_id="checkpoint-revalidation-requirements",
            provider_request_id="local-checkpoint-revalidation",
            input_tokens=0,
            output_tokens=0,
            actual_cost_yuan=0,
        )
        revalidated_evidence = evaluate_resume_evidence_output(
            case=resume_case,
            output_text=evidence_object.synthetic_value,
            attempt_id="checkpoint-revalidation-evidence",
            provider_request_id="local-checkpoint-revalidation",
            input_tokens=0,
            output_tokens=0,
            actual_cost_yuan=0,
        )
        if not revalidated_requirements.passed or not revalidated_evidence.passed:
            raise AgentServiceError(
                "single_case_match_node_upstream_eval_stale",
                "上游模型输出没有通过当前 Eval 版本的重新验证。",
                409,
            )
        try:
            requirements_output = ExtractRequirementsProviderOutput.model_validate_json(
                requirements_object.synthetic_value
            )
            evidence_output = ResumeEvidenceProviderOutput.model_validate_json(
                evidence_object.synthetic_value
            )
        except (ValidationError, ValueError) as exc:
            raise AgentServiceError(
                "single_case_match_node_upstream_contract_invalid",
                "上游模型输出无法投影为第 3 节点结构化输入。",
                409,
            ) from exc
        template = match_requirements_case_for_scenario(SELECTED_CASE_ID)
        expected_skills = [item.normalized_skill for item in template.requirements]
        requirement_skills = [
            item.normalized_skill for item in requirements_output.requirements
        ]
        if (
            len(requirement_skills) != len(set(requirement_skills))
            or set(requirement_skills) != set(expected_skills)
        ):
            raise AgentServiceError(
                "single_case_match_node_requirement_projection_invalid",
                "岗位要求输出不能唯一映射到第 3 节点稳定要求 ID。",
                409,
            )
        units_by_skill: dict[str, list[object]] = {}
        for unit in evidence_output.evidence_units:
            if unit.normalized_skill is None:
                raise AgentServiceError(
                    "single_case_match_node_evidence_projection_invalid",
                    "当前校准案例的证据单元必须具有明确技能标签。",
                    409,
                )
            units_by_skill.setdefault(unit.normalized_skill, []).append(unit)
        if set(units_by_skill) != set(expected_skills) or any(
            len(items) != 1 for items in units_by_skill.values()
        ):
            raise AgentServiceError(
                "single_case_match_node_evidence_projection_invalid",
                "简历证据输出不能唯一映射到第 3 节点稳定证据 ID。",
                409,
            )
        template_evidence_by_skill = {
            item.normalized_skill: item for item in template.evidence
        }
        projected_evidence: list[SyntheticMatchEvidence] = []
        for skill in expected_skills:
            unit = units_by_skill[skill][0]
            template_item = template_evidence_by_skill[skill]
            source_hash = hashlib.sha256(
                unit.source_quote.encode("utf-8")  # type: ignore[attr-defined]
            ).hexdigest()
            projected_evidence.append(SyntheticMatchEvidence(
                evidence_id=template_item.evidence_id,
                atomic_claim=unit.atomic_claim,  # type: ignore[attr-defined]
                normalized_skill=skill,
                explicit_skill_mentions=[skill],
                scope_limitations=_scope_limitations(
                    unit.source_quote + "\n" + unit.atomic_claim  # type: ignore[attr-defined]
                ),
                support_scope=unit.support_scope,  # type: ignore[attr-defined]
                needs_clarification=unit.needs_clarification,  # type: ignore[attr-defined]
                source_ref=(
                    "checkpoint:"
                    f"{source_snapshot.checkpoint.artifact_id}:quote:{source_hash[:16]}"
                ),
            ))
        projection_suffix = source_snapshot.checkpoint.state_sha256[:16]
        projected = template.model_copy(
            update={
                "requirement_version": (
                    f"{template.requirement_version}:checkpoint:{projection_suffix}"
                ),
                "evidence_version": (
                    f"{template.evidence_version}:checkpoint:{projection_suffix}"
                ),
                "evidence": projected_evidence,
            },
            deep=True,
        )
        projected = SyntheticRequirementMatchCase.model_validate(
            projected.model_dump(mode="json")
        )
        projection_sha256 = _sha256_json(projected.model_dump(mode="json"))
        return (
            projected,
            requirements_sha256,
            evidence_sha256,
            projection_sha256,
        )

    def _consume(
        self,
        request: RunSingleCaseMatchNodeRequest,
    ) -> _PreparedMatchNodeExecution:
        with self._lock:
            prepared = self._prepared.pop(request.execution_token, None)
        if prepared is None:
            raise AgentServiceError(
                "single_case_match_node_token_invalid_or_used",
                "第 3 节点执行令牌不存在或已经使用。",
                409,
            )
        preview = prepared.preview
        if preview.execution_confirmation.expires_at <= datetime.now(timezone.utc):
            raise AgentServiceError(
                "single_case_match_node_token_expired",
                "第 3 节点执行确认已过期，请重新生成。",
                409,
            )
        expected = {
            "execution_plan_sha256": preview.execution_plan_sha256,
            "run_id": preview.run_id,
            "case_id": preview.case_id,
            "calibration_case_id": preview.calibration_case_id,
            "source_checkpoint_artifact_id": preview.source_checkpoint_artifact_id,
            "source_checkpoint_state_sha256": preview.source_checkpoint_state_sha256,
            "source_checkpoint_envelope_sha256": preview.source_checkpoint_envelope_sha256,
            "upstream_requirements_object_sha256": (
                preview.upstream_requirements_object_sha256
            ),
            "upstream_evidence_object_sha256": (
                preview.upstream_evidence_object_sha256
            ),
            "trusted_projection_sha256": preview.trusted_projection_sha256,
            "payload_sha256": preview.payload_sha256,
            "output_contract_sha256": preview.output_contract_sha256,
            "plan_sha256": preview.plan_sha256,
            "execution_envelope_sha256": preview.execution_envelope_sha256,
            "component_manifest_sha256": preview.component_manifest_sha256,
            "provider_binding_sha256": preview.provider_binding_sha256,
            "endpoint": preview.endpoint,
            "model_snapshot": preview.model_snapshot,
            "consent_id": preview.consent_id,
            "privacy_policy_version": preview.privacy_policy_version,
            "price_version": preview.price_version,
        }
        if any(getattr(request, key) != value for key, value in expected.items()) or abs(
            request.worst_case_reservation_yuan - preview.worst_case_reservation_yuan
        ) > 1e-9:
            raise AgentServiceError(
                "single_case_match_node_confirmation_changed",
                "最终确认与第 3 节点预检不一致，旧令牌已作废。",
                409,
            )
        snapshot = self.snapshot_resolver()
        current_checkpoint = prepared.runtime.executor.recover(
            run_id=preview.run_id,
            case_id=preview.case_id,
        )
        if (
            snapshot.configuration_version != preview.configuration_version
            or snapshot.consent_id != preview.consent_id
            or self.provider_binding_resolver() != preview.provider_binding_sha256
            or current_checkpoint.checkpoint.artifact_id
            != preview.source_checkpoint_artifact_id
            or current_checkpoint.checkpoint.state_sha256
            != preview.source_checkpoint_state_sha256
        ):
            raise AgentServiceError(
                "single_case_match_node_confirmation_stale",
                "Provider、授权或正式检查点已经变化，旧确认已作废。",
                409,
            )
        return prepared

    def _gateway_request(
        self,
        *,
        snapshot: EvalProviderSnapshot,
        case: SyntheticRequirementMatchCase,
        requirements: str,
        evidence: str,
        source_checkpoint_artifact_id: str,
        call_id: str,
    ) -> GatewayCallRequest:
        source_refs = [
            f"synthetic-eval:{case.case_id}",
            f"scenario:{SELECTED_CASE_ID}",
            f"checkpoint:{source_checkpoint_artifact_id}",
        ]
        return GatewayCallRequest(
            call_id=call_id,
            session_id=SINGLE_CASE_MATCH_NODE_SESSION_ID,
            tool=MATCH_REQUIREMENTS_EVAL_TOOL,
            stage=BusinessStage.INITIAL_MATCH,
            input_state_version=snapshot.configuration_version,
            provider_id=snapshot.profile.provider_id,
            endpoint=snapshot.profile.endpoint,
            model_snapshot=snapshot.profile.model_snapshot,
            purpose="model_eval_runner",
            fields=[
                OutboundField(
                    name="requirements",
                    value=requirements,
                    data_class=PrivacyDataClass.DERIVED_METADATA,
                    source_refs=source_refs,
                ),
                OutboundField(
                    name="evidence",
                    value=evidence,
                    data_class=PrivacyDataClass.JOB_SENSITIVE,
                    source_refs=source_refs,
                ),
            ],
            output_contract=MATCH_REQUIREMENTS_OUTPUT_CONTRACT,
            max_output_tokens=MATCH_REQUIREMENTS_MAX_OUTPUT_TOKENS,
            consent_id=snapshot.consent_id,
            execution_kind=ModelExecutionKind.MODEL_EVAL,
            budget_account_ids=[self.budget_account_id],
            synthetic_material=True,
        )

    @staticmethod
    def _authorization(
        *,
        preview: SingleCaseMatchNodeExecutionPreview,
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
            source_checkpoint_envelope_sha256=(
                preview.source_checkpoint_envelope_sha256
            ),
            plan_sha256=preview.plan_sha256,
            execution_envelope_sha256=preview.execution_envelope_sha256,
            component_manifest_sha256=preview.component_manifest_sha256,
            provider_binding_sha256=preview.provider_binding_sha256,
        )

    def _handle_failure(
        self,
        *,
        preview: SingleCaseMatchNodeExecutionPreview,
        intent: NodeExecutionIntentRecord,
        transaction_id: str,
        current_snapshot: SingleCaseExecutorSnapshot,
        runtime: SingleCaseCheckpointHandoffService,
        profile: BailianCertificationProfile,
        tracker: _MatchNodeDispatchTrackingAdapter | None,
        response: GatewayResponse | None,
        staged_artifact_id: str | None,
        budget_closed: bool,
        failure_code: str,
    ) -> SingleCaseMatchNodeRunResult:
        dispatched = bool(tracker and tracker.dispatched)
        observed_response = response or self._observed_gateway_response(
            profile=profile,
            tracker=tracker,
            transaction_id=transaction_id,
        )
        if dispatched:
            try:
                runtime.execution_control.mark_dispatch_uncertain(intent=intent)
            except AgentServiceError:
                pass
            if observed_response is None:
                self._restore_unknown_hold(transaction_id, preview)
                reservation_status: Literal["committed", "released", "held"] = "held"
            else:
                if not budget_closed:
                    self._close_reservation(
                        preview,
                        intent,
                        transaction_id,
                        observed_response.actual_cost_yuan,
                    )
                reservation_status = "committed"
            try:
                self._record(
                    preview=preview,
                    intent=intent,
                    transaction_id=transaction_id,
                    status="transaction_uncertain",
                    failure_code=failure_code,
                )
            except Exception:
                pass
            return self._result(
                preview=preview,
                intent=intent,
                transaction_id=transaction_id,
                status="uncertain",
                eval_gate="not_evaluated",
                response=observed_response,
                reservation_status=reservation_status,
                failure_code=failure_code,
                source_snapshot=current_snapshot,
                checkpoint_after_artifact_id=staged_artifact_id,
                staged=staged_artifact_id is not None,
            )
        self._release_pre_dispatch_reservation(
            preview=preview,
            intent=intent,
            transaction_id=transaction_id,
            tracker=tracker,
        )
        try:
            self._record(
                preview=preview,
                intent=intent,
                transaction_id=transaction_id,
                status="transaction_failed",
                failure_code=failure_code,
            )
        except Exception:
            pass
        return self._result(
            preview=preview,
            intent=intent,
            transaction_id=transaction_id,
            status="failed_before_dispatch",
            eval_gate="not_evaluated",
            reservation_status="released",
            failure_code=failure_code,
            source_snapshot=current_snapshot,
        )

    def _record_dispatch_boundary(
        self,
        *,
        preview: SingleCaseMatchNodeExecutionPreview,
        intent: NodeExecutionIntentRecord,
        transaction_id: str,
        status: Literal["budget_reserved", "dispatch_started"],
    ) -> None:
        if status == "budget_reserved":
            self.eval_ledger.record_budget_reservation_event(
                account_id=self.budget_account_id,
                reservation_id=transaction_id,
                status="reserved",
                reserved_yuan=preview.worst_case_reservation_yuan,
                provenance=SINGLE_CASE_MATCH_NODE_TRANSACTION_VERSION,
            )
            self._record(
                preview=preview,
                intent=intent,
                transaction_id=transaction_id,
                status="budget_reserved",
                worst_case_cost_yuan=preview.worst_case_reservation_yuan,
            )
        else:
            self._record(
                preview=preview,
                intent=intent,
                transaction_id=transaction_id,
                status="dispatch_started",
            )

    def _close_reservation(
        self,
        preview: SingleCaseMatchNodeExecutionPreview,
        intent: NodeExecutionIntentRecord,
        transaction_id: str,
        actual_cost_yuan: float,
    ) -> None:
        self.eval_ledger.record_budget_reservation_event(
            account_id=self.budget_account_id,
            reservation_id=transaction_id,
            status="committed",
            reserved_yuan=preview.worst_case_reservation_yuan,
            provenance=SINGLE_CASE_MATCH_NODE_TRANSACTION_VERSION,
        )
        self._record(
            preview=preview,
            intent=intent,
            transaction_id=transaction_id,
            status="budget_committed",
            actual_cost_yuan=actual_cost_yuan,
        )

    def _release_pre_dispatch_reservation(
        self,
        *,
        preview: SingleCaseMatchNodeExecutionPreview,
        intent: NodeExecutionIntentRecord,
        transaction_id: str,
        tracker: _MatchNodeDispatchTrackingAdapter | None,
    ) -> None:
        self.budget_manager.release(transaction_id)
        if tracker is None or not tracker.reservation_boundary_started:
            return
        self.eval_ledger.record_budget_reservation_event(
            account_id=self.budget_account_id,
            reservation_id=transaction_id,
            status="released",
            reserved_yuan=preview.worst_case_reservation_yuan,
            provenance=SINGLE_CASE_MATCH_NODE_TRANSACTION_VERSION,
        )
        self._record(
            preview=preview,
            intent=intent,
            transaction_id=transaction_id,
            status="budget_released",
            worst_case_cost_yuan=preview.worst_case_reservation_yuan,
        )

    @staticmethod
    def _observed_gateway_response(
        *,
        profile: BailianCertificationProfile,
        tracker: _MatchNodeDispatchTrackingAdapter | None,
        transaction_id: str,
    ) -> GatewayResponse | None:
        if tracker is None or tracker.provider_response is None:
            return None
        provider_response = tracker.provider_response
        actual_cost = round(
            provider_response.usage.input_tokens
            * profile.input_price_yuan_per_1k_tokens
            / 1000
            + provider_response.usage.output_tokens
            * profile.output_price_yuan_per_1k_tokens
            / 1000,
            6,
        )
        return GatewayResponse(
            call_id=transaction_id,
            provider_request_id=provider_response.provider_request_id,
            model_snapshot=provider_response.model_snapshot,
            output_text=provider_response.output_text,
            input_tokens=provider_response.usage.input_tokens,
            output_tokens=provider_response.usage.output_tokens,
            actual_cost_yuan=actual_cost,
        )

    def _restore_unknown_hold(
        self,
        transaction_id: str,
        preview: SingleCaseMatchNodeExecutionPreview,
    ) -> None:
        try:
            self.budget_manager.reserve(
                call_id=f"unknown-hold:{transaction_id}",
                account_ids=[self.budget_account_id],
                execution_kind=ModelExecutionKind.MODEL_EVAL,
                worst_case_cost_yuan=preview.worst_case_reservation_yuan,
            )
        except AgentServiceError as exc:
            if exc.code != "duplicate_model_call":
                raise

    def _record(
        self,
        *,
        preview: SingleCaseMatchNodeExecutionPreview,
        intent: NodeExecutionIntentRecord,
        transaction_id: str,
        status: str,
        **updates: object,
    ) -> None:
        event = NodeTransactionEvent(
            transaction_id=transaction_id,
            intent_id=intent.intent_id,
            status=status,  # type: ignore[arg-type]
            recorded_at=datetime.now(timezone.utc),
            **updates,
        )
        self.eval_ledger.record_node_transaction_event(
            account_id=self.ledger_account_id,
            provider_binding_sha256=preview.provider_binding_sha256,
            wave_version=SINGLE_CASE_MATCH_NODE_EXECUTION_VERSION,
            plan_sha256=preview.plan_sha256,
            tool=preview.tool,
            case_id=preview.case_id,
            run_id=preview.run_id,
            transaction_id=transaction_id,
            transaction_event_id=status,
            transaction_status=status,
            transaction_json=event.model_dump_json(),
        )

    def _result(
        self,
        *,
        preview: SingleCaseMatchNodeExecutionPreview,
        intent: NodeExecutionIntentRecord,
        transaction_id: str,
        status: Literal["completed", "failed_before_dispatch", "uncertain"],
        eval_gate: Literal["pass", "fail", "not_evaluated"],
        reservation_status: Literal["committed", "released", "held"],
        source_snapshot: SingleCaseExecutorSnapshot,
        case_result: MatchRequirementsCaseResult | None = None,
        response: GatewayResponse | None = None,
        failure_code: str | None = None,
        checkpoint_after_artifact_id: str | None = None,
        staged: bool = False,
        checkpoint_committed: bool = False,
    ) -> SingleCaseMatchNodeRunResult:
        return SingleCaseMatchNodeRunResult(
            status=status,
            eval_gate=eval_gate,
            completed_at=datetime.now(timezone.utc),
            run_id=preview.run_id,
            calibration_case_id=preview.calibration_case_id,
            intent_id=intent.intent_id,
            transaction_id=transaction_id,
            execution_plan_sha256=preview.execution_plan_sha256,
            payload_sha256=preview.payload_sha256,
            trusted_projection_sha256=preview.trusted_projection_sha256,
            source_checkpoint_artifact_id=preview.source_checkpoint_artifact_id,
            checkpoint_after_artifact_id=checkpoint_after_artifact_id,
            provider_request_id=(response.provider_request_id if response else None),
            model_snapshot=preview.model_snapshot,
            case_result=case_result,
            input_tokens=(response.input_tokens if response else None),
            output_tokens=(response.output_tokens if response else None),
            actual_cost_yuan=(response.actual_cost_yuan if response else None),
            worst_case_reservation_yuan=preview.worst_case_reservation_yuan,
            reservation_status=reservation_status,
            failure_code=failure_code,
            provider_dispatch_attempted=status != "failed_before_dispatch",
            provider_result_durably_staged=staged,
            formal_eval_checkpoint_committed=checkpoint_committed,
            completed_node_keys=source_snapshot.completed_node_keys,
            next_node_keys=source_snapshot.next_node_keys,
        )

    def _persist_result(
        self,
        preview: SingleCaseMatchNodeExecutionPreview,
        result: SingleCaseMatchNodeRunResult,
    ) -> None:
        self.eval_ledger.record_wave_result(
            account_id=self.ledger_account_id,
            provider_binding_sha256=preview.provider_binding_sha256,
            wave_version=SINGLE_CASE_MATCH_NODE_EXECUTION_VERSION,
            plan_sha256=preview.plan_sha256,
            tool=preview.tool,
            run_id=f"{preview.run_id}-node-3-result",
            result_json=result.model_dump_json(),
        )


class _MatchNodeDispatchTrackingAdapter(ProviderAdapter):
    def __init__(
        self,
        *,
        underlying: BailianProviderAdapter,
        on_dispatch: Callable[
            [Literal["budget_reserved", "dispatch_started"]],
            None,
        ],
    ) -> None:
        super().__init__(
            provider_id=underlying.provider_id,
            endpoint=underlying.endpoint,
            adapter_version=underlying.adapter_version,
        )
        self.underlying = underlying
        self.on_dispatch = on_dispatch
        self.dispatched = False
        self.reservation_boundary_started = False
        self.provider_response: ProviderResponse | None = None

    def _invoke_approved(
        self,
        request: ApprovedProviderRequest,
    ) -> ProviderResponse:
        self.reservation_boundary_started = True
        self.on_dispatch("budget_reserved")
        self.on_dispatch("dispatch_started")
        self.dispatched = True
        response = self.underlying.invoke(request)
        self.provider_response = response
        return response


def _scope_limitations(claim: str) -> list[str]:
    lowered = claim.casefold()
    markers = (
        ("basic", ("基础", "basic")),
        ("course", ("课程", "course")),
        ("practice", ("练习", "practice")),
        ("assisted", ("协助", "assisted")),
        ("limited", ("有限", "limited")),
    )
    return [
        marker
        for marker, tokens in markers
        if any(token in lowered for token in tokens)
    ]


def _sha256_json(value: object) -> str:
    return hashlib.sha256(
        json.dumps(
            value,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()

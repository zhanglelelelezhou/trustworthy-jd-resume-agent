from __future__ import annotations

import hashlib
import json
import threading
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Literal

from pydantic import Field

from .bailian_provider import BailianCertificationProfile, BailianProviderAdapter
from .credential_store import CredentialVault
from .domain import BusinessStage, StrictModel
from .errors import AgentServiceError
from .eval_ledger import EvalLedgerProtocol
from .eval_state_artifact import SyntheticStateObject
from .execution_control import NodeExecutionIntentRecord, NodeExecutionTokenPreview
from .extract_requirements_eval import EvalProviderSnapshot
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
    RESUME_EVIDENCE_EVAL_POLICY_VERSION,
    RESUME_EVIDENCE_EVAL_TOOL,
    RESUME_EVIDENCE_MAX_OUTPUT_TOKENS,
    RESUME_EVIDENCE_OUTPUT_CONTRACT,
    RESUME_EVIDENCE_PROMPT_VERSION,
    ResumeEvidenceCaseResult,
    SyntheticResumeEvidenceCase,
    evaluate_resume_evidence_output,
    resume_evidence_case_for_scenario,
)
from .security_events import InMemorySecurityEventLedger
from .single_case_checkpoint_handoff import (
    SINGLE_CASE_LIVE_EXECUTION_CONTROL_TOOL,
    SingleCaseCheckpointHandoffService,
    live_run_id_for_source_transaction,
)
from .single_case_execution_bootstrap import (
    SINGLE_CASE_LIVE_LEDGER_ACCOUNT_ID,
    SINGLE_CASE_LIVE_WAVE_VERSION,
    SingleCaseExecutionBootstrapPreview,
)
from .single_case_executor import (
    SingleCaseExecutorSnapshot,
    SingleCaseNodeCommitAuthorization,
)
from .single_case_six_step_preflight import SELECTED_CASE_ID
from .single_node_canary_execution import SingleNodeCanaryRunResult


SINGLE_CASE_NEXT_NODE_PREVIEW_VERSION = (
    "single-case-next-node-execution-preview-v1"
)
SINGLE_CASE_NEXT_NODE_EXECUTION_VERSION = "single-case-next-node-live-v1"
SINGLE_CASE_NEXT_NODE_TRANSACTION_VERSION = (
    "single-case-next-node-transaction-v1"
)
SINGLE_CASE_NEXT_NODE_SESSION_ID = "m4-5m-single-case-next-node"


class SingleCaseNextNodePreflightCheck(StrictModel):
    check_id: str = Field(min_length=1)
    status: Literal["pass"] = "pass"


class SingleCaseNextNodeExecutionPreview(StrictModel):
    preview_version: Literal[SINGLE_CASE_NEXT_NODE_PREVIEW_VERSION] = (
        SINGLE_CASE_NEXT_NODE_PREVIEW_VERSION
    )
    execution_version: Literal[SINGLE_CASE_NEXT_NODE_EXECUTION_VERSION] = (
        SINGLE_CASE_NEXT_NODE_EXECUTION_VERSION
    )
    execution_confirmation: NodeExecutionTokenPreview
    execution_plan_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    run_id: str = Field(min_length=1, max_length=200)
    case_id: Literal[SELECTED_CASE_ID] = SELECTED_CASE_ID
    calibration_case_id: str = Field(min_length=1, max_length=200)
    source_checkpoint_artifact_id: str = Field(min_length=36, max_length=36)
    source_checkpoint_state_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    source_checkpoint_envelope_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    node_key: Literal["extract_evidence"] = "extract_evidence"
    node_order: Literal[2] = 2
    tool: Literal["extract_resume_evidence"] = RESUME_EVIDENCE_EVAL_TOOL
    prompt_contract_version: Literal[RESUME_EVIDENCE_PROMPT_VERSION] = (
        RESUME_EVIDENCE_PROMPT_VERSION
    )
    eval_policy_version: Literal[RESUME_EVIDENCE_EVAL_POLICY_VERSION] = (
        RESUME_EVIDENCE_EVAL_POLICY_VERSION
    )
    materialized_resume_text: str = Field(min_length=1)
    materialized_output_contract: str = Field(min_length=1)
    materialized_payload: str = Field(min_length=1)
    payload_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    output_contract_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    payload_utf8_bytes: int = Field(gt=0)
    estimated_input_tokens: int = Field(gt=0)
    budgeted_input_tokens: int = Field(gt=0)
    maximum_output_tokens: Literal[1024] = RESUME_EVIDENCE_MAX_OUTPUT_TOKENS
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
    check_count: Literal[24] = 24
    passed_check_count: Literal[24] = 24
    checks: list[SingleCaseNextNodePreflightCheck] = Field(
        min_length=24,
        max_length=24,
    )
    exact_checkpoint_bound: Literal[True] = True
    exact_payload_matches_six_step_preflight: Literal[True] = True
    one_billable_call_maximum: Literal[True] = True
    semantic_eval_required_before_checkpoint_commit: Literal[True] = True
    encrypted_result_staging_required: Literal[True] = True
    next_graph_node_execution_forbidden: Literal[True] = True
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


class RunSingleCaseNextNodeRequest(StrictModel):
    execution_token: str = Field(pattern=r"^[0-9a-f]{64}$")
    execution_plan_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    run_id: str = Field(min_length=1, max_length=200)
    case_id: Literal[SELECTED_CASE_ID] = SELECTED_CASE_ID
    calibration_case_id: str = Field(min_length=1, max_length=200)
    source_checkpoint_artifact_id: str = Field(min_length=36, max_length=36)
    source_checkpoint_state_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    source_checkpoint_envelope_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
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
    confirm_exact_visible_synthetic_payload: Literal[True]
    confirm_single_billable_model_call: Literal[True]
    confirm_cost_ceiling: Literal[True]
    confirm_semantic_eval_before_commit: Literal[True]
    confirm_no_automatic_retry_or_next_node: Literal[True]


class SingleCaseNextNodeRunResult(StrictModel):
    execution_version: Literal[SINGLE_CASE_NEXT_NODE_EXECUTION_VERSION] = (
        SINGLE_CASE_NEXT_NODE_EXECUTION_VERSION
    )
    transaction_version: Literal[SINGLE_CASE_NEXT_NODE_TRANSACTION_VERSION] = (
        SINGLE_CASE_NEXT_NODE_TRANSACTION_VERSION
    )
    status: Literal["completed", "failed_before_dispatch", "uncertain"]
    eval_gate: Literal["pass", "fail", "not_evaluated"]
    completed_at: datetime
    run_id: str = Field(min_length=1, max_length=200)
    case_id: Literal[SELECTED_CASE_ID] = SELECTED_CASE_ID
    calibration_case_id: str = Field(min_length=1, max_length=200)
    node_key: Literal["extract_evidence"] = "extract_evidence"
    node_order: Literal[2] = 2
    tool: Literal["extract_resume_evidence"] = RESUME_EVIDENCE_EVAL_TOOL
    intent_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    transaction_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    execution_plan_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    payload_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    source_checkpoint_artifact_id: str = Field(min_length=36, max_length=36)
    checkpoint_after_artifact_id: str | None = Field(
        default=None,
        min_length=36,
        max_length=36,
    )
    provider_request_id: str | None = None
    model_snapshot: str = Field(min_length=1)
    case_result: ResumeEvidenceCaseResult | None = None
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
class _PreparedNextNodeExecution:
    preview: SingleCaseNextNodeExecutionPreview
    gateway_request: GatewayCallRequest
    calibration_case: SyntheticResumeEvidenceCase
    provider_snapshot: EvalProviderSnapshot
    source_snapshot: SingleCaseExecutorSnapshot
    runtime: SingleCaseCheckpointHandoffService


class SingleCaseNextNodeExecutionService:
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
        self._prepared: dict[str, _PreparedNextNodeExecution] = {}
        self._last_result: SingleCaseNextNodeRunResult | None = None
        self._lock = threading.RLock()

    def invalidate(self) -> None:
        with self._lock:
            self._prepared.clear()
            self._last_result = None

    def last_result(self) -> SingleCaseNextNodeRunResult | None:
        with self._lock:
            return self._last_result.model_copy(deep=True) if self._last_result else None

    def restore_last_result(
        self,
        *,
        provider_binding_sha256: str,
        plan_sha256: str,
    ) -> SingleCaseNextNodeRunResult | None:
        with self._lock:
            if self._last_result is not None:
                return self._last_result.model_copy(deep=True)
        raw = self.eval_ledger.load_last_wave_result(
            account_id=self.ledger_account_id,
            provider_binding_sha256=provider_binding_sha256,
            wave_version=SINGLE_CASE_NEXT_NODE_EXECUTION_VERSION,
            plan_sha256=plan_sha256,
            tool=RESUME_EVIDENCE_EVAL_TOOL,
        )
        if raw is None:
            return None
        try:
            result = SingleCaseNextNodeRunResult.model_validate_json(raw)
        except ValueError as exc:
            raise AgentServiceError(
                "single_case_next_node_result_invalid",
                "持久账本中的第 2 节点结果不符合当前合同。",
                409,
            ) from exc
        with self._lock:
            self._last_result = result.model_copy(deep=True)
        return result

    def prepare(
        self,
        *,
        source_result: SingleNodeCanaryRunResult,
        bootstrap: SingleCaseExecutionBootstrapPreview,
        runtime: SingleCaseCheckpointHandoffService,
    ) -> SingleCaseNextNodeExecutionPreview:
        if not self.eval_ledger.persistent or not self.eval_ledger.verify_integrity():
            raise AgentServiceError(
                "single_case_next_node_ledger_unavailable",
                "第 2 节点真实执行需要完整性通过的持久账本。",
                409,
            )
        if self.restore_last_result(
            provider_binding_sha256=bootstrap.provider_binding_sha256,
            plan_sha256=bootstrap.plan_sha256,
        ) is not None:
            raise AgentServiceError(
                "single_case_next_node_result_already_exists",
                "第 2 节点已经存在终态结果，不能再次调用。",
                409,
            )
        run_id = live_run_id_for_source_transaction(source_result.transaction_id)
        source_snapshot = runtime.executor.recover(
            run_id=run_id,
            case_id=SELECTED_CASE_ID,
        )
        if (
            source_snapshot.completed_node_keys != ["extract_requirements"]
            or source_snapshot.next_node_keys != ["extract_evidence"]
        ):
            raise AgentServiceError(
                "single_case_next_node_checkpoint_not_at_node_two",
                "正式检查点没有停在唯一的第 2 节点前。",
                409,
            )
        snapshot = self.snapshot_resolver()
        provider_binding = self.provider_binding_resolver()
        if provider_binding != bootstrap.provider_binding_sha256:
            raise AgentServiceError(
                "single_case_next_node_provider_binding_changed",
                "当前 Provider 与正式检查点绑定不一致。",
                409,
            )
        calibration_case = self._calibration_case()
        gateway_request = self._gateway_request(
            snapshot=snapshot,
            case=calibration_case,
            call_id="m4-5m-read-only-preflight",
        )
        consent = self.consent_registry.get(snapshot.consent_id)
        inspected = inspect_outbound_request_read_only(
            request=gateway_request,
            policy=snapshot.profile.gateway_policy(),
            consent=consent,
            current_state_version=snapshot.configuration_version,
        )
        if (
            inspected.payload_sha256 != bootstrap.next_request.payload_sha256
            or inspected.materialized_payload
            != bootstrap.next_request.materialized_payload
            or inspected.maximum_output_tokens
            != bootstrap.next_request.maximum_output_tokens
            or inspected.worst_case_cost_yuan
            != bootstrap.next_node_worst_case_cost_yuan
        ):
            raise AgentServiceError(
                "single_case_next_node_payload_changed",
                "第 2 节点即时载荷与已认证六步预检不一致。",
                409,
            )
        budget = self.budget_manager.snapshot(self.budget_account_id)
        remaining = max(
            0.0,
            budget.hard_limit_yuan - budget.spent_yuan - budget.reserved_yuan,
        )
        if inspected.worst_case_cost_yuan > remaining + 1e-9:
            raise AgentServiceError(
                "model_budget_exceeded",
                "第 2 节点费用上限超过当前 Eval 剩余预算。",
                409,
            )
        confirmation = runtime.execution_control.prepare_token(
            snapshot=source_snapshot
        )
        output_contract_sha256 = hashlib.sha256(
            RESUME_EVIDENCE_OUTPUT_CONTRACT.encode("utf-8")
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
            "run_id": run_id,
            "worst_case_reservation_yuan": inspected.worst_case_cost_yuan,
        }
        execution_plan_sha256 = _sha256_json(binding)
        check_ids = [
            "formal_checkpoint_recovered",
            "formal_checkpoint_aead_authenticated",
            "formal_checkpoint_at_unique_node_two",
            "source_canary_transaction_bound",
            "target_scenario_bound",
            "resume_calibration_case_mapped",
            "resume_text_exact_match",
            "job_description_excluded",
            "chat_history_excluded",
            "locked_set_excluded",
            "output_contract_version_bound",
            "prompt_payload_exactly_serialized",
            "payload_hash_matches_six_step_preflight",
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
            "prepare_has_zero_external_side_effects",
        ]
        preview = SingleCaseNextNodeExecutionPreview(
            execution_confirmation=confirmation,
            execution_plan_sha256=execution_plan_sha256,
            run_id=run_id,
            calibration_case_id=calibration_case.case_id,
            source_checkpoint_artifact_id=source_snapshot.checkpoint.artifact_id,
            source_checkpoint_state_sha256=source_snapshot.checkpoint.state_sha256,
            source_checkpoint_envelope_sha256=(
                source_snapshot.checkpoint.artifact_envelope_sha256
            ),
            materialized_resume_text=calibration_case.resume_text,
            materialized_output_contract=RESUME_EVIDENCE_OUTPUT_CONTRACT,
            materialized_payload=inspected.materialized_payload,
            payload_sha256=inspected.payload_sha256,
            output_contract_sha256=output_contract_sha256,
            payload_utf8_bytes=inspected.payload_utf8_bytes,
            estimated_input_tokens=inspected.estimated_input_tokens,
            budgeted_input_tokens=inspected.budgeted_input_tokens,
            plan_sha256=bootstrap.plan_sha256,
            execution_envelope_sha256=bootstrap.execution_envelope_sha256,
            component_manifest_sha256=bootstrap.component_manifest_sha256,
            provider_binding_sha256=bootstrap.provider_binding_sha256,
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
            checks=[SingleCaseNextNodePreflightCheck(check_id=item) for item in check_ids],
        )
        actual_request = gateway_request.model_copy(
            update={"call_id": "pending-intent"}
        )
        with self._lock:
            self._prepared[confirmation.execution_token] = _PreparedNextNodeExecution(
                preview=preview,
                gateway_request=actual_request,
                calibration_case=calibration_case,
                provider_snapshot=snapshot,
                source_snapshot=source_snapshot,
                runtime=runtime,
            )
        return preview.model_copy(deep=True)

    def run(
        self,
        request: RunSingleCaseNextNodeRequest,
    ) -> SingleCaseNextNodeRunResult:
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
            f"{SINGLE_CASE_NEXT_NODE_TRANSACTION_VERSION}:{intent.intent_id}".encode(
                "utf-8"
            )
        ).hexdigest()
        profile = prepared.provider_snapshot.profile
        adapter: BailianProviderAdapter | None = None
        tracker: _NextNodeDispatchTrackingAdapter | None = None
        response = None
        case_result: ResumeEvidenceCaseResult | None = None
        staged_artifact_id: str | None = None
        budget_closed = False
        try:
            adapter = self.adapter_factory(profile, self.credential_vault)
            tracker = _NextNodeDispatchTrackingAdapter(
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
            case_result = evaluate_resume_evidence_output(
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
                    failure_code="resume_evidence_eval_gate_failed",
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
                    failure_code="resume_evidence_eval_gate_failed",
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
                    failure_code="resume_evidence_eval_gate_failed",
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
                        object_id=f"live-output:extract_evidence:{transaction_id[:24]}",
                        object_type="accepted_resume_evidence_provider_output",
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
            dispatched = bool(tracker and tracker.dispatched)
            observed_response = response or self._observed_gateway_response(
                profile=profile,
                tracker=tracker,
                transaction_id=transaction_id,
            )
            if dispatched:
                try:
                    prepared.runtime.execution_control.mark_dispatch_uncertain(
                        intent=intent
                    )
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
                        budget_closed = True
                    reservation_status = "committed"
                try:
                    self._record(
                        preview=preview,
                        intent=intent,
                        transaction_id=transaction_id,
                        status="transaction_uncertain",
                        failure_code=exc.code,
                    )
                except Exception:
                    pass
                result = self._result(
                    preview=preview,
                    intent=intent,
                    transaction_id=transaction_id,
                    status="uncertain",
                    eval_gate="not_evaluated",
                    case_result=case_result,
                    response=observed_response,
                    reservation_status=reservation_status,
                    failure_code=exc.code,
                    source_snapshot=current_snapshot,
                    checkpoint_after_artifact_id=staged_artifact_id,
                    staged=staged_artifact_id is not None,
                )
            else:
                self._release_pre_dispatch_reservation(
                    preview=preview,
                    intent=intent,
                    transaction_id=transaction_id,
                    tracker=tracker,
                )
                self._record(
                    preview=preview,
                    intent=intent,
                    transaction_id=transaction_id,
                    status="transaction_failed",
                    failure_code=exc.code,
                )
                result = self._result(
                    preview=preview,
                    intent=intent,
                    transaction_id=transaction_id,
                    status="failed_before_dispatch",
                    eval_gate="not_evaluated",
                    reservation_status="released",
                    failure_code=exc.code,
                    source_snapshot=current_snapshot,
                )
        except Exception:
            dispatched = bool(tracker and tracker.dispatched)
            failure_code = "single_case_next_node_internal_error"
            observed_response = response or self._observed_gateway_response(
                profile=profile,
                tracker=tracker,
                transaction_id=transaction_id,
            )
            if dispatched:
                try:
                    prepared.runtime.execution_control.mark_dispatch_uncertain(
                        intent=intent
                    )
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
                        budget_closed = True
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
                result = self._result(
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
            else:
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
                result = self._result(
                    preview=preview,
                    intent=intent,
                    transaction_id=transaction_id,
                    status="failed_before_dispatch",
                    eval_gate="not_evaluated",
                    reservation_status="released",
                    failure_code=failure_code,
                    source_snapshot=current_snapshot,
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

    def _consume(
        self,
        request: RunSingleCaseNextNodeRequest,
    ) -> _PreparedNextNodeExecution:
        with self._lock:
            prepared = self._prepared.pop(request.execution_token, None)
        if prepared is None:
            raise AgentServiceError(
                "single_case_next_node_token_invalid_or_used",
                "第 2 节点执行令牌不存在或已经使用。",
                409,
            )
        preview = prepared.preview
        if preview.execution_confirmation.expires_at <= datetime.now(timezone.utc):
            raise AgentServiceError(
                "single_case_next_node_token_expired",
                "第 2 节点执行确认已过期，请重新生成。",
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
                "single_case_next_node_confirmation_changed",
                "最终确认与第 2 节点预检不一致，旧令牌已作废。",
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
                "single_case_next_node_confirmation_stale",
                "Provider、授权或正式检查点已经变化，旧确认已作废。",
                409,
            )
        return prepared

    def _gateway_request(
        self,
        *,
        snapshot: EvalProviderSnapshot,
        case: SyntheticResumeEvidenceCase,
        call_id: str,
    ) -> GatewayCallRequest:
        return GatewayCallRequest(
            call_id=call_id,
            session_id=SINGLE_CASE_NEXT_NODE_SESSION_ID,
            tool=RESUME_EVIDENCE_EVAL_TOOL,
            stage=BusinessStage.EVIDENCE,
            input_state_version=snapshot.configuration_version,
            provider_id=snapshot.profile.provider_id,
            endpoint=snapshot.profile.endpoint,
            model_snapshot=snapshot.profile.model_snapshot,
            purpose="model_eval_runner",
            fields=[
                OutboundField(
                    name="resume_text",
                    value=case.resume_text,
                    data_class=PrivacyDataClass.JOB_SENSITIVE,
                    source_refs=[
                        f"synthetic-eval:{case.case_id}",
                        f"scenario:{SELECTED_CASE_ID}",
                    ],
                )
            ],
            output_contract=RESUME_EVIDENCE_OUTPUT_CONTRACT,
            max_output_tokens=RESUME_EVIDENCE_MAX_OUTPUT_TOKENS,
            consent_id=snapshot.consent_id,
            execution_kind=ModelExecutionKind.MODEL_EVAL,
            budget_account_ids=[self.budget_account_id],
            synthetic_material=True,
        )

    @staticmethod
    def _calibration_case() -> SyntheticResumeEvidenceCase:
        return resume_evidence_case_for_scenario(SELECTED_CASE_ID)

    @staticmethod
    def _authorization(
        *,
        preview: SingleCaseNextNodeExecutionPreview,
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

    def _record_dispatch_boundary(
        self,
        *,
        preview: SingleCaseNextNodeExecutionPreview,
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
                provenance=SINGLE_CASE_NEXT_NODE_TRANSACTION_VERSION,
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
        preview: SingleCaseNextNodeExecutionPreview,
        intent: NodeExecutionIntentRecord,
        transaction_id: str,
        actual_cost_yuan: float,
    ) -> None:
        self.eval_ledger.record_budget_reservation_event(
            account_id=self.budget_account_id,
            reservation_id=transaction_id,
            status="committed",
            reserved_yuan=preview.worst_case_reservation_yuan,
            provenance=SINGLE_CASE_NEXT_NODE_TRANSACTION_VERSION,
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
        preview: SingleCaseNextNodeExecutionPreview,
        intent: NodeExecutionIntentRecord,
        transaction_id: str,
        tracker: _NextNodeDispatchTrackingAdapter | None,
    ) -> None:
        self.budget_manager.release(transaction_id)
        if tracker is None or not tracker.reservation_boundary_started:
            return
        self.eval_ledger.record_budget_reservation_event(
            account_id=self.budget_account_id,
            reservation_id=transaction_id,
            status="released",
            reserved_yuan=preview.worst_case_reservation_yuan,
            provenance=SINGLE_CASE_NEXT_NODE_TRANSACTION_VERSION,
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
        tracker: _NextNodeDispatchTrackingAdapter | None,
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
        preview: SingleCaseNextNodeExecutionPreview,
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
        preview: SingleCaseNextNodeExecutionPreview,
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
            wave_version=SINGLE_CASE_NEXT_NODE_EXECUTION_VERSION,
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
        preview: SingleCaseNextNodeExecutionPreview,
        intent: NodeExecutionIntentRecord,
        transaction_id: str,
        status: Literal["completed", "failed_before_dispatch", "uncertain"],
        eval_gate: Literal["pass", "fail", "not_evaluated"],
        reservation_status: Literal["committed", "released", "held"],
        source_snapshot: SingleCaseExecutorSnapshot,
        case_result: ResumeEvidenceCaseResult | None = None,
        response=None,  # type: ignore[no-untyped-def]
        failure_code: str | None = None,
        checkpoint_after_artifact_id: str | None = None,
        staged: bool = False,
        checkpoint_committed: bool = False,
    ) -> SingleCaseNextNodeRunResult:
        return SingleCaseNextNodeRunResult(
            status=status,
            eval_gate=eval_gate,
            completed_at=datetime.now(timezone.utc),
            run_id=preview.run_id,
            calibration_case_id=preview.calibration_case_id,
            intent_id=intent.intent_id,
            transaction_id=transaction_id,
            execution_plan_sha256=preview.execution_plan_sha256,
            payload_sha256=preview.payload_sha256,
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
        preview: SingleCaseNextNodeExecutionPreview,
        result: SingleCaseNextNodeRunResult,
    ) -> None:
        self.eval_ledger.record_wave_result(
            account_id=self.ledger_account_id,
            provider_binding_sha256=preview.provider_binding_sha256,
            wave_version=SINGLE_CASE_NEXT_NODE_EXECUTION_VERSION,
            plan_sha256=preview.plan_sha256,
            tool=preview.tool,
            run_id=f"{preview.run_id}-node-2-result",
            result_json=result.model_dump_json(),
        )


class _NextNodeDispatchTrackingAdapter(ProviderAdapter):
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


def _sha256_json(value: object) -> str:
    return hashlib.sha256(
        json.dumps(
            value,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()

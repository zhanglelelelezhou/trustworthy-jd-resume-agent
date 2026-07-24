from __future__ import annotations

import hashlib
import json
import secrets
import threading
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Callable, Literal

from pydantic import Field

from .bailian_provider import BailianCertificationProfile, BailianProviderAdapter
from .credential_store import CredentialVault
from .domain import BusinessStage, StrictModel
from .errors import AgentServiceError
from .eval_ledger import EvalLedgerProtocol
from .eval_state_artifact import (
    EncryptedEvalStateArtifactStore,
    EvalStateArtifactBinding,
    SyntheticEvalNodeState,
    SyntheticStateObject,
)
from .extract_requirements_eval import (
    EXTRACT_REQUIREMENTS_EVAL_TOOL,
    EXTRACT_REQUIREMENTS_OUTPUT_CONTRACT,
    EvalProviderSnapshot,
    ExtractRequirementsCaseResult,
    build_extract_requirements_calibration_cases,
    evaluate_extract_requirements_output,
)
from .privacy_gateway import (
    BudgetManager,
    ConsentRegistry,
    GatewayCallRequest,
    InMemoryOutboundAuditLedger,
    LocalIdentityVault,
    ModelExecutionKind,
    OutboundField,
    OutboundPrivacyGateway,
    PrivacyDataClass,
)
from .provider import ApprovedProviderRequest, ProviderAdapter, ProviderResponse
from .security_events import InMemorySecurityEventLedger
from .single_node_canary import (
    SINGLE_NODE_CANARY_PREVIEW_VERSION,
    SingleNodeCanaryPreview,
    build_single_node_canary_preview,
)
from .six_step_execution import SyntheticSixStepExecutionEnvelopePreview


SINGLE_NODE_CANARY_EXECUTION_PREVIEW_VERSION = (
    "single-node-canary-execution-preview-v1"
)
SINGLE_NODE_CANARY_EXECUTION_VERSION = "single-node-canary-live-v1"
SINGLE_NODE_CANARY_TRANSACTION_VERSION = (
    "single-node-canary-transaction-v1"
)
SINGLE_NODE_CANARY_EXECUTION_TTL_SECONDS = 600
SINGLE_NODE_CANARY_EXECUTION_RUN_ID = "m4-5i-single-node-canary-v1"
SINGLE_NODE_CANARY_SESSION_ID = "m4-5i-single-node-canary"


class SingleNodeCanaryExecutionPreview(StrictModel):
    preview_version: Literal[
        SINGLE_NODE_CANARY_EXECUTION_PREVIEW_VERSION
    ] = SINGLE_NODE_CANARY_EXECUTION_PREVIEW_VERSION
    execution_version: Literal[SINGLE_NODE_CANARY_EXECUTION_VERSION] = (
        SINGLE_NODE_CANARY_EXECUTION_VERSION
    )
    execution_token: str = Field(pattern=r"^[0-9a-f]{64}$")
    execution_token_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    execution_plan_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    token_ttl_seconds: Literal[600] = (
        SINGLE_NODE_CANARY_EXECUTION_TTL_SECONDS
    )
    expires_at: datetime
    read_only_preview_version: Literal[SINGLE_NODE_CANARY_PREVIEW_VERSION] = (
        SINGLE_NODE_CANARY_PREVIEW_VERSION
    )
    node_key: Literal["extract_requirements"] = "extract_requirements"
    node_order: Literal[1] = 1
    tool: Literal["extract_job_requirements"] = (
        "extract_job_requirements"
    )
    synthetic_case_id: str = Field(min_length=1)
    payload_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    output_contract_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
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
    maximum_output_tokens: int = Field(gt=0)
    worst_case_reservation_yuan: float = Field(gt=0)
    eval_budget_spent_yuan: float = Field(ge=0)
    eval_budget_preexisting_reserved_yuan: float = Field(ge=0)
    eval_budget_remaining_yuan: float = Field(ge=0)
    exact_payload_matches_read_only_preview: Literal[True] = True
    persistent_intent_required_before_dispatch: Literal[True] = True
    encrypted_result_staging_required: Literal[True] = True
    token_single_use: Literal[True] = True
    raw_token_persisted: Literal[False] = False
    automatic_retry_enabled: Literal[False] = False
    real_material_included: Literal[False] = False
    locked_set_included: Literal[False] = False
    network_called: Literal[False] = False
    model_called: Literal[False] = False
    budget_reservation_created: Literal[False] = False
    execution_endpoint_available: Literal[True] = True


class RunSingleNodeCanaryRequest(StrictModel):
    execution_token: str = Field(pattern=r"^[0-9a-f]{64}$")
    execution_plan_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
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
    confirm_exact_visible_payload: Literal[True]
    confirm_single_billable_synthetic_call: Literal[True]
    confirm_cost_ceiling: Literal[True]
    confirm_no_real_material_or_locked_set: Literal[True]
    confirm_no_automatic_retry: Literal[True]


class SingleNodeCanaryIntentRecord(StrictModel):
    event_kind: Literal["single_node_canary_intent"] = (
        "single_node_canary_intent"
    )
    execution_version: Literal[SINGLE_NODE_CANARY_EXECUTION_VERSION] = (
        SINGLE_NODE_CANARY_EXECUTION_VERSION
    )
    intent_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    transaction_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    execution_token_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    execution_plan_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    payload_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    output_contract_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    plan_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    execution_envelope_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    component_manifest_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    provider_binding_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    consent_id: str = Field(min_length=1)
    configuration_version: int = Field(ge=1)
    synthetic_case_id: str = Field(min_length=1)
    node_key: Literal["extract_requirements"] = "extract_requirements"
    node_order: Literal[1] = 1
    tool: Literal["extract_job_requirements"] = (
        "extract_job_requirements"
    )
    worst_case_reservation_yuan: float = Field(gt=0)
    claimed_at: datetime
    raw_token_included: Literal[False] = False
    material_or_prompt_included: Literal[False] = False
    provider_request_dispatched: Literal[False] = False


CanaryTransactionStatus = Literal[
    "dispatch_started",
    "provider_result_staged",
    "transaction_committed",
    "transaction_rejected",
    "transaction_uncertain",
    "transaction_failed_before_dispatch",
]


class SingleNodeCanaryTransactionEvent(StrictModel):
    event_kind: Literal["single_node_canary_transaction"] = (
        "single_node_canary_transaction"
    )
    transaction_version: Literal[
        SINGLE_NODE_CANARY_TRANSACTION_VERSION
    ] = SINGLE_NODE_CANARY_TRANSACTION_VERSION
    transaction_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    intent_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    status: CanaryTransactionStatus
    recorded_at: datetime
    worst_case_reservation_yuan: float = Field(gt=0)
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    actual_cost_yuan: float | None = Field(default=None, ge=0)
    provider_request_id_sha256: str | None = Field(
        default=None,
        pattern=r"^[0-9a-f]{64}$",
    )
    artifact_id: str | None = Field(default=None, min_length=36, max_length=36)
    artifact_state_sha256: str | None = Field(
        default=None,
        pattern=r"^[0-9a-f]{64}$",
    )
    artifact_envelope_sha256: str | None = Field(
        default=None,
        pattern=r"^[0-9a-f]{64}$",
    )
    failure_code: str | None = Field(default=None, min_length=1)
    raw_provider_result_included: Literal[False] = False


class SingleNodeCanaryRunResult(StrictModel):
    execution_version: Literal[SINGLE_NODE_CANARY_EXECUTION_VERSION] = (
        SINGLE_NODE_CANARY_EXECUTION_VERSION
    )
    transaction_version: Literal[
        SINGLE_NODE_CANARY_TRANSACTION_VERSION
    ] = SINGLE_NODE_CANARY_TRANSACTION_VERSION
    status: Literal["completed", "failed_before_dispatch", "uncertain"]
    eval_gate: Literal["pass", "fail", "not_evaluated"]
    completed_at: datetime
    intent_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    transaction_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    execution_plan_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    payload_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    provider_request_id: str | None = None
    model_snapshot: str = Field(min_length=1)
    synthetic_case_id: str = Field(min_length=1)
    case_result: ExtractRequirementsCaseResult | None = None
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    actual_cost_yuan: float | None = Field(default=None, ge=0)
    worst_case_reservation_yuan: float = Field(gt=0)
    reservation_status: Literal["committed", "released", "held"]
    failure_code: str | None = None
    provider_dispatch_attempted: bool
    provider_result_durably_staged: bool
    encrypted_result_artifact_id: str | None = Field(
        default=None,
        min_length=36,
        max_length=36,
    )
    automatic_retry_count: Literal[0] = 0
    retry_permitted: Literal[False] = False
    real_material_included: Literal[False] = False
    locked_set_included: Literal[False] = False
    agent_state_committed: Literal[False] = False
    next_graph_node_executed: Literal[False] = False


@dataclass(frozen=True)
class _PreparedCanaryExecution:
    preview: SingleNodeCanaryExecutionPreview
    read_only_preview: SingleNodeCanaryPreview
    execution_preview: SyntheticSixStepExecutionEnvelopePreview


class SingleNodeCanaryExecutionService:
    def __init__(
        self,
        *,
        credential_vault: CredentialVault,
        consent_registry: ConsentRegistry,
        budget_manager: BudgetManager,
        budget_account_id: str,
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
        execution_preview_resolver: Callable[
            [], SyntheticSixStepExecutionEnvelopePreview
        ],
        eval_ledger: EvalLedgerProtocol,
        artifact_store: EncryptedEvalStateArtifactStore,
    ) -> None:
        self.credential_vault = credential_vault
        self.consent_registry = consent_registry
        self.budget_manager = budget_manager
        self.budget_account_id = budget_account_id
        self.audit_ledger = audit_ledger
        self.security_event_ledger = security_event_ledger
        self.identity_vault = identity_vault
        self.adapter_factory = adapter_factory
        self.snapshot_resolver = snapshot_resolver
        self.state_version_resolver = state_version_resolver
        self.provider_binding_resolver = provider_binding_resolver
        self.execution_preview_resolver = execution_preview_resolver
        self.eval_ledger = eval_ledger
        self.artifact_store = artifact_store
        self._prepared: dict[str, _PreparedCanaryExecution] = {}
        self._last_result: SingleNodeCanaryRunResult | None = None
        self._lock = threading.RLock()

    def invalidate(self) -> None:
        with self._lock:
            self._prepared.clear()
            self._last_result = None

    def last_result(self) -> SingleNodeCanaryRunResult | None:
        with self._lock:
            return (
                self._last_result.model_copy(deep=True)
                if self._last_result
                else None
            )

    def restore_last_result(
        self,
        *,
        provider_binding_sha256: str,
        plan_sha256: str,
    ) -> SingleNodeCanaryRunResult | None:
        with self._lock:
            if self._last_result is not None:
                return self._last_result.model_copy(deep=True)
        raw_result = self.eval_ledger.load_last_wave_result(
            account_id=self.budget_account_id,
            provider_binding_sha256=provider_binding_sha256,
            wave_version=SINGLE_NODE_CANARY_EXECUTION_VERSION,
            plan_sha256=plan_sha256,
            tool=EXTRACT_REQUIREMENTS_EVAL_TOOL,
        )
        if raw_result is None:
            return None
        try:
            restored = SingleNodeCanaryRunResult.model_validate_json(raw_result)
        except ValueError as exc:
            raise AgentServiceError(
                "single_node_canary_result_invalid",
                "持久账本中的金丝雀结果不符合当前合同。",
                409,
            ) from exc
        with self._lock:
            self._last_result = restored.model_copy(deep=True)
        return restored

    def prepare(self) -> SingleNodeCanaryExecutionPreview:
        if not self.eval_ledger.persistent or not self.eval_ledger.verify_integrity():
            raise AgentServiceError(
                "single_node_canary_ledger_unavailable",
                "真实金丝雀需要完整性通过的持久 Eval 账本。",
                409,
            )
        execution_preview, read_only = self._current_read_only_preview()
        self._assert_no_previous_attempt(read_only)
        token = secrets.token_hex(32)
        token_sha256 = hashlib.sha256(token.encode("ascii")).hexdigest()
        binding = self._execution_binding(read_only, token_sha256)
        execution_plan_sha256 = _sha256_json(binding)
        budget = self.budget_manager.snapshot(self.budget_account_id)
        remaining = max(
            0.0,
            budget.hard_limit_yuan - budget.spent_yuan - budget.reserved_yuan,
        )
        if read_only.worst_case_reservation_yuan > remaining + 1e-9:
            raise AgentServiceError(
                "model_budget_exceeded",
                "单节点金丝雀费用上限超过当前 Eval 剩余预算。",
                409,
            )
        preview = SingleNodeCanaryExecutionPreview(
            execution_token=token,
            execution_token_sha256=token_sha256,
            execution_plan_sha256=execution_plan_sha256,
            expires_at=datetime.now(timezone.utc)
            + timedelta(seconds=SINGLE_NODE_CANARY_EXECUTION_TTL_SECONDS),
            synthetic_case_id=read_only.synthetic_case_id,
            payload_sha256=read_only.payload_sha256,
            output_contract_sha256=read_only.output_contract_sha256,
            plan_sha256=read_only.plan_sha256,
            execution_envelope_sha256=(
                read_only.execution_envelope_sha256
            ),
            component_manifest_sha256=(
                read_only.component_manifest_sha256
            ),
            provider_binding_sha256=read_only.provider_binding_sha256,
            provider_id=read_only.provider_id,
            endpoint=read_only.endpoint,
            model_snapshot=read_only.model_snapshot,
            consent_id=read_only.consent_id,
            privacy_policy_version=read_only.privacy_policy_version,
            price_version=read_only.price_version,
            configuration_version=read_only.configuration_version,
            maximum_output_tokens=read_only.maximum_output_tokens,
            worst_case_reservation_yuan=(
                read_only.worst_case_reservation_yuan
            ),
            eval_budget_spent_yuan=budget.spent_yuan,
            eval_budget_preexisting_reserved_yuan=budget.reserved_yuan,
            eval_budget_remaining_yuan=remaining,
        )
        with self._lock:
            self._remove_expired()
            self._prepared[token] = _PreparedCanaryExecution(
                preview=preview,
                read_only_preview=read_only,
                execution_preview=execution_preview,
            )
        return preview.model_copy(deep=True)

    def run(
        self,
        request: RunSingleNodeCanaryRequest,
    ) -> SingleNodeCanaryRunResult:
        prepared = self._consume(request)
        read_only = prepared.read_only_preview
        intent = self._claim_intent(prepared)
        profile = BailianCertificationProfile(
            workspace_id=self.snapshot_resolver().profile.workspace_id
        )
        attempt_id = intent.intent_id
        case = next(
            case
            for case in build_extract_requirements_calibration_cases()
            if case.case_id == read_only.synthetic_case_id
        )
        adapter: BailianProviderAdapter | None = None
        tracker: _CanaryDispatchTrackingAdapter | None = None
        try:
            adapter = self.adapter_factory(profile, self.credential_vault)
            tracker = _CanaryDispatchTrackingAdapter(
                underlying=adapter,
                intent=intent,
                read_only=read_only,
                execution_preview=prepared.execution_preview,
                ledger=self.eval_ledger,
                artifact_store=self.artifact_store,
                budget_account_id=self.budget_account_id,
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
                self._gateway_request(read_only=read_only, call_id=attempt_id)
            )
            case_result = evaluate_extract_requirements_output(
                case=case,
                output_text=response.output_text,
                attempt_id=attempt_id,
                provider_request_id=response.provider_request_id,
                input_tokens=response.input_tokens,
                output_tokens=response.output_tokens,
                actual_cost_yuan=response.actual_cost_yuan,
            )
            final_status: CanaryTransactionStatus = (
                "transaction_committed"
                if case_result.passed
                else "transaction_rejected"
            )
            self._record_transaction(
                read_only=read_only,
                intent=intent,
                status=final_status,
                input_tokens=response.input_tokens,
                output_tokens=response.output_tokens,
                actual_cost_yuan=response.actual_cost_yuan,
                provider_request_id_sha256=hashlib.sha256(
                    response.provider_request_id.encode("utf-8")
                ).hexdigest(),
            )
            self.eval_ledger.record_budget_reservation_event(
                account_id=self.budget_account_id,
                reservation_id=intent.transaction_id,
                status="committed",
                reserved_yuan=read_only.worst_case_reservation_yuan,
                provenance=SINGLE_NODE_CANARY_TRANSACTION_VERSION,
            )
            result = SingleNodeCanaryRunResult(
                status="completed",
                eval_gate="pass" if case_result.passed else "fail",
                completed_at=datetime.now(timezone.utc),
                intent_id=intent.intent_id,
                transaction_id=intent.transaction_id,
                execution_plan_sha256=intent.execution_plan_sha256,
                payload_sha256=intent.payload_sha256,
                provider_request_id=response.provider_request_id,
                model_snapshot=response.model_snapshot,
                synthetic_case_id=read_only.synthetic_case_id,
                case_result=case_result,
                input_tokens=response.input_tokens,
                output_tokens=response.output_tokens,
                actual_cost_yuan=response.actual_cost_yuan,
                worst_case_reservation_yuan=(
                    read_only.worst_case_reservation_yuan
                ),
                reservation_status="committed",
                provider_dispatch_attempted=True,
                provider_result_durably_staged=True,
                encrypted_result_artifact_id=(
                    tracker.artifact_id if tracker else None
                ),
            )
        except AgentServiceError as exc:
            dispatched = bool(tracker and tracker.dispatched)
            staged = bool(tracker and tracker.staged)
            status: Literal["failed_before_dispatch", "uncertain"] = (
                "uncertain" if dispatched else "failed_before_dispatch"
            )
            if dispatched:
                self._record_transaction(
                    read_only=read_only,
                    intent=intent,
                    status="transaction_uncertain",
                    failure_code=exc.code,
                )
                self._restore_unknown_hold(intent, read_only)
            else:
                self._record_transaction(
                    read_only=read_only,
                    intent=intent,
                    status="transaction_failed_before_dispatch",
                    failure_code=exc.code,
                )
            result = SingleNodeCanaryRunResult(
                status=status,
                eval_gate="not_evaluated",
                completed_at=datetime.now(timezone.utc),
                intent_id=intent.intent_id,
                transaction_id=intent.transaction_id,
                execution_plan_sha256=intent.execution_plan_sha256,
                payload_sha256=intent.payload_sha256,
                model_snapshot=read_only.model_snapshot,
                synthetic_case_id=read_only.synthetic_case_id,
                worst_case_reservation_yuan=(
                    read_only.worst_case_reservation_yuan
                ),
                reservation_status="held" if dispatched else "released",
                failure_code=exc.code,
                provider_dispatch_attempted=dispatched,
                provider_result_durably_staged=staged,
                encrypted_result_artifact_id=(
                    tracker.artifact_id if tracker and staged else None
                ),
            )
        except Exception as exc:
            dispatched = bool(tracker and tracker.dispatched)
            if dispatched:
                self._record_transaction(
                    read_only=read_only,
                    intent=intent,
                    status="transaction_uncertain",
                    failure_code="single_node_canary_internal_error",
                )
                self._restore_unknown_hold(intent, read_only)
            else:
                self._record_transaction(
                    read_only=read_only,
                    intent=intent,
                    status="transaction_failed_before_dispatch",
                    failure_code="single_node_canary_internal_error",
                )
            result = SingleNodeCanaryRunResult(
                status="uncertain" if dispatched else "failed_before_dispatch",
                eval_gate="not_evaluated",
                completed_at=datetime.now(timezone.utc),
                intent_id=intent.intent_id,
                transaction_id=intent.transaction_id,
                execution_plan_sha256=intent.execution_plan_sha256,
                payload_sha256=intent.payload_sha256,
                model_snapshot=read_only.model_snapshot,
                synthetic_case_id=read_only.synthetic_case_id,
                worst_case_reservation_yuan=(
                    read_only.worst_case_reservation_yuan
                ),
                reservation_status="held" if dispatched else "released",
                failure_code="single_node_canary_internal_error",
                provider_dispatch_attempted=dispatched,
                provider_result_durably_staged=bool(tracker and tracker.staged),
                encrypted_result_artifact_id=(
                    tracker.artifact_id
                    if tracker and tracker.staged
                    else None
                ),
            )
            _ = exc
        finally:
            if adapter is not None:
                try:
                    adapter.close()
                except Exception:
                    pass
        self._persist_result(read_only, result)
        with self._lock:
            self._last_result = result.model_copy(deep=True)
        return result

    def _current_read_only_preview(
        self,
    ) -> tuple[
        SyntheticSixStepExecutionEnvelopePreview,
        SingleNodeCanaryPreview,
    ]:
        execution_preview = self.execution_preview_resolver()
        snapshot = self.snapshot_resolver()
        consent = self.consent_registry.get(snapshot.consent_id)
        budget = self.budget_manager.snapshot(self.budget_account_id)
        read_only = build_single_node_canary_preview(
            execution_preview=execution_preview,
            provider_snapshot=snapshot,
            consent=consent,
            budget=budget,
        )
        current_provider_binding = self.provider_binding_resolver()
        if current_provider_binding != read_only.provider_binding_sha256:
            raise AgentServiceError(
                "single_node_canary_provider_binding_changed",
                "当前 Provider 绑定与金丝雀执行信封不一致，请重新完成认证。",
                409,
            )
        return execution_preview, read_only

    def _consume(
        self,
        request: RunSingleNodeCanaryRequest,
    ) -> _PreparedCanaryExecution:
        with self._lock:
            prepared = self._prepared.pop(request.execution_token, None)
        if prepared is None:
            raise AgentServiceError(
                "single_node_canary_execution_token_invalid_or_used",
                "金丝雀执行令牌不存在或已经使用，请重新生成确认。",
                409,
            )
        preview = prepared.preview
        if preview.expires_at <= datetime.now(timezone.utc):
            raise AgentServiceError(
                "single_node_canary_execution_token_expired",
                "金丝雀执行确认已过期，请重新生成。",
                409,
            )
        expected = {
            "execution_plan_sha256": preview.execution_plan_sha256,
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
            request.worst_case_reservation_yuan
            - preview.worst_case_reservation_yuan
        ) > 1e-9:
            raise AgentServiceError(
                "single_node_canary_execution_binding_changed",
                "最终确认与金丝雀预检绑定不一致，旧令牌已作废。",
                409,
            )
        _current_execution, current = self._current_read_only_preview()
        stable_fields = (
            "payload_sha256",
            "output_contract_sha256",
            "plan_sha256",
            "execution_envelope_sha256",
            "component_manifest_sha256",
            "provider_binding_sha256",
            "provider_id",
            "endpoint",
            "model_snapshot",
            "consent_id",
            "privacy_policy_version",
            "price_version",
            "configuration_version",
            "maximum_output_tokens",
            "synthetic_case_id",
        )
        if any(
            getattr(current, field)
            != getattr(prepared.read_only_preview, field)
            for field in stable_fields
        ) or abs(
            current.worst_case_reservation_yuan
            - prepared.read_only_preview.worst_case_reservation_yuan
        ) > 1e-9:
            raise AgentServiceError(
                "single_node_canary_execution_stale",
                "Provider、授权、计划、Prompt 或价格已经变化，旧确认已作废。",
                409,
            )
        return prepared

    def _claim_intent(
        self,
        prepared: _PreparedCanaryExecution,
    ) -> SingleNodeCanaryIntentRecord:
        read_only = prepared.read_only_preview
        stable_intent_binding = {
            "execution_version": SINGLE_NODE_CANARY_EXECUTION_VERSION,
            "payload_sha256": read_only.payload_sha256,
            "plan_sha256": read_only.plan_sha256,
            "provider_binding_sha256": read_only.provider_binding_sha256,
            "synthetic_case_id": read_only.synthetic_case_id,
            "node_key": read_only.node_key,
            "tool": read_only.tool,
        }
        intent_id = _sha256_json(stable_intent_binding)
        transaction_id = hashlib.sha256(
            f"{intent_id}:{SINGLE_NODE_CANARY_TRANSACTION_VERSION}".encode(
                "ascii"
            )
        ).hexdigest()
        intent = SingleNodeCanaryIntentRecord(
            intent_id=intent_id,
            transaction_id=transaction_id,
            execution_token_sha256=(
                prepared.preview.execution_token_sha256
            ),
            execution_plan_sha256=(
                prepared.preview.execution_plan_sha256
            ),
            payload_sha256=read_only.payload_sha256,
            output_contract_sha256=read_only.output_contract_sha256,
            plan_sha256=read_only.plan_sha256,
            execution_envelope_sha256=(
                read_only.execution_envelope_sha256
            ),
            component_manifest_sha256=(
                read_only.component_manifest_sha256
            ),
            provider_binding_sha256=read_only.provider_binding_sha256,
            consent_id=read_only.consent_id,
            configuration_version=read_only.configuration_version,
            synthetic_case_id=read_only.synthetic_case_id,
            worst_case_reservation_yuan=(
                read_only.worst_case_reservation_yuan
            ),
            claimed_at=datetime.now(timezone.utc),
        )
        claimed = self.eval_ledger.claim_node_execution_intent(
            account_id=self.budget_account_id,
            provider_binding_sha256=read_only.provider_binding_sha256,
            wave_version=SINGLE_NODE_CANARY_EXECUTION_VERSION,
            plan_sha256=read_only.plan_sha256,
            tool=read_only.tool,
            case_id=read_only.synthetic_case_id,
            run_id=SINGLE_NODE_CANARY_EXECUTION_RUN_ID,
            intent_id=intent.intent_id,
            intent_json=intent.model_dump_json(),
        )
        if not claimed:
            raise AgentServiceError(
                "single_node_canary_execution_already_claimed",
                "当前绑定的单节点金丝雀已经提交过，禁止并发或重复调用。",
                409,
            )
        return intent

    def _assert_no_previous_attempt(
        self,
        read_only: SingleNodeCanaryPreview,
    ) -> None:
        prior = self.eval_ledger.load_node_execution_journal(
            account_id=self.budget_account_id,
            provider_binding_sha256=read_only.provider_binding_sha256,
            wave_version=SINGLE_NODE_CANARY_EXECUTION_VERSION,
            plan_sha256=read_only.plan_sha256,
            tool=read_only.tool,
            case_id=read_only.synthetic_case_id,
            run_id=SINGLE_NODE_CANARY_EXECUTION_RUN_ID,
        )
        if prior:
            raise AgentServiceError(
                "single_node_canary_previous_attempt_exists",
                "当前 Provider 与计划绑定已有金丝雀调用意图，不能再次调用。",
                409,
            )

    def _gateway_request(
        self,
        *,
        read_only: SingleNodeCanaryPreview,
        call_id: str,
    ) -> GatewayCallRequest:
        return GatewayCallRequest(
            call_id=call_id,
            session_id=SINGLE_NODE_CANARY_SESSION_ID,
            tool=EXTRACT_REQUIREMENTS_EVAL_TOOL,
            stage=BusinessStage.MATERIALS,
            input_state_version=read_only.configuration_version,
            provider_id=read_only.provider_id,
            endpoint=read_only.endpoint,
            model_snapshot=read_only.model_snapshot,
            purpose="model_eval_runner",
            fields=[
                OutboundField(
                    name="job_description",
                    value=read_only.materialized_job_description,
                    data_class=PrivacyDataClass.JOB_SENSITIVE,
                    source_refs=read_only.source_refs,
                )
            ],
            output_contract=EXTRACT_REQUIREMENTS_OUTPUT_CONTRACT,
            max_output_tokens=read_only.maximum_output_tokens,
            consent_id=read_only.consent_id,
            execution_kind=ModelExecutionKind.MODEL_EVAL,
            budget_account_ids=[self.budget_account_id],
            synthetic_material=True,
        )

    def _execution_binding(
        self,
        read_only: SingleNodeCanaryPreview,
        token_sha256: str,
    ) -> dict[str, object]:
        return {
            "component_manifest_sha256": (
                read_only.component_manifest_sha256
            ),
            "configuration_version": read_only.configuration_version,
            "consent_id": read_only.consent_id,
            "execution_envelope_sha256": (
                read_only.execution_envelope_sha256
            ),
            "execution_token_sha256": token_sha256,
            "execution_version": SINGLE_NODE_CANARY_EXECUTION_VERSION,
            "maximum_output_tokens": read_only.maximum_output_tokens,
            "model_snapshot": read_only.model_snapshot,
            "node_key": read_only.node_key,
            "output_contract_sha256": read_only.output_contract_sha256,
            "payload_sha256": read_only.payload_sha256,
            "plan_sha256": read_only.plan_sha256,
            "price_version": read_only.price_version,
            "provider_binding_sha256": read_only.provider_binding_sha256,
            "synthetic_case_id": read_only.synthetic_case_id,
            "tool": read_only.tool,
            "worst_case_reservation_yuan": (
                read_only.worst_case_reservation_yuan
            ),
        }

    def _record_transaction(
        self,
        *,
        read_only: SingleNodeCanaryPreview,
        intent: SingleNodeCanaryIntentRecord,
        status: CanaryTransactionStatus,
        **updates: object,
    ) -> None:
        event = SingleNodeCanaryTransactionEvent(
            transaction_id=intent.transaction_id,
            intent_id=intent.intent_id,
            status=status,
            recorded_at=datetime.now(timezone.utc),
            worst_case_reservation_yuan=(
                read_only.worst_case_reservation_yuan
            ),
            **updates,
        )
        self.eval_ledger.record_node_transaction_event(
            account_id=self.budget_account_id,
            provider_binding_sha256=read_only.provider_binding_sha256,
            wave_version=SINGLE_NODE_CANARY_EXECUTION_VERSION,
            plan_sha256=read_only.plan_sha256,
            tool=read_only.tool,
            case_id=read_only.synthetic_case_id,
            run_id=SINGLE_NODE_CANARY_EXECUTION_RUN_ID,
            transaction_id=intent.transaction_id,
            transaction_event_id=status,
            transaction_status=status,
            transaction_json=event.model_dump_json(),
        )

    def _restore_unknown_hold(
        self,
        intent: SingleNodeCanaryIntentRecord,
        read_only: SingleNodeCanaryPreview,
    ) -> None:
        hold_call_id = f"unknown-hold:{intent.transaction_id}"
        try:
            self.budget_manager.reserve(
                call_id=hold_call_id,
                account_ids=[self.budget_account_id],
                execution_kind=ModelExecutionKind.MODEL_EVAL,
                worst_case_cost_yuan=(
                    read_only.worst_case_reservation_yuan
                ),
            )
        except AgentServiceError as exc:
            if exc.code != "duplicate_model_call":
                raise

    def _persist_result(
        self,
        read_only: SingleNodeCanaryPreview,
        result: SingleNodeCanaryRunResult,
    ) -> None:
        self.eval_ledger.record_wave_result(
            account_id=self.budget_account_id,
            provider_binding_sha256=read_only.provider_binding_sha256,
            wave_version=SINGLE_NODE_CANARY_EXECUTION_VERSION,
            plan_sha256=read_only.plan_sha256,
            tool=read_only.tool,
            run_id=SINGLE_NODE_CANARY_EXECUTION_RUN_ID,
            result_json=result.model_dump_json(),
        )

    def _remove_expired(self) -> None:
        now = datetime.now(timezone.utc)
        self._prepared = {
            token: prepared
            for token, prepared in self._prepared.items()
            if prepared.preview.expires_at > now
        }


class _CanaryDispatchTrackingAdapter(ProviderAdapter):
    def __init__(
        self,
        *,
        underlying: BailianProviderAdapter,
        intent: SingleNodeCanaryIntentRecord,
        read_only: SingleNodeCanaryPreview,
        execution_preview: SyntheticSixStepExecutionEnvelopePreview,
        ledger: EvalLedgerProtocol,
        artifact_store: EncryptedEvalStateArtifactStore,
        budget_account_id: str,
    ) -> None:
        super().__init__(
            provider_id=underlying.provider_id,
            endpoint=underlying.endpoint,
            adapter_version=underlying.adapter_version,
        )
        self.underlying = underlying
        self.intent = intent
        self.read_only = read_only
        self.execution_preview = execution_preview
        self.ledger = ledger
        self.artifact_store = artifact_store
        self.budget_account_id = budget_account_id
        self.dispatched = False
        self.staged = False
        self.artifact_id: str | None = None

    def _invoke_approved(
        self,
        request: ApprovedProviderRequest,
    ) -> ProviderResponse:
        self.ledger.record_budget_reservation_event(
            account_id=self.budget_account_id,
            reservation_id=self.intent.transaction_id,
            status="reserved",
            reserved_yuan=self.read_only.worst_case_reservation_yuan,
            provenance=SINGLE_NODE_CANARY_TRANSACTION_VERSION,
        )
        self._record(status="dispatch_started")
        self.dispatched = True
        response = self.underlying.invoke(request)
        artifact_id = str(
            uuid.uuid5(
                uuid.NAMESPACE_URL,
                f"jdresume-live-canary:{self.intent.transaction_id}",
            )
        )
        receipt = self.artifact_store.save_checkpoint(
            binding=EvalStateArtifactBinding(
                artifact_id=artifact_id,
                run_id=SINGLE_NODE_CANARY_EXECUTION_RUN_ID,
                shard_id=(
                    self.execution_preview.envelope.selected_shard.shard_id
                ),
                case_id=self.read_only.synthetic_case_id,
                node_key=self.read_only.node_key,
                node_order=self.read_only.node_order,
                plan_sha256=self.read_only.plan_sha256,
                execution_envelope_sha256=(
                    self.read_only.execution_envelope_sha256
                ),
                component_manifest_sha256=(
                    self.read_only.component_manifest_sha256
                ),
                provider_binding_sha256=(
                    self.read_only.provider_binding_sha256
                ),
            ),
            state=SyntheticEvalNodeState(
                case_id=self.read_only.synthetic_case_id,
                completed_node_keys=[self.read_only.node_key],
                next_node_keys=["extract_evidence"],
                state_objects=[
                    SyntheticStateObject(
                        object_id=f"canary-output:{self.intent.intent_id[:24]}",
                        object_type="staged_single_node_provider_output",
                        synthetic_value=response.output_text,
                    )
                ],
                cumulative_input_tokens=response.usage.input_tokens,
                cumulative_output_tokens=response.usage.output_tokens,
                cumulative_actual_cost_yuan=self._actual_cost(response),
            ),
        )
        self.artifact_id = receipt.binding.artifact_id
        self.staged = True
        self._record(
            status="provider_result_staged",
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
            actual_cost_yuan=self._actual_cost(response),
            provider_request_id_sha256=hashlib.sha256(
                response.provider_request_id.encode("utf-8")
            ).hexdigest(),
            artifact_id=receipt.binding.artifact_id,
            artifact_state_sha256=receipt.state_sha256,
            artifact_envelope_sha256=receipt.artifact_envelope_sha256,
        )
        return response

    def _actual_cost(self, response: ProviderResponse) -> float:
        envelope = self.execution_preview.envelope
        return round(
            response.usage.input_tokens
            * envelope.input_price_yuan_per_1k_tokens
            / 1000
            + response.usage.output_tokens
            * envelope.output_price_yuan_per_1k_tokens
            / 1000,
            6,
        )

    def _record(
        self,
        *,
        status: CanaryTransactionStatus,
        **updates: object,
    ) -> None:
        event = SingleNodeCanaryTransactionEvent(
            transaction_id=self.intent.transaction_id,
            intent_id=self.intent.intent_id,
            status=status,
            recorded_at=datetime.now(timezone.utc),
            worst_case_reservation_yuan=(
                self.read_only.worst_case_reservation_yuan
            ),
            **updates,
        )
        self.ledger.record_node_transaction_event(
            account_id=self.budget_account_id,
            provider_binding_sha256=self.read_only.provider_binding_sha256,
            wave_version=SINGLE_NODE_CANARY_EXECUTION_VERSION,
            plan_sha256=self.read_only.plan_sha256,
            tool=self.read_only.tool,
            case_id=self.read_only.synthetic_case_id,
            run_id=SINGLE_NODE_CANARY_EXECUTION_RUN_ID,
            transaction_id=self.intent.transaction_id,
            transaction_event_id=status,
            transaction_status=status,
            transaction_json=event.model_dump_json(),
        )


def _sha256_json(value: object) -> str:
    return hashlib.sha256(
        json.dumps(
            value,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()

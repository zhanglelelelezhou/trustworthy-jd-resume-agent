from __future__ import annotations

import hashlib
import json
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Literal

from pydantic import Field, ValidationError

from .clarification_policy import (
    DEFAULT_CLARIFICATION_POLICY_VERSION,
    get_clarification_policy,
)
from .clarification_questions_eval import (
    CLARIFICATION_QUESTIONS_EVAL_POLICY_VERSION,
    CLARIFICATION_QUESTIONS_EVAL_TOOL,
    CLARIFICATION_QUESTIONS_FINALIZATION_POLICY_VERSION,
    CLARIFICATION_QUESTIONS_MAX_OUTPUT_TOKENS,
    CLARIFICATION_QUESTIONS_OUTPUT_CONTRACT,
    CLARIFICATION_QUESTIONS_PROMPT_VERSION,
    ClarificationQuestionsCaseResult,
    ModelClarificationQuestionsDraftOutput,
    SyntheticClarificationQuestionCase,
    evaluate_clarification_questions_output,
    finalize_clarification_questions_draft,
    ranked_case_gaps,
)
from .domain import (
    BusinessStage,
    ClarificationQuestion,
    ClarificationQuestionSet,
    StrictModel,
)
from .errors import AgentServiceError, PersistenceError
from .eval_state_artifact import SyntheticStateObject
from .execution_control import NodeExecutionIntentRecord, NodeExecutionTokenPreview
from .node_transaction import NodeTransactionEvent
from .privacy_gateway import (
    GatewayCallRequest,
    GatewayResponse,
    ModelExecutionKind,
    OutboundField,
    OutboundPrivacyGateway,
    PrivacyDataClass,
)
from .single_case_execution_bootstrap import SINGLE_CASE_LIVE_LEDGER_ACCOUNT_ID
from .single_case_executor import (
    SingleCaseExecutorSnapshot,
    SingleCaseNodeCommitAuthorization,
)
from .single_case_match_node_execution import (
    SingleCaseMatchNodeExecutionService,
    SingleCaseMatchNodeRunResult,
    _MatchNodeDispatchTrackingAdapter,
)
from .single_case_questions_node_preflight import (
    SINGLE_CASE_QUESTIONS_NODE_CASE_ID,
    SINGLE_CASE_QUESTIONS_NODE_SESSION_ID,
    SingleCaseQuestionsNodePreflight,
    SingleCaseQuestionsNodePreflightService,
    build_round_one_questions_case,
)
from .single_case_score_node_execution import (
    SingleCaseScoreNodeRunResult,
    build_initial_score_projection,
)
from .single_case_six_step_preflight import SELECTED_CASE_ID
from .tools import stable_id


SINGLE_CASE_QUESTIONS_NODE_PREVIEW_VERSION = (
    "single-case-questions-node-execution-preview-v1"
)
SINGLE_CASE_QUESTIONS_NODE_EXECUTION_VERSION = (
    "single-case-questions-node-live-v1"
)
SINGLE_CASE_QUESTIONS_NODE_TRANSACTION_VERSION = (
    "single-case-questions-node-transaction-v1"
)


def _sha256_json(value: object) -> str:
    return hashlib.sha256(json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")).hexdigest()


class AcceptedClarificationQuestionsNodeOutput(StrictModel):
    output_version: Literal["accepted-clarification-questions-v1"] = (
        "accepted-clarification-questions-v1"
    )
    prompt_contract_version: Literal[CLARIFICATION_QUESTIONS_PROMPT_VERSION] = (
        CLARIFICATION_QUESTIONS_PROMPT_VERSION
    )
    eval_policy_version: Literal[CLARIFICATION_QUESTIONS_EVAL_POLICY_VERSION] = (
        CLARIFICATION_QUESTIONS_EVAL_POLICY_VERSION
    )
    finalization_policy_version: Literal[
        CLARIFICATION_QUESTIONS_FINALIZATION_POLICY_VERSION
    ] = CLARIFICATION_QUESTIONS_FINALIZATION_POLICY_VERSION
    deterministic_selection_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    provider_draft_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    question_set_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    provider_draft: ModelClarificationQuestionsDraftOutput
    question_set: ClarificationQuestionSet


class SingleCaseQuestionsNodeExecutionPreview(StrictModel):
    preview_version: Literal[SINGLE_CASE_QUESTIONS_NODE_PREVIEW_VERSION] = (
        SINGLE_CASE_QUESTIONS_NODE_PREVIEW_VERSION
    )
    execution_version: Literal[SINGLE_CASE_QUESTIONS_NODE_EXECUTION_VERSION] = (
        SINGLE_CASE_QUESTIONS_NODE_EXECUTION_VERSION
    )
    execution_confirmation: NodeExecutionTokenPreview
    execution_plan_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    read_only_preflight: SingleCaseQuestionsNodePreflight
    run_id: str = Field(min_length=1, max_length=200)
    case_id: Literal[SELECTED_CASE_ID] = SELECTED_CASE_ID
    calibration_case_id: Literal[SINGLE_CASE_QUESTIONS_NODE_CASE_ID] = (
        SINGLE_CASE_QUESTIONS_NODE_CASE_ID
    )
    node_key: Literal["questions_round_1"] = "questions_round_1"
    node_order: Literal[5] = 5
    tool: Literal["generate_clarification_questions"] = (
        CLARIFICATION_QUESTIONS_EVAL_TOOL
    )
    source_checkpoint_artifact_id: str = Field(min_length=36, max_length=36)
    source_checkpoint_state_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    source_checkpoint_envelope_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    deterministic_selection_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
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
    configuration_version: int = Field(ge=1)
    worst_case_reservation_yuan: float = Field(gt=0)
    check_count: Literal[34] = 34
    passed_check_count: Literal[34] = 34
    one_billable_call_maximum: Literal[True] = True
    semantic_eval_required_before_checkpoint_commit: Literal[True] = True
    deterministic_finalization_required: Literal[True] = True
    encrypted_result_staging_required: Literal[True] = True
    next_graph_node_execution_forbidden: Literal[True] = True
    automatic_retry_enabled: Literal[False] = False
    real_material_included: Literal[False] = False
    locked_set_included: Literal[False] = False
    network_called: Literal[False] = False
    model_called: Literal[False] = False
    budget_reservation_created: Literal[False] = False
    actual_cost_yuan: Literal[0] = 0
    execution_endpoint_available: Literal[True] = True


class RunSingleCaseQuestionsNodeRequest(StrictModel):
    execution_token: str = Field(pattern=r"^[0-9a-f]{64}$")
    execution_plan_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    run_id: str = Field(min_length=1, max_length=200)
    case_id: Literal[SELECTED_CASE_ID] = SELECTED_CASE_ID
    calibration_case_id: Literal[SINGLE_CASE_QUESTIONS_NODE_CASE_ID] = (
        SINGLE_CASE_QUESTIONS_NODE_CASE_ID
    )
    source_checkpoint_artifact_id: str = Field(min_length=36, max_length=36)
    source_checkpoint_state_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    source_checkpoint_envelope_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    deterministic_selection_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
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
    confirm_exact_visible_two_field_payload: Literal[True]
    confirm_single_billable_model_call: Literal[True]
    confirm_deterministic_selection_and_finalization: Literal[True]
    confirm_eval_before_checkpoint_commit: Literal[True]
    confirm_no_automatic_retry_or_next_node: Literal[True]


class SingleCaseQuestionsNodeRunResult(StrictModel):
    execution_version: Literal[SINGLE_CASE_QUESTIONS_NODE_EXECUTION_VERSION] = (
        SINGLE_CASE_QUESTIONS_NODE_EXECUTION_VERSION
    )
    transaction_version: Literal[SINGLE_CASE_QUESTIONS_NODE_TRANSACTION_VERSION] = (
        SINGLE_CASE_QUESTIONS_NODE_TRANSACTION_VERSION
    )
    status: Literal["completed", "failed_before_dispatch", "uncertain"]
    eval_gate: Literal["pass", "fail", "not_evaluated"]
    completed_at: datetime
    run_id: str
    case_id: Literal[SELECTED_CASE_ID] = SELECTED_CASE_ID
    calibration_case_id: Literal[SINGLE_CASE_QUESTIONS_NODE_CASE_ID] = (
        SINGLE_CASE_QUESTIONS_NODE_CASE_ID
    )
    node_key: Literal["questions_round_1"] = "questions_round_1"
    node_order: Literal[5] = 5
    tool: Literal["generate_clarification_questions"] = (
        CLARIFICATION_QUESTIONS_EVAL_TOOL
    )
    intent_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    transaction_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    execution_plan_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    payload_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    deterministic_selection_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    source_checkpoint_artifact_id: str
    checkpoint_after_artifact_id: str | None = None
    provider_request_id: str | None = None
    model_snapshot: str
    case_result: ClarificationQuestionsCaseResult | None = None
    question_set: ClarificationQuestionSet | None = None
    question_set_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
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
class _PreparedQuestionsNodeExecution:
    preview: SingleCaseQuestionsNodeExecutionPreview
    gateway_request: GatewayCallRequest
    case: SyntheticClarificationQuestionCase
    match_version: int
    provider_snapshot: object
    source_snapshot: SingleCaseExecutorSnapshot
    runtime: object


class SingleCaseQuestionsNodeExecutionService(SingleCaseMatchNodeExecutionService):
    def __init__(self, *, preflight_service: SingleCaseQuestionsNodePreflightService, **kwargs: object) -> None:
        super().__init__(**kwargs)  # type: ignore[arg-type]
        self.preflight_service = preflight_service
        self._prepared: dict[str, _PreparedQuestionsNodeExecution] = {}
        self._last_result: SingleCaseQuestionsNodeRunResult | None = None
        self._lock = threading.RLock()

    def last_result(self) -> SingleCaseQuestionsNodeRunResult | None:
        with self._lock:
            return self._last_result.model_copy(deep=True) if self._last_result else None

    def restore_last_result(self, *, provider_binding_sha256: str, plan_sha256: str) -> SingleCaseQuestionsNodeRunResult | None:
        with self._lock:
            if self._last_result is not None:
                return self._last_result.model_copy(deep=True)
        raw = self.eval_ledger.load_last_wave_result(
            account_id=self.ledger_account_id,
            provider_binding_sha256=provider_binding_sha256,
            wave_version=SINGLE_CASE_QUESTIONS_NODE_EXECUTION_VERSION,
            plan_sha256=plan_sha256,
            tool=CLARIFICATION_QUESTIONS_EVAL_TOOL,
        )
        if raw is None:
            return None
        try:
            result = SingleCaseQuestionsNodeRunResult.model_validate_json(raw)
        except ValueError as exc:
            raise AgentServiceError("single_case_questions_node_result_invalid", "持久账本中的第 5 节点结果不符合当前合同。", 409) from exc
        with self._lock:
            self._last_result = result.model_copy(deep=True)
        return result

    def prepare(self, *, source_result: SingleCaseScoreNodeRunResult, match_source_result: SingleCaseMatchNodeRunResult, runtime: object) -> SingleCaseQuestionsNodeExecutionPreview:
        read_only = self.preflight_service.prepare(
            source_result=source_result,
            match_source_result=match_source_result,
            runtime=runtime,
        )
        if self.restore_last_result(
            provider_binding_sha256=read_only.provider_binding_sha256,
            plan_sha256=read_only.plan_sha256,
        ) is not None:
            raise AgentServiceError("single_case_questions_node_result_already_exists", "第 5 节点已经存在终态结果，不能再次调用。", 409)
        source_snapshot = runtime.executor.recover(run_id=read_only.run_id, case_id=SELECTED_CASE_ID)
        try:
            match_receipt = runtime.executor.artifact_store.load_receipt(source_result.source_checkpoint_artifact_id)
            match_state = runtime.executor.artifact_store.load_checkpoint(match_receipt)
            upstream_receipt = runtime.executor.artifact_store.load_receipt(match_source_result.source_checkpoint_artifact_id)
        except PersistenceError as exc:
            raise AgentServiceError("single_case_questions_node_checkpoint_authentication_failed", "第 5 节点无法认证上游检查点。", 409) from exc
        projection = build_initial_score_projection(
            state=match_state,
            upstream_checkpoint_artifact_id=match_source_result.source_checkpoint_artifact_id,
            upstream_checkpoint_state_sha256=upstream_receipt.state_sha256,
            expected_trusted_projection_sha256=match_source_result.trusted_projection_sha256,
        )
        case = build_round_one_questions_case(projection)
        snapshot = self.snapshot_resolver()
        gateway_request = GatewayCallRequest(
            call_id="m4-5q-read-only-preflight",
            session_id=SINGLE_CASE_QUESTIONS_NODE_SESSION_ID,
            tool=CLARIFICATION_QUESTIONS_EVAL_TOOL,
            stage=BusinessStage.CLARIFICATION,
            input_state_version=snapshot.configuration_version,
            provider_id=snapshot.profile.provider_id,
            endpoint=snapshot.profile.endpoint,
            model_snapshot=snapshot.profile.model_snapshot,
            purpose="model_eval_runner",
            fields=[
                OutboundField(name="gaps", value=read_only.materialized_gaps, data_class=PrivacyDataClass.DERIVED_METADATA, source_refs=[f"synthetic-eval:{case.case_id}", f"checkpoint:{source_snapshot.checkpoint.artifact_id}"], media_type="application/json"),
                OutboundField(name="question_history_index", value=read_only.materialized_question_history_index, data_class=PrivacyDataClass.DERIVED_METADATA, source_refs=[f"synthetic-eval:{case.case_id}", f"checkpoint:{source_snapshot.checkpoint.artifact_id}"], media_type="application/json"),
            ],
            output_contract=CLARIFICATION_QUESTIONS_OUTPUT_CONTRACT,
            max_output_tokens=CLARIFICATION_QUESTIONS_MAX_OUTPUT_TOKENS,
            consent_id=snapshot.consent_id,
            execution_kind=ModelExecutionKind.MODEL_EVAL,
            budget_account_ids=[self.budget_account_id],
            synthetic_material=True,
        )
        from .outbound_preflight import inspect_outbound_request_read_only
        inspected = inspect_outbound_request_read_only(
            request=gateway_request,
            policy=snapshot.profile.gateway_policy(),
            consent=self.consent_registry.get(snapshot.consent_id),
            current_state_version=snapshot.configuration_version,
        )
        if inspected.payload_sha256 != read_only.payload_sha256 or inspected.materialized_payload != read_only.materialized_payload:
            raise AgentServiceError("single_case_questions_node_payload_changed", "执行载荷与只读预检不一致。", 409)
        confirmation = runtime.execution_control.prepare_token(snapshot=source_snapshot)
        binding = {
            "execution_token_sha256": confirmation.execution_token_sha256,
            "source_checkpoint_artifact_id": read_only.source_checkpoint_artifact_id,
            "source_checkpoint_state_sha256": read_only.source_checkpoint_state_sha256,
            "deterministic_selection_sha256": read_only.deterministic_selection_sha256,
            "payload_sha256": read_only.payload_sha256,
            "provider_binding_sha256": read_only.provider_binding_sha256,
            "consent_id": read_only.consent_id,
            "price_version": read_only.price_version,
            "worst_case_reservation_yuan": read_only.worst_case_reservation_yuan,
        }
        preview = SingleCaseQuestionsNodeExecutionPreview(
            execution_confirmation=confirmation,
            execution_plan_sha256=_sha256_json(binding),
            read_only_preflight=read_only,
            run_id=read_only.run_id,
            source_checkpoint_artifact_id=read_only.source_checkpoint_artifact_id,
            source_checkpoint_state_sha256=read_only.source_checkpoint_state_sha256,
            source_checkpoint_envelope_sha256=read_only.source_checkpoint_envelope_sha256,
            deterministic_selection_sha256=read_only.deterministic_selection_sha256,
            payload_sha256=read_only.payload_sha256,
            output_contract_sha256=read_only.output_contract_sha256,
            plan_sha256=read_only.plan_sha256,
            execution_envelope_sha256=read_only.execution_envelope_sha256,
            component_manifest_sha256=read_only.component_manifest_sha256,
            provider_binding_sha256=read_only.provider_binding_sha256,
            endpoint=read_only.endpoint,
            model_snapshot=read_only.model_snapshot,
            consent_id=read_only.consent_id,
            privacy_policy_version=read_only.privacy_policy_version,
            price_version=read_only.price_version,
            configuration_version=read_only.configuration_version,
            worst_case_reservation_yuan=read_only.worst_case_reservation_yuan,
        )
        with self._lock:
            self._prepared[confirmation.execution_token] = _PreparedQuestionsNodeExecution(
                preview=preview,
                gateway_request=gateway_request.model_copy(update={"call_id": "pending-intent"}),
                case=case,
                match_version=projection.matches.version,
                provider_snapshot=snapshot,
                source_snapshot=source_snapshot,
                runtime=runtime,
            )
        return preview.model_copy(deep=True)

    def run(self, request: RunSingleCaseQuestionsNodeRequest) -> SingleCaseQuestionsNodeRunResult:
        prepared = self._consume_questions(request)
        preview = prepared.preview
        current = prepared.runtime.executor.recover(run_id=preview.run_id, case_id=preview.case_id)
        intent = prepared.runtime.execution_control.authorize(execution_token=request.execution_token, snapshot=current)
        transaction_id = hashlib.sha256(f"{SINGLE_CASE_QUESTIONS_NODE_TRANSACTION_VERSION}:{intent.intent_id}".encode()).hexdigest()
        profile = prepared.provider_snapshot.profile
        adapter = None
        tracker = None
        response: GatewayResponse | None = None
        case_result: ClarificationQuestionsCaseResult | None = None
        staged_artifact_id = None
        budget_closed = False
        try:
            adapter = self.adapter_factory(profile, self.credential_vault)
            tracker = _MatchNodeDispatchTrackingAdapter(
                underlying=adapter,
                on_dispatch=lambda status: self._record_dispatch_boundary(preview=preview, intent=intent, transaction_id=transaction_id, status=status),
            )
            gateway = OutboundPrivacyGateway(
                policy=profile.gateway_policy(), provider_adapter=tracker,
                consent_registry=self.consent_registry, budget_manager=self.budget_manager,
                audit_ledger=self.audit_ledger, security_event_ledger=self.security_event_ledger,
                identity_vault=self.identity_vault, state_version_resolver=self.state_version_resolver,
            )
            response = gateway.invoke(prepared.gateway_request.model_copy(update={"call_id": transaction_id}))
            case_result = evaluate_clarification_questions_output(case=prepared.case, output_text=response.output_text).model_copy(update={
                "attempt_id": transaction_id, "provider_request_id": response.provider_request_id,
                "input_tokens": response.input_tokens, "output_tokens": response.output_tokens,
                "actual_cost_yuan": response.actual_cost_yuan,
            })
            request_hash = hashlib.sha256(response.provider_request_id.encode()).hexdigest()
            if not case_result.passed:
                self._record(preview=preview, intent=intent, transaction_id=transaction_id, status="provider_rejected", actual_cost_yuan=response.actual_cost_yuan, input_tokens=response.input_tokens, output_tokens=response.output_tokens, provider_request_id_sha256=request_hash, failure_code="clarification_questions_eval_gate_failed")
                self._close_reservation(preview, intent, transaction_id, response.actual_cost_yuan)
                budget_closed = True
                self._record(preview=preview, intent=intent, transaction_id=transaction_id, status="transaction_failed", failure_code="clarification_questions_eval_gate_failed")
                result = self._questions_result(preview, intent, transaction_id, current, status="completed", eval_gate="fail", reservation_status="committed", response=response, case_result=case_result, failure_code="clarification_questions_eval_gate_failed")
            else:
                accepted = self._finalize(prepared, response.output_text, preview.deterministic_selection_sha256)
                staged = prepared.runtime.executor.stage_authorized_output(
                    authorization=self._authorization(preview=preview, intent=intent, transaction_id=transaction_id),
                    output=SyntheticStateObject(object_id=f"live-output:questions_round_1:{transaction_id[:24]}", object_type="accepted_clarification_questions_output", synthetic_value=accepted.model_dump_json()),
                    input_tokens=response.input_tokens, output_tokens=response.output_tokens, actual_cost_yuan=response.actual_cost_yuan,
                )
                staged_artifact_id = staged.checkpoint.artifact_id
                self._record(preview=preview, intent=intent, transaction_id=transaction_id, status="provider_succeeded", actual_cost_yuan=response.actual_cost_yuan, input_tokens=response.input_tokens, output_tokens=response.output_tokens, provider_request_id_sha256=request_hash, staged_result=staged)
                advanced = prepared.runtime.executor.commit_staged_result(staged=staged)
                self._record(preview=preview, intent=intent, transaction_id=transaction_id, status="checkpoint_committed", checkpoint_artifact_id=advanced.checkpoint.artifact_id)
                self._close_reservation(preview, intent, transaction_id, response.actual_cost_yuan)
                budget_closed = True
                self._record(preview=preview, intent=intent, transaction_id=transaction_id, status="transaction_committed", actual_cost_yuan=response.actual_cost_yuan)
                result = self._questions_result(preview, intent, transaction_id, advanced, status="completed", eval_gate="pass", reservation_status="committed", response=response, case_result=case_result, question_set=accepted.question_set, checkpoint_after_artifact_id=advanced.checkpoint.artifact_id, staged=True, committed=True)
        except AgentServiceError as exc:
            result = self._handle_failure(preview=preview, intent=intent, transaction_id=transaction_id, current_snapshot=current, runtime=prepared.runtime, profile=profile, tracker=tracker, response=response, staged_artifact_id=staged_artifact_id, budget_closed=budget_closed, failure_code=exc.code)
        except Exception:
            result = self._handle_failure(preview=preview, intent=intent, transaction_id=transaction_id, current_snapshot=current, runtime=prepared.runtime, profile=profile, tracker=tracker, response=response, staged_artifact_id=staged_artifact_id, budget_closed=budget_closed, failure_code="single_case_questions_node_internal_error")
        finally:
            if adapter is not None:
                try: adapter.close()
                except Exception: pass
        self._persist_result(preview, result)
        with self._lock:
            self._last_result = result.model_copy(deep=True)
        return result

    def _consume_questions(self, request: RunSingleCaseQuestionsNodeRequest) -> _PreparedQuestionsNodeExecution:
        with self._lock:
            prepared = self._prepared.pop(request.execution_token, None)
        if prepared is None:
            raise AgentServiceError("single_case_questions_node_token_invalid_or_used", "第 5 节点执行令牌不存在或已经使用。", 409)
        preview = prepared.preview
        if preview.execution_confirmation.expires_at <= datetime.now(timezone.utc):
            raise AgentServiceError("single_case_questions_node_token_expired", "第 5 节点执行确认已过期。", 409)
        fields = ("execution_plan_sha256", "run_id", "case_id", "calibration_case_id", "source_checkpoint_artifact_id", "source_checkpoint_state_sha256", "source_checkpoint_envelope_sha256", "deterministic_selection_sha256", "payload_sha256", "output_contract_sha256", "plan_sha256", "execution_envelope_sha256", "component_manifest_sha256", "provider_binding_sha256", "endpoint", "model_snapshot", "consent_id", "privacy_policy_version", "price_version")
        if any(getattr(request, name) != getattr(preview, name) for name in fields) or abs(request.worst_case_reservation_yuan - preview.worst_case_reservation_yuan) > 1e-9:
            raise AgentServiceError("single_case_questions_node_confirmation_changed", "最终确认与第 5 节点预检不一致，旧令牌已作废。", 409)
        current = prepared.runtime.executor.recover(run_id=preview.run_id, case_id=preview.case_id)
        snapshot = self.snapshot_resolver()
        if current.checkpoint.artifact_id != preview.source_checkpoint_artifact_id or current.checkpoint.state_sha256 != preview.source_checkpoint_state_sha256 or snapshot.configuration_version != preview.configuration_version or snapshot.consent_id != preview.consent_id or self.provider_binding_resolver() != preview.provider_binding_sha256:
            raise AgentServiceError("single_case_questions_node_confirmation_stale", "Provider、授权或检查点已经变化，旧确认已作废。", 409)
        return prepared

    @staticmethod
    def _finalize(prepared: _PreparedQuestionsNodeExecution, output_text: str, selection_sha256: str) -> AcceptedClarificationQuestionsNodeOutput:
        try:
            draft = ModelClarificationQuestionsDraftOutput.model_validate_json(output_text)
        except (ValidationError, ValueError) as exc:
            raise AgentServiceError("clarification_questions_output_contract_invalid", "第 5 节点输出合同无效。", 409) from exc
        finalized = finalize_clarification_questions_draft(case=prepared.case, draft=draft)
        ranked = {item.gap.requirement.requirement_id: (item, rank) for rank, item in enumerate(ranked_case_gaps(prepared.case)[0], start=1)}
        policy = get_clarification_policy(DEFAULT_CLARIFICATION_POLICY_VERSION)
        questions = []
        for item in finalized.questions:
            selected, rank = ranked[item.requirement_id]
            gap = selected.gap
            questions.append(ClarificationQuestion(
                question_id=stable_id("question", 1, 1, item.requirement_id, "initial"),
                round_number=1, requirement_id=item.requirement_id,
                related_evidence_ids=[e.evidence_id for e in gap.related_evidence],
                purpose=item.purpose, why_asked=item.why_asked,
                plain_language_explanation=item.plain_language_explanation,
                prompt=item.prompt, dynamic_memory_prompts=item.dynamic_memory_prompts,
                generic_examples=item.generic_examples, answer_fields=item.answer_fields,
                truthfulness_reminder=item.truthfulness_reminder,
                estimated_information_gain=selected.estimated_information_gain,
                selection_rank=rank,
            ))
        selected, deferred, below = ranked_case_gaps(prepared.case)
        question_set = ClarificationQuestionSet(
            version=1, round_number=1, match_version=prepared.match_version,
            policy_version=policy.version, questions=questions,
            question_budget=prepared.case.question_budget,
            minimum_information_gain=policy.minimum_information_gain,
            candidate_gap_count=len(prepared.case.candidate_gaps),
            selected_information_gain_total=sum(x.estimated_information_gain for x in selected),
            deferred_requirement_ids=[x.gap.requirement.requirement_id for x in deferred],
            below_threshold_requirement_ids=[x.gap.requirement.requirement_id for x in below],
            history_index_sha256=hashlib.sha256(prepared.preview.read_only_preflight.materialized_question_history_index.encode()).hexdigest(),
            stopping_suggestion=finalized.stopping_suggestion,
        )
        draft_sha = _sha256_json(draft.model_dump(mode="json"))
        set_sha = _sha256_json(question_set.model_dump(mode="json"))
        return AcceptedClarificationQuestionsNodeOutput(
            deterministic_selection_sha256=selection_sha256,
            provider_draft_sha256=draft_sha, question_set_sha256=set_sha,
            provider_draft=draft, question_set=question_set,
        )

    def _result(self, *, preview: SingleCaseQuestionsNodeExecutionPreview, intent: NodeExecutionIntentRecord, transaction_id: str, status: Literal["completed", "failed_before_dispatch", "uncertain"], eval_gate: Literal["pass", "fail", "not_evaluated"], reservation_status: Literal["committed", "released", "held"], source_snapshot: SingleCaseExecutorSnapshot, case_result: ClarificationQuestionsCaseResult | None = None, response: GatewayResponse | None = None, failure_code: str | None = None, checkpoint_after_artifact_id: str | None = None, staged: bool = False, checkpoint_committed: bool = False) -> SingleCaseQuestionsNodeRunResult:
        return self._questions_result(preview, intent, transaction_id, source_snapshot, status=status, eval_gate=eval_gate, reservation_status=reservation_status, response=response, case_result=case_result, failure_code=failure_code, checkpoint_after_artifact_id=checkpoint_after_artifact_id, staged=staged, committed=checkpoint_committed)

    @staticmethod
    def _questions_result(preview: SingleCaseQuestionsNodeExecutionPreview, intent: NodeExecutionIntentRecord, transaction_id: str, snapshot: SingleCaseExecutorSnapshot, *, status: Literal["completed", "failed_before_dispatch", "uncertain"], eval_gate: Literal["pass", "fail", "not_evaluated"], reservation_status: Literal["committed", "released", "held"], response: GatewayResponse | None = None, case_result: ClarificationQuestionsCaseResult | None = None, question_set: ClarificationQuestionSet | None = None, failure_code: str | None = None, checkpoint_after_artifact_id: str | None = None, staged: bool = False, committed: bool = False) -> SingleCaseQuestionsNodeRunResult:
        return SingleCaseQuestionsNodeRunResult(
            status=status, eval_gate=eval_gate, completed_at=datetime.now(timezone.utc),
            run_id=preview.run_id, intent_id=intent.intent_id, transaction_id=transaction_id,
            execution_plan_sha256=preview.execution_plan_sha256, payload_sha256=preview.payload_sha256,
            deterministic_selection_sha256=preview.deterministic_selection_sha256,
            source_checkpoint_artifact_id=preview.source_checkpoint_artifact_id,
            checkpoint_after_artifact_id=checkpoint_after_artifact_id,
            provider_request_id=response.provider_request_id if response else None,
            model_snapshot=preview.model_snapshot, case_result=case_result, question_set=question_set,
            question_set_sha256=_sha256_json(question_set.model_dump(mode="json")) if question_set else None,
            input_tokens=response.input_tokens if response else None,
            output_tokens=response.output_tokens if response else None,
            actual_cost_yuan=response.actual_cost_yuan if response else None,
            worst_case_reservation_yuan=preview.worst_case_reservation_yuan,
            reservation_status=reservation_status, failure_code=failure_code,
            provider_dispatch_attempted=status != "failed_before_dispatch",
            provider_result_durably_staged=staged, formal_eval_checkpoint_committed=committed,
            completed_node_keys=snapshot.completed_node_keys, next_node_keys=snapshot.next_node_keys,
        )

    def _record(self, *, preview: SingleCaseQuestionsNodeExecutionPreview, intent: NodeExecutionIntentRecord, transaction_id: str, status: str, **updates: object) -> None:
        event = NodeTransactionEvent(transaction_id=transaction_id, intent_id=intent.intent_id, status=status, recorded_at=datetime.now(timezone.utc), **updates)  # type: ignore[arg-type]
        self.eval_ledger.record_node_transaction_event(
            account_id=self.ledger_account_id, provider_binding_sha256=preview.provider_binding_sha256,
            wave_version=SINGLE_CASE_QUESTIONS_NODE_EXECUTION_VERSION, plan_sha256=preview.plan_sha256,
            tool=preview.tool, case_id=preview.case_id, run_id=preview.run_id,
            transaction_id=transaction_id, transaction_event_id=status,
            transaction_status=status, transaction_json=event.model_dump_json(),
        )

    def _record_dispatch_boundary(
        self,
        *,
        preview: SingleCaseQuestionsNodeExecutionPreview,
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
                provenance=SINGLE_CASE_QUESTIONS_NODE_TRANSACTION_VERSION,
            )
            self._record(
                preview=preview, intent=intent, transaction_id=transaction_id,
                status="budget_reserved",
                worst_case_cost_yuan=preview.worst_case_reservation_yuan,
            )
        else:
            self._record(
                preview=preview, intent=intent, transaction_id=transaction_id,
                status="dispatch_started",
            )

    def _close_reservation(
        self,
        preview: SingleCaseQuestionsNodeExecutionPreview,
        intent: NodeExecutionIntentRecord,
        transaction_id: str,
        actual_cost_yuan: float,
    ) -> None:
        self.eval_ledger.record_budget_reservation_event(
            account_id=self.budget_account_id,
            reservation_id=transaction_id,
            status="committed",
            reserved_yuan=preview.worst_case_reservation_yuan,
            provenance=SINGLE_CASE_QUESTIONS_NODE_TRANSACTION_VERSION,
        )
        self._record(
            preview=preview, intent=intent, transaction_id=transaction_id,
            status="budget_committed", actual_cost_yuan=actual_cost_yuan,
        )

    def _release_pre_dispatch_reservation(
        self,
        *,
        preview: SingleCaseQuestionsNodeExecutionPreview,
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
            provenance=SINGLE_CASE_QUESTIONS_NODE_TRANSACTION_VERSION,
        )
        self._record(
            preview=preview, intent=intent, transaction_id=transaction_id,
            status="budget_released",
            worst_case_cost_yuan=preview.worst_case_reservation_yuan,
        )

    def _persist_result(self, preview: SingleCaseQuestionsNodeExecutionPreview, result: SingleCaseQuestionsNodeRunResult) -> None:
        # The question wording is an accepted provider artifact and lives only in
        # the encrypted checkpoint.  The durable Eval ledger keeps the terminal
        # projection and hash, never the prompt-bearing question set itself.
        ledger_result = result.model_copy(update={"question_set": None}, deep=True)
        self.eval_ledger.record_wave_result(
            account_id=self.ledger_account_id, provider_binding_sha256=preview.provider_binding_sha256,
            wave_version=SINGLE_CASE_QUESTIONS_NODE_EXECUTION_VERSION, plan_sha256=preview.plan_sha256,
            tool=preview.tool, run_id=f"{preview.run_id}-node-5-result", result_json=ledger_result.model_dump_json(),
        )

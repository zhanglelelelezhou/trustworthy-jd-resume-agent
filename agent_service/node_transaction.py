from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
import uuid
from collections import Counter
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator

from .credential_store import CredentialVault, InMemoryCredentialStore
from .domain import StrictModel
from .errors import AgentServiceError
from .eval_ledger import EvalLedgerProtocol, EvalLedgerSettings, SqliteEvalLedger
from .eval_state_artifact import (
    EncryptedEvalStateArtifactStore,
    EvalStateArtifactSettings,
    SyntheticStateObject,
)
from .execution_control import NodeExecutionControl, NodeExecutionIntentRecord
from .single_case_executor import (
    SingleCaseNodeCommitAuthorization,
    SingleCaseStagedNodeResult,
    SyntheticSingleCaseExecutor,
)
from .six_step_execution import SyntheticSixStepExecutionEnvelopePreview


NODE_TRANSACTION_VERSION = "node-execution-transaction-v1"
NODE_TRANSACTION_DRILL_VERSION = "node-transaction-recovery-drill-v1"
NODE_TRANSACTION_ACCOUNT_ID = "m4-5g-isolated-node-transaction"
NODE_TRANSACTION_TOOL = "synthetic_node_transaction"
LOCAL_PROVIDER_INPUT_TOKENS = 512
LOCAL_PROVIDER_OUTPUT_TOKENS = 64


TransactionEventStatus = Literal[
    "budget_reserved",
    "dispatch_started",
    "provider_succeeded",
    "provider_rejected",
    "checkpoint_committed",
    "budget_committed",
    "budget_released",
    "transaction_committed",
    "transaction_failed",
    "transaction_uncertain",
]


class LocalProviderFixtureResponse(StrictModel):
    provider_request_id: str = Field(min_length=1)
    output: SyntheticStateObject
    input_tokens: int = Field(gt=0)
    output_tokens: int = Field(gt=0)


class NodeTransactionEvent(StrictModel):
    event_kind: Literal["node_transaction"] = "node_transaction"
    transaction_version: Literal[NODE_TRANSACTION_VERSION] = (
        NODE_TRANSACTION_VERSION
    )
    transaction_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    intent_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    status: TransactionEventStatus
    recorded_at: datetime
    worst_case_cost_yuan: float | None = Field(default=None, gt=0)
    actual_cost_yuan: float | None = Field(default=None, ge=0)
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    provider_request_id_sha256: str | None = Field(
        default=None,
        pattern=r"^[0-9a-f]{64}$",
    )
    staged_result: SingleCaseStagedNodeResult | None = None
    checkpoint_artifact_id: str | None = Field(default=None, min_length=36, max_length=36)
    failure_code: str | None = Field(default=None, min_length=1, max_length=200)
    raw_provider_result_included: Literal[False] = False

    @model_validator(mode="after")
    def validate_event_payload(self) -> "NodeTransactionEvent":
        if self.status == "budget_reserved" and self.worst_case_cost_yuan is None:
            raise ValueError("预算预留事件必须记录最坏费用上限。")
        if self.status in {"provider_succeeded", "provider_rejected"} and (
            self.actual_cost_yuan is None
            or self.input_tokens is None
            or self.output_tokens is None
            or self.provider_request_id_sha256 is None
        ):
            raise ValueError("Provider 终结事件必须记录用量、费用和请求哈希。")
        if self.status == "provider_succeeded" and self.staged_result is None:
            raise ValueError("Provider 成功结果必须先进入加密暂存制品。")
        if self.status == "provider_rejected" and not self.failure_code:
            raise ValueError("Provider 响应拒绝事件必须记录失败码。")
        if self.status == "checkpoint_committed" and not self.checkpoint_artifact_id:
            raise ValueError("检查点提交事件必须记录加密制品标识。")
        if self.status == "budget_committed" and self.actual_cost_yuan is None:
            raise ValueError("预算结算事件必须记录实际费用。")
        if self.status in {"transaction_failed", "transaction_uncertain"} and not self.failure_code:
            raise ValueError("非成功事务终态必须记录原因码。")
        return self


class NodeTransactionProjection(StrictModel):
    transaction_version: Literal[NODE_TRANSACTION_VERSION] = (
        NODE_TRANSACTION_VERSION
    )
    transaction_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    intent_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    status: Literal[
        "reserved",
        "dispatching",
        "response_staged",
        "checkpoint_committed",
        "committed",
        "failed",
        "uncertain",
    ]
    reservation_active: bool
    reserved_yuan: float = Field(ge=0)
    spent_yuan: float = Field(ge=0)
    checkpoint_committed: bool
    retry_permitted: Literal[False] = False
    automatic_retry_count: Literal[0] = 0


class NodeTransactionDrillCheck(StrictModel):
    check_id: str = Field(min_length=1)
    status: Literal["pass"] = "pass"
    observed_failure_code: str | None = None


class SyntheticNodeTransactionDrillResult(StrictModel):
    drill_version: Literal[NODE_TRANSACTION_DRILL_VERSION] = (
        NODE_TRANSACTION_DRILL_VERSION
    )
    transaction_version: Literal[NODE_TRANSACTION_VERSION] = (
        NODE_TRANSACTION_VERSION
    )
    success_final_status: Literal["committed"] = "committed"
    pre_send_failure_status: Literal["failed"] = "failed"
    rejected_response_status: Literal["failed"] = "failed"
    unknown_result_status: Literal["uncertain"] = "uncertain"
    success_provider_invocation_count: Literal[1] = 1
    pre_send_provider_invocation_count: Literal[0] = 0
    rejected_provider_invocation_count: Literal[1] = 1
    unknown_provider_invocation_count: Literal[1] = 1
    automatic_retry_count: Literal[0] = 0
    simulated_process_restart_count: Literal[2] = 2
    success_checkpoint_node_key: Literal["extract_evidence"] = "extract_evidence"
    success_next_node_key: Literal["match_initial"] = "match_initial"
    simulated_worst_case_reservation_yuan: float = Field(gt=0)
    simulated_success_actual_cost_yuan: float = Field(gt=0)
    simulated_rejected_actual_cost_yuan: float = Field(gt=0)
    simulated_total_spent_yuan: float = Field(gt=0)
    unknown_active_reservation_yuan: float = Field(gt=0)
    success_transaction_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    transaction_journal_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    check_count: Literal[34] = 34
    passed_check_count: Literal[34] = 34
    checks: list[NodeTransactionDrillCheck] = Field(min_length=34, max_length=34)
    response_staged_before_checkpoint: Literal[True] = True
    restart_reused_encrypted_result_without_provider_recall: Literal[True] = True
    checkpoint_commit_idempotent: Literal[True] = True
    budget_commit_idempotent: Literal[True] = True
    pre_send_failure_released_reservation: Literal[True] = True
    rejected_response_charged_without_checkpoint: Literal[True] = True
    unknown_result_kept_reservation_and_blocked_retry: Literal[True] = True
    encrypted_result_plaintext_absent_from_ledger_and_artifact_storage: Literal[True] = True
    isolated_ledger_integrity_verified: Literal[True] = True
    isolated_resources_deleted: Literal[True] = True
    production_eval_ledger_changed: Literal[False] = False
    production_state_artifact_store_changed: Literal[False] = False
    production_budget_changed: Literal[False] = False
    network_called: Literal[False] = False
    model_called: Literal[False] = False
    external_actual_cost_yuan: Literal[0] = 0
    real_model_execution_enabled: Literal[False] = False


class SyntheticTransactionCrash(RuntimeError):
    pass


class LocalNodeProviderFixture:
    """Deterministic local stand-in; it never performs network or model work."""

    def __init__(self) -> None:
        self.invocations: Counter[str] = Counter()

    def invoke(
        self,
        intent: NodeExecutionIntentRecord,
        *,
        response_mode: Literal["valid", "rejected"] = "valid",
    ) -> LocalProviderFixtureResponse:
        binding = intent.binding
        self.invocations[binding.case_id] += 1
        digest = hashlib.sha256(
            f"{intent.intent_id}:{response_mode}".encode("utf-8")
        ).hexdigest()
        return LocalProviderFixtureResponse(
            provider_request_id=f"local-provider-{digest[:24]}",
            output=SyntheticStateObject(
                object_id=f"output:{binding.node_key}",
                object_type=(
                    "accepted_synthetic_graph_node_output"
                    if response_mode == "valid"
                    else "untrusted_provider_output"
                ),
                synthetic_value=(
                    f"M4_5G_ENCRYPTED_PROVIDER_RESULT:{binding.node_key}:{digest}"
                ),
            ),
            input_tokens=LOCAL_PROVIDER_INPUT_TOKENS,
            output_tokens=LOCAL_PROVIDER_OUTPUT_TOKENS,
        )


class NodeExecutionTransactionCoordinator:
    """Durably connects one claimed intent to budget, result and checkpoint."""

    def __init__(
        self,
        *,
        execution_preview: SyntheticSixStepExecutionEnvelopePreview,
        control: NodeExecutionControl,
        executor: SyntheticSingleCaseExecutor,
        ledger: EvalLedgerProtocol,
        provider: LocalNodeProviderFixture,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        if not ledger.persistent or not ledger.verify_integrity():
            raise AgentServiceError(
                "node_transaction_ledger_unavailable",
                "节点事务需要完整性校验通过的持久账本。",
                409,
            )
        self.preview = execution_preview
        self.envelope = execution_preview.envelope
        self.control = control
        self.executor = executor
        self.ledger = ledger
        self.provider = provider
        self.clock = clock or (lambda: datetime.now(timezone.utc))
        self.nodes = {node.node_key: node for node in self.envelope.graph_nodes}

    def execute(
        self,
        *,
        intent: NodeExecutionIntentRecord,
        mode: Literal["success", "pre_send_failure", "rejected_response"] = "success",
        crash_after_provider_success_persisted: bool = False,
        crash_after_provider_invoke_before_persist: bool = False,
    ) -> NodeTransactionProjection:
        self._validate_intent(intent)
        transaction_id = self.transaction_id(intent)
        events = self._journal(intent, transaction_id)
        terminal = self._terminal_projection(events)
        if terminal is not None:
            return terminal
        succeeded = self._event(events, "provider_succeeded")
        if succeeded is not None:
            return self._finish_success(intent, succeeded)
        if self._event(events, "dispatch_started") is not None:
            return self._mark_unknown(intent, transaction_id)

        worst_case_cost = self._worst_case_cost(intent)
        if self._event(events, "budget_reserved") is None:
            if worst_case_cost > self.preview.eval_budget_remaining_yuan + 1e-9:
                raise AgentServiceError(
                    "model_budget_exceeded",
                    "节点最坏费用超过当前 Eval 剩余预算。",
                    409,
                )
            self._record(
                intent,
                transaction_id,
                status="budget_reserved",
                worst_case_cost_yuan=worst_case_cost,
            )
        if mode == "pre_send_failure":
            self._record(
                intent,
                transaction_id,
                status="budget_released",
                worst_case_cost_yuan=worst_case_cost,
            )
            self._record(
                intent,
                transaction_id,
                status="transaction_failed",
                failure_code="synthetic_pre_send_validation_failed",
            )
            return self.recover(intent=intent)

        self._record(intent, transaction_id, status="dispatch_started")
        response = self.provider.invoke(
            intent,
            response_mode=(
                "rejected" if mode == "rejected_response" else "valid"
            ),
        )
        if crash_after_provider_invoke_before_persist:
            raise SyntheticTransactionCrash(
                "synthetic crash after dispatch before response persistence"
            )
        actual_cost = self._actual_cost(response)
        request_hash = hashlib.sha256(
            response.provider_request_id.encode("utf-8")
        ).hexdigest()
        if not self._response_acceptable(intent, response, actual_cost):
            self._record(
                intent,
                transaction_id,
                status="provider_rejected",
                actual_cost_yuan=actual_cost,
                input_tokens=response.input_tokens,
                output_tokens=response.output_tokens,
                provider_request_id_sha256=request_hash,
                failure_code="provider_output_contract_invalid",
            )
            self._commit_budget(intent, transaction_id, actual_cost)
            self._record(
                intent,
                transaction_id,
                status="transaction_failed",
                failure_code="provider_output_contract_invalid",
            )
            return self.recover(intent=intent)

        staged = self.executor.stage_authorized_output(
            authorization=self._commit_authorization(intent, transaction_id),
            output=response.output,
            input_tokens=response.input_tokens,
            output_tokens=response.output_tokens,
            actual_cost_yuan=actual_cost,
        )
        self._record(
            intent,
            transaction_id,
            status="provider_succeeded",
            actual_cost_yuan=actual_cost,
            input_tokens=response.input_tokens,
            output_tokens=response.output_tokens,
            provider_request_id_sha256=request_hash,
            staged_result=staged,
        )
        if crash_after_provider_success_persisted:
            raise SyntheticTransactionCrash(
                "synthetic crash after encrypted response persistence"
            )
        return self._finish_success(
            intent,
            self._event(
                self._journal(intent, transaction_id),
                "provider_succeeded",
            ),
        )

    def recover(
        self,
        *,
        intent: NodeExecutionIntentRecord,
    ) -> NodeTransactionProjection:
        transaction_id = self.transaction_id(intent)
        events = self._journal(intent, transaction_id)
        terminal = self._terminal_projection(events)
        if terminal is not None:
            return terminal
        succeeded = self._event(events, "provider_succeeded")
        if succeeded is not None:
            return self._finish_success(intent, succeeded)
        if self._event(events, "dispatch_started") is not None:
            return self._mark_unknown(intent, transaction_id)
        return self._projection(events, transaction_id, intent.intent_id)

    @staticmethod
    def transaction_id(intent: NodeExecutionIntentRecord) -> str:
        return hashlib.sha256(
            f"{NODE_TRANSACTION_VERSION}:{intent.intent_id}".encode("utf-8")
        ).hexdigest()

    def _validate_intent(self, intent: NodeExecutionIntentRecord) -> None:
        projection = self.control.recover_projection(
            run_id=intent.binding.run_id,
            case_id=intent.binding.case_id,
            intent_id=intent.intent_id,
        )
        if projection.status not in {"claimed", "uncertain"}:
            raise AgentServiceError(
                "node_transaction_intent_not_executable",
                "只有已取得执行权的调用意图才能进入节点事务。",
                409,
            )
        if projection.binding != intent.binding:
            raise AgentServiceError(
                "node_transaction_intent_binding_mismatch",
                "事务调用意图与控制账本绑定不一致。",
                409,
            )

    def _finish_success(
        self,
        intent: NodeExecutionIntentRecord,
        succeeded: NodeTransactionEvent | None,
    ) -> NodeTransactionProjection:
        if succeeded is None or succeeded.staged_result is None:
            raise AgentServiceError(
                "node_transaction_staged_result_missing",
                "Provider 成功事件缺少可认证的加密暂存结果。",
                409,
            )
        transaction_id = self.transaction_id(intent)
        events = self._journal(intent, transaction_id)
        if self._event(events, "checkpoint_committed") is None:
            snapshot = self.executor.commit_staged_result(
                staged=succeeded.staged_result
            )
            self._record(
                intent,
                transaction_id,
                status="checkpoint_committed",
                checkpoint_artifact_id=snapshot.checkpoint.artifact_id,
            )
        actual_cost = succeeded.actual_cost_yuan
        assert actual_cost is not None
        self._commit_budget(intent, transaction_id, actual_cost)
        events = self._journal(intent, transaction_id)
        if self._event(events, "transaction_committed") is None:
            self._record(
                intent,
                transaction_id,
                status="transaction_committed",
                actual_cost_yuan=actual_cost,
            )
        return self.recover(intent=intent)

    def _commit_budget(
        self,
        intent: NodeExecutionIntentRecord,
        transaction_id: str,
        actual_cost_yuan: float,
    ) -> None:
        events = self._journal(intent, transaction_id)
        if self._event(events, "budget_committed") is not None:
            return
        self.ledger.record_budget_adjustment(
            account_id=NODE_TRANSACTION_ACCOUNT_ID,
            adjustment_id=transaction_id,
            actual_cost_yuan=actual_cost_yuan,
            provenance=f"{NODE_TRANSACTION_VERSION}:{intent.intent_id}",
        )
        self._record(
            intent,
            transaction_id,
            status="budget_committed",
            actual_cost_yuan=actual_cost_yuan,
        )

    def _mark_unknown(
        self,
        intent: NodeExecutionIntentRecord,
        transaction_id: str,
    ) -> NodeTransactionProjection:
        control_projection = self.control.recover_projection(
            run_id=intent.binding.run_id,
            case_id=intent.binding.case_id,
            intent_id=intent.intent_id,
        )
        if control_projection.status == "claimed":
            self.control.mark_dispatch_uncertain(intent=intent)
        elif control_projection.status != "uncertain":
            raise AgentServiceError(
                "node_transaction_unknown_control_conflict",
                "未知事务与执行控制终态冲突。",
                409,
            )
        events = self._journal(intent, transaction_id)
        if self._event(events, "transaction_uncertain") is None:
            self._record(
                intent,
                transaction_id,
                status="transaction_uncertain",
                failure_code="provider_result_not_durably_observed",
            )
        return self._projection(
            self._journal(intent, transaction_id),
            transaction_id,
            intent.intent_id,
        )

    def _commit_authorization(
        self,
        intent: NodeExecutionIntentRecord,
        transaction_id: str,
    ) -> SingleCaseNodeCommitAuthorization:
        binding = intent.binding
        return SingleCaseNodeCommitAuthorization(
            transaction_id=transaction_id,
            intent_id=intent.intent_id,
            run_id=binding.run_id,
            case_id=binding.case_id,
            node_key=binding.node_key,
            node_order=binding.node_order,
            source_checkpoint_artifact_id=binding.checkpoint_artifact_id,
            source_checkpoint_state_sha256=binding.checkpoint_state_sha256,
            source_checkpoint_envelope_sha256=(
                binding.checkpoint_artifact_envelope_sha256
            ),
            plan_sha256=binding.plan_sha256,
            execution_envelope_sha256=binding.execution_envelope_sha256,
            component_manifest_sha256=binding.component_manifest_sha256,
            provider_binding_sha256=binding.provider_binding_sha256,
        )

    def _worst_case_cost(self, intent: NodeExecutionIntentRecord) -> float:
        node = self.nodes[intent.binding.node_key]
        return self._cost(
            input_tokens=node.maximum_budgeted_input_tokens,
            output_tokens=node.maximum_output_tokens,
        )

    def _actual_cost(self, response: LocalProviderFixtureResponse) -> float:
        return self._cost(
            input_tokens=response.input_tokens,
            output_tokens=response.output_tokens,
        )

    def _cost(self, *, input_tokens: int, output_tokens: int) -> float:
        return round(
            input_tokens * self.envelope.input_price_yuan_per_1k_tokens / 1000
            + output_tokens * self.envelope.output_price_yuan_per_1k_tokens / 1000,
            6,
        )

    def _response_acceptable(
        self,
        intent: NodeExecutionIntentRecord,
        response: LocalProviderFixtureResponse,
        actual_cost_yuan: float,
    ) -> bool:
        node = self.nodes[intent.binding.node_key]
        return (
            response.output.object_id == f"output:{node.node_key}"
            and response.output.object_type
            == "accepted_synthetic_graph_node_output"
            and response.input_tokens <= node.maximum_budgeted_input_tokens
            and response.output_tokens <= node.maximum_output_tokens
            and actual_cost_yuan <= self._worst_case_cost(intent) + 1e-9
        )

    def _record(
        self,
        intent: NodeExecutionIntentRecord,
        transaction_id: str,
        *,
        status: TransactionEventStatus,
        **updates: object,
    ) -> None:
        if self._event(self._journal(intent, transaction_id), status) is not None:
            return
        event = NodeTransactionEvent(
            transaction_id=transaction_id,
            intent_id=intent.intent_id,
            status=status,
            recorded_at=self.clock(),
            **updates,
        )
        self.ledger.record_node_transaction_event(
            account_id=NODE_TRANSACTION_ACCOUNT_ID,
            provider_binding_sha256=self.envelope.provider_binding_sha256,
            wave_version=NODE_TRANSACTION_DRILL_VERSION,
            plan_sha256=self.envelope.plan_sha256,
            tool=NODE_TRANSACTION_TOOL,
            case_id=intent.binding.case_id,
            run_id=intent.binding.run_id,
            transaction_id=transaction_id,
            transaction_event_id=status,
            transaction_status=status,
            transaction_json=event.model_dump_json(),
        )

    def _journal(
        self,
        intent: NodeExecutionIntentRecord,
        transaction_id: str,
    ) -> list[NodeTransactionEvent]:
        payloads = self.ledger.load_node_transaction_journal(
            account_id=NODE_TRANSACTION_ACCOUNT_ID,
            provider_binding_sha256=self.envelope.provider_binding_sha256,
            wave_version=NODE_TRANSACTION_DRILL_VERSION,
            plan_sha256=self.envelope.plan_sha256,
            tool=NODE_TRANSACTION_TOOL,
            case_id=intent.binding.case_id,
            run_id=intent.binding.run_id,
            transaction_id=transaction_id,
        )
        try:
            events = [
                NodeTransactionEvent.model_validate_json(payload)
                for payload in payloads
            ]
        except ValueError as exc:
            raise AgentServiceError(
                "node_transaction_journal_invalid",
                "节点事务账本包含无效记录。",
                409,
            ) from exc
        if any(
            event.transaction_id != transaction_id
            or event.intent_id != intent.intent_id
            for event in events
        ):
            raise AgentServiceError(
                "node_transaction_journal_binding_mismatch",
                "节点事务账本与调用意图绑定不一致。",
                409,
            )
        return events

    @staticmethod
    def _event(
        events: list[NodeTransactionEvent],
        status: TransactionEventStatus,
    ) -> NodeTransactionEvent | None:
        return next((event for event in events if event.status == status), None)

    def _terminal_projection(
        self,
        events: list[NodeTransactionEvent],
    ) -> NodeTransactionProjection | None:
        if not events:
            return None
        if any(
            event.status
            in {"transaction_committed", "transaction_failed", "transaction_uncertain"}
            for event in events
        ):
            return self._projection(
                events,
                events[0].transaction_id,
                events[0].intent_id,
            )
        return None

    def _projection(
        self,
        events: list[NodeTransactionEvent],
        transaction_id: str,
        intent_id: str,
    ) -> NodeTransactionProjection:
        statuses = [event.status for event in events]
        if "transaction_committed" in statuses:
            status = "committed"
        elif "transaction_failed" in statuses:
            status = "failed"
        elif "transaction_uncertain" in statuses:
            status = "uncertain"
        elif "checkpoint_committed" in statuses:
            status = "checkpoint_committed"
        elif "provider_succeeded" in statuses:
            status = "response_staged"
        elif "dispatch_started" in statuses:
            status = "dispatching"
        else:
            status = "reserved"
        reserved_event = self._event(events, "budget_reserved")
        reservation_closed = any(
            item in statuses for item in {"budget_committed", "budget_released"}
        )
        budget_event = self._event(events, "budget_committed")
        return NodeTransactionProjection(
            transaction_id=transaction_id,
            intent_id=intent_id,
            status=status,
            reservation_active=reserved_event is not None and not reservation_closed,
            reserved_yuan=(
                reserved_event.worst_case_cost_yuan
                if reserved_event is not None and not reservation_closed
                else 0
            ),
            spent_yuan=(
                budget_event.actual_cost_yuan if budget_event is not None else 0
            ),
            checkpoint_committed="checkpoint_committed" in statuses,
        )


def run_synthetic_node_transaction_drill(
    execution_preview: SyntheticSixStepExecutionEnvelopePreview,
) -> SyntheticNodeTransactionDrillResult:
    envelope = execution_preview.envelope
    temporary_root = Path(tempfile.mkdtemp(prefix="jdresume-m4-5g-"))
    artifact_path = temporary_root / "node-transaction-state.sqlite3"
    ledger_path = temporary_root / "node-transaction-ledger.sqlite3"
    checks: list[NodeTransactionDrillCheck] = []
    journal_hash = ""
    success_transaction_id = ""
    success_actual = 0.0
    rejected_actual = 0.0
    worst_reservation = 0.0
    unknown_reservation = 0.0
    total_spent = 0.0

    try:
        vault = CredentialVault(InMemoryCredentialStore())
        artifact_store = EncryptedEvalStateArtifactStore(
            settings=EvalStateArtifactSettings(database_path=artifact_path),
            vault=vault,
        )
        ledger = SqliteEvalLedger(
            settings=EvalLedgerSettings(database_path=ledger_path),
            budget_account_id=NODE_TRANSACTION_ACCOUNT_ID,
        )
        provider = LocalNodeProviderFixture()

        def components() -> tuple[
            SyntheticSingleCaseExecutor,
            NodeExecutionControl,
            NodeExecutionTransactionCoordinator,
        ]:
            executor = SyntheticSingleCaseExecutor(
                execution_preview=execution_preview,
                artifact_store=artifact_store,
                ledger=ledger,
            )
            control = NodeExecutionControl(
                execution_preview=execution_preview,
                ledger=ledger,
                artifact_store=artifact_store,
            )
            coordinator = NodeExecutionTransactionCoordinator(
                execution_preview=execution_preview,
                control=control,
                executor=executor,
                ledger=ledger,
                provider=provider,
            )
            return executor, control, coordinator

        intents: list[NodeExecutionIntentRecord] = []
        snapshots = []
        for index, case_id in enumerate(envelope.selected_shard.case_ids):
            executor, control, _coordinator = components()
            run_id = f"m4-5g-{index + 1}-{uuid.uuid4()}"
            snapshot = executor.advance_one(run_id=run_id, case_id=case_id)
            token = control.prepare_token(snapshot=snapshot)
            intent = control.authorize(
                execution_token=token.execution_token,
                snapshot=snapshot,
            )
            intents.append(intent)
            snapshots.append(snapshot)
        checks.append(NodeTransactionDrillCheck(check_id="all_intents_checkpoint_bound"))

        success_intent = intents[0]
        success_transaction_id = NodeExecutionTransactionCoordinator.transaction_id(
            success_intent
        )
        _, _, success_coordinator = components()
        worst_reservation = success_coordinator._worst_case_cost(success_intent)
        try:
            success_coordinator.execute(
                intent=success_intent,
                crash_after_provider_success_persisted=True,
            )
        except SyntheticTransactionCrash:
            pass
        success_events = success_coordinator._journal(
            success_intent,
            success_transaction_id,
        )
        if [event.status for event in success_events][:3] != [
            "budget_reserved",
            "dispatch_started",
            "provider_succeeded",
        ]:
            raise AgentServiceError(
                "node_transaction_success_order_invalid",
                "成功事务没有按预留、发送、加密暂存顺序记录。",
                500,
            )
        checks.extend(
            [
                NodeTransactionDrillCheck(check_id="success_budget_reserved_first"),
                NodeTransactionDrillCheck(check_id="success_dispatch_after_reservation"),
                NodeTransactionDrillCheck(check_id="success_response_encrypted_before_checkpoint"),
                NodeTransactionDrillCheck(check_id="crash_preserved_staged_response"),
            ]
        )
        calls_before_restart = provider.invocations[success_intent.binding.case_id]
        success_executor, _, success_restarted = components()
        success_projection = success_restarted.recover(intent=success_intent)
        if provider.invocations[success_intent.binding.case_id] != calls_before_restart:
            raise AgentServiceError(
                "node_transaction_recovery_recalled_provider",
                "恢复事务错误地重新调用了 Provider。",
                500,
            )
        checks.append(NodeTransactionDrillCheck(check_id="restart_no_provider_recall"))
        if success_projection.status != "committed":
            raise AgentServiceError(
                "node_transaction_success_not_committed",
                "恢复后成功事务没有进入提交终态。",
                500,
            )
        checks.append(NodeTransactionDrillCheck(check_id="success_transaction_committed"))
        success_snapshot = success_executor.recover(
            run_id=success_intent.binding.run_id,
            case_id=success_intent.binding.case_id,
        )
        if (
            success_snapshot.checkpoint.node_key != "extract_evidence"
            or success_snapshot.next_node_keys != ["match_initial"]
            or success_snapshot.completed_node_keys
            != ["extract_requirements", "extract_evidence"]
        ):
            raise AgentServiceError(
                "node_transaction_checkpoint_projection_invalid",
                "成功事务没有且仅推进已授权节点。",
                500,
            )
        checks.extend(
            [
                NodeTransactionDrillCheck(check_id="staged_checkpoint_committed"),
                NodeTransactionDrillCheck(check_id="exactly_one_node_advanced"),
            ]
        )
        success_actual = success_projection.spent_yuan
        spent_before_repeat = ledger.total_spent_yuan(NODE_TRANSACTION_ACCOUNT_ID)
        success_repeat = success_restarted.recover(intent=success_intent)
        if (
            success_repeat != success_projection
            or ledger.total_spent_yuan(NODE_TRANSACTION_ACCOUNT_ID)
            != spent_before_repeat
            or provider.invocations[success_intent.binding.case_id] != 1
        ):
            raise AgentServiceError(
                "node_transaction_recovery_not_idempotent",
                "重复恢复改变了调用、费用或事务投影。",
                500,
            )
        checks.extend(
            [
                NodeTransactionDrillCheck(check_id="checkpoint_commit_idempotent"),
                NodeTransactionDrillCheck(check_id="budget_commit_idempotent"),
                NodeTransactionDrillCheck(check_id="repeat_recovery_idempotent"),
            ]
        )

        pre_intent = intents[1]
        pre_checkpoint = snapshots[1].checkpoint
        pre_executor, _, pre_coordinator = components()
        pre_projection = pre_coordinator.execute(
            intent=pre_intent,
            mode="pre_send_failure",
        )
        if provider.invocations[pre_intent.binding.case_id] != 0:
            raise AgentServiceError(
                "node_transaction_pre_send_called_provider",
                "发送前失败路径错误调用了 Provider。",
                500,
            )
        pre_recovered = pre_executor.recover(
            run_id=pre_intent.binding.run_id,
            case_id=pre_intent.binding.case_id,
        )
        if (
            pre_projection.status != "failed"
            or pre_projection.reservation_active
            or pre_projection.spent_yuan != 0
            or pre_recovered.checkpoint != pre_checkpoint
        ):
            raise AgentServiceError(
                "node_transaction_pre_send_compensation_failed",
                "发送前失败没有释放预留并保持旧检查点。",
                500,
            )
        checks.extend(
            [
                NodeTransactionDrillCheck(check_id="pre_send_reservation_created"),
                NodeTransactionDrillCheck(check_id="pre_send_provider_not_called"),
                NodeTransactionDrillCheck(check_id="pre_send_reservation_released"),
                NodeTransactionDrillCheck(check_id="pre_send_zero_charge"),
                NodeTransactionDrillCheck(check_id="pre_send_checkpoint_preserved"),
                NodeTransactionDrillCheck(check_id="pre_send_failure_terminal"),
            ]
        )

        rejected_intent = intents[2]
        rejected_checkpoint = snapshots[2].checkpoint
        rejected_executor, _, rejected_coordinator = components()
        rejected_projection = rejected_coordinator.execute(
            intent=rejected_intent,
            mode="rejected_response",
        )
        rejected_actual = rejected_projection.spent_yuan
        rejected_recovered = rejected_executor.recover(
            run_id=rejected_intent.binding.run_id,
            case_id=rejected_intent.binding.case_id,
        )
        if (
            provider.invocations[rejected_intent.binding.case_id] != 1
            or rejected_projection.status != "failed"
            or rejected_projection.reservation_active
            or rejected_projection.spent_yuan <= 0
            or rejected_projection.checkpoint_committed
            or rejected_recovered.checkpoint != rejected_checkpoint
        ):
            raise AgentServiceError(
                "node_transaction_rejected_response_boundary_failed",
                "不合格响应没有正确记费并保持旧检查点。",
                500,
            )
        checks.extend(
            [
                NodeTransactionDrillCheck(check_id="rejected_provider_called_once"),
                NodeTransactionDrillCheck(check_id="rejected_output_not_staged"),
                NodeTransactionDrillCheck(check_id="rejected_actual_cost_committed"),
                NodeTransactionDrillCheck(check_id="rejected_reservation_closed"),
                NodeTransactionDrillCheck(check_id="rejected_checkpoint_preserved"),
                NodeTransactionDrillCheck(check_id="rejected_failure_terminal"),
            ]
        )

        unknown_intent = intents[3]
        unknown_checkpoint = snapshots[3].checkpoint
        unknown_executor, _, unknown_coordinator = components()
        try:
            unknown_coordinator.execute(
                intent=unknown_intent,
                crash_after_provider_invoke_before_persist=True,
            )
        except SyntheticTransactionCrash:
            pass
        unknown_calls_before = provider.invocations[unknown_intent.binding.case_id]
        unknown_executor, unknown_control, unknown_restarted = components()
        unknown_projection = unknown_restarted.recover(intent=unknown_intent)
        unknown_reservation = unknown_projection.reserved_yuan
        unknown_control_projection = unknown_control.recover_projection(
            run_id=unknown_intent.binding.run_id,
            case_id=unknown_intent.binding.case_id,
            intent_id=unknown_intent.intent_id,
        )
        unknown_recovered = unknown_executor.recover(
            run_id=unknown_intent.binding.run_id,
            case_id=unknown_intent.binding.case_id,
        )
        if (
            provider.invocations[unknown_intent.binding.case_id]
            != unknown_calls_before
            or unknown_projection.status != "uncertain"
            or not unknown_projection.reservation_active
            or unknown_control_projection.status != "uncertain"
            or unknown_recovered.checkpoint != unknown_checkpoint
        ):
            raise AgentServiceError(
                "node_transaction_unknown_boundary_failed",
                "未知结果没有锁定预留、保持检查点并阻断重调。",
                500,
            )
        checks.extend(
            [
                NodeTransactionDrillCheck(check_id="unknown_provider_called_once"),
                NodeTransactionDrillCheck(check_id="unknown_restart_no_provider_recall"),
                NodeTransactionDrillCheck(check_id="unknown_reservation_held"),
                NodeTransactionDrillCheck(check_id="unknown_checkpoint_preserved"),
                NodeTransactionDrillCheck(check_id="unknown_control_projection_uncertain"),
                NodeTransactionDrillCheck(check_id="unknown_automatic_retry_zero"),
            ]
        )

        plaintext_marker = b"M4_5G_ENCRYPTED_PROVIDER_RESULT"
        if plaintext_marker in artifact_path.read_bytes() or plaintext_marker in ledger_path.read_bytes():
            raise AgentServiceError(
                "node_transaction_plaintext_persisted",
                "Provider 结果明文出现在账本或加密制品存储中。",
                500,
            )
        checks.append(NodeTransactionDrillCheck(check_id="provider_plaintext_not_persisted"))
        if not ledger.verify_integrity():
            raise AgentServiceError(
                "node_transaction_ledger_integrity_failed",
                "节点事务账本哈希链校验失败。",
                500,
            )
        checks.append(NodeTransactionDrillCheck(check_id="ledger_hash_chain_verified"))
        total_spent = ledger.total_spent_yuan(NODE_TRANSACTION_ACCOUNT_ID)
        if abs(total_spent - round(success_actual + rejected_actual, 6)) > 1e-9:
            raise AgentServiceError(
                "node_transaction_budget_projection_mismatch",
                "隔离账本实际费用与两个已知 Provider 结果不一致。",
                500,
            )
        checks.append(NodeTransactionDrillCheck(check_id="isolated_budget_projection_exact"))
        journal_material = []
        for intent in intents:
            transaction_id = NodeExecutionTransactionCoordinator.transaction_id(intent)
            journal_material.extend(
                event.model_dump(mode="json")
                for event in unknown_restarted._journal(intent, transaction_id)
            )
        journal_hash = hashlib.sha256(
            json.dumps(
                journal_material,
                ensure_ascii=False,
                separators=(",", ":"),
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest()
        checks.append(NodeTransactionDrillCheck(check_id="transaction_journal_bound"))
        if len(checks) != 34:
            raise AgentServiceError(
                "node_transaction_check_count_changed",
                "节点事务演练检查数量与版本合同不一致。",
                500,
            )
    finally:
        shutil.rmtree(temporary_root, ignore_errors=True)

    if temporary_root.exists():
        raise AgentServiceError(
            "node_transaction_cleanup_failed",
            "节点事务演练临时资源没有清理完成。",
            500,
        )
    return SyntheticNodeTransactionDrillResult(
        simulated_worst_case_reservation_yuan=worst_reservation,
        simulated_success_actual_cost_yuan=success_actual,
        simulated_rejected_actual_cost_yuan=rejected_actual,
        simulated_total_spent_yuan=total_spent,
        unknown_active_reservation_yuan=unknown_reservation,
        success_transaction_id=success_transaction_id,
        transaction_journal_sha256=journal_hash,
        checks=checks,
    )

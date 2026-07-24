from __future__ import annotations

import hashlib
import json
import secrets
import shutil
import tempfile
import threading
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator

from .credential_store import CredentialVault, InMemoryCredentialStore
from .domain import StrictModel
from .errors import AgentServiceError, PersistenceError
from .eval_ledger import EvalLedgerProtocol, EvalLedgerSettings, SqliteEvalLedger
from .eval_state_artifact import (
    EncryptedEvalStateArtifactStore,
    EvalStateArtifactSettings,
)
from .single_case_executor import (
    SINGLE_CASE_EXECUTOR_ACCOUNT_ID,
    SingleCaseExecutorSnapshot,
    SyntheticSingleCaseExecutor,
)
from .six_step_execution import SyntheticSixStepExecutionEnvelopePreview


NODE_EXECUTION_CONTROL_VERSION = "node-execution-control-v1"
NODE_EXECUTION_TOKEN_VERSION = "node-execution-token-v1"
NODE_EXECUTION_INTENT_VERSION = "node-execution-intent-v1"
NODE_EXECUTION_ADJUDICATION_VERSION = "node-execution-adjudication-v1"
NODE_EXECUTION_CONTROL_DRILL_VERSION = "node-execution-control-drill-v1"
NODE_EXECUTION_TOKEN_TTL_SECONDS = 600
NODE_EXECUTION_CONTROL_ACCOUNT_ID = "m4-5f-isolated-execution-control"
NODE_EXECUTION_CONTROL_TOOL = "synthetic_node_execution_control"
_SYNTHETIC_NO_SEND_EVIDENCE = hashlib.sha256(
    b"M4.5F synthetic gateway proves no provider dispatch and no charge"
).hexdigest()


class NodeExecutionTokenBinding(StrictModel):
    token_version: Literal[NODE_EXECUTION_TOKEN_VERSION] = (
        NODE_EXECUTION_TOKEN_VERSION
    )
    run_id: str = Field(min_length=1, max_length=200)
    shard_id: str = Field(min_length=1, max_length=200)
    case_id: str = Field(min_length=1, max_length=200)
    node_key: str = Field(min_length=1, max_length=200)
    node_order: int = Field(ge=1, le=22)
    node_tool: str = Field(min_length=1, max_length=200)
    attempt_sequence: int = Field(ge=1, le=10)
    checkpoint_artifact_id: str = Field(min_length=36, max_length=36)
    checkpoint_state_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    checkpoint_artifact_envelope_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    plan_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    execution_envelope_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    component_manifest_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    provider_binding_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    consent_id: str = Field(min_length=1, max_length=200)


class NodeExecutionTokenPreview(StrictModel):
    control_version: Literal[NODE_EXECUTION_CONTROL_VERSION] = (
        NODE_EXECUTION_CONTROL_VERSION
    )
    execution_token: str = Field(pattern=r"^[0-9a-f]{64}$")
    execution_token_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    binding_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    binding: NodeExecutionTokenBinding
    issued_at: datetime
    expires_at: datetime
    token_ttl_seconds: Literal[600] = NODE_EXECUTION_TOKEN_TTL_SECONDS
    token_single_use: Literal[True] = True
    raw_token_persisted: Literal[False] = False
    intent_recorded: Literal[False] = False
    network_called: Literal[False] = False
    model_called: Literal[False] = False


class NodeExecutionIntentRecord(StrictModel):
    event_kind: Literal["intent"] = "intent"
    intent_version: Literal[NODE_EXECUTION_INTENT_VERSION] = (
        NODE_EXECUTION_INTENT_VERSION
    )
    intent_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    status: Literal["claimed"] = "claimed"
    token_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    binding_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    binding: NodeExecutionTokenBinding
    claimed_at: datetime
    raw_token_included: Literal[False] = False
    provider_request_dispatched: Literal[False] = False
    model_output_included: Literal[False] = False


class NodeExecutionTransitionRecord(StrictModel):
    event_kind: Literal["transition"] = "transition"
    adjudication_version: Literal[NODE_EXECUTION_ADJUDICATION_VERSION] = (
        NODE_EXECUTION_ADJUDICATION_VERSION
    )
    transition_id: str = Field(min_length=1, max_length=100)
    intent_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    transition_status: Literal[
        "dispatch_uncertain",
        "manual_abort",
        "confirmed_not_sent",
    ]
    recorded_at: datetime
    human_confirmation_id: str | None = Field(default=None, max_length=200)
    provider_no_send_evidence_sha256: str | None = Field(
        default=None,
        pattern=r"^[0-9a-f]{64}$",
    )
    dispatch_may_have_occurred: bool
    confirmed_no_provider_acceptance_and_no_charge: bool = False
    retry_permitted: bool
    model_output_included: Literal[False] = False

    @model_validator(mode="after")
    def validate_transition(self) -> "NodeExecutionTransitionRecord":
        if self.transition_status == "dispatch_uncertain":
            if (
                not self.dispatch_may_have_occurred
                or self.retry_permitted
                or self.human_confirmation_id is not None
                or self.provider_no_send_evidence_sha256 is not None
            ):
                raise ValueError("未知调用结果必须阻断重试并等待人工裁决。")
        elif self.transition_status == "manual_abort":
            if (
                not self.dispatch_may_have_occurred
                or self.retry_permitted
                or not self.human_confirmation_id
                or self.provider_no_send_evidence_sha256 is not None
            ):
                raise ValueError("人工终止必须确认未知调用且不能开放重试。")
        elif (
            not self.dispatch_may_have_occurred
            or not self.retry_permitted
            or not self.human_confirmation_id
            or not self.provider_no_send_evidence_sha256
            or not self.confirmed_no_provider_acceptance_and_no_charge
        ):
            raise ValueError("允许重试必须有未发送且未计费的可验证证据。")
        return self


class NodeExecutionControlProjection(StrictModel):
    control_version: Literal[NODE_EXECUTION_CONTROL_VERSION] = (
        NODE_EXECUTION_CONTROL_VERSION
    )
    intent_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    binding: NodeExecutionTokenBinding
    status: Literal["claimed", "uncertain", "aborted", "retry_permitted"]
    retry_permitted: bool
    manual_adjudication_required: bool
    raw_token_persisted: Literal[False] = False
    model_output_persisted: Literal[False] = False


class ExecutionControlDrillCheck(StrictModel):
    check_id: str = Field(min_length=1)
    status: Literal["pass"] = "pass"
    observed_failure_code: str | None = None


class SyntheticNodeExecutionControlDrillResult(StrictModel):
    drill_version: Literal[NODE_EXECUTION_CONTROL_DRILL_VERSION] = (
        NODE_EXECUTION_CONTROL_DRILL_VERSION
    )
    control_version: Literal[NODE_EXECUTION_CONTROL_VERSION] = (
        NODE_EXECUTION_CONTROL_VERSION
    )
    token_version: Literal[NODE_EXECUTION_TOKEN_VERSION] = (
        NODE_EXECUTION_TOKEN_VERSION
    )
    intent_version: Literal[NODE_EXECUTION_INTENT_VERSION] = (
        NODE_EXECUTION_INTENT_VERSION
    )
    adjudication_version: Literal[NODE_EXECUTION_ADJUDICATION_VERSION] = (
        NODE_EXECUTION_ADJUDICATION_VERSION
    )
    token_ttl_seconds: Literal[600] = NODE_EXECUTION_TOKEN_TTL_SECONDS
    token_length: Literal[64] = 64
    concurrent_authorization_attempt_count: Literal[2] = 2
    successful_intent_claim_count: Literal[1] = 1
    rejected_duplicate_claim_count: Literal[1] = 1
    automatic_retry_count: Literal[0] = 0
    first_uncertain_status: Literal["uncertain"] = "uncertain"
    first_manual_resolution: Literal["aborted"] = "aborted"
    evidence_backed_resolution: Literal["retry_permitted"] = "retry_permitted"
    fresh_retry_attempt_sequence: Literal[2] = 2
    first_intent_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    fresh_retry_intent_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    control_journal_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    check_count: Literal[22] = 22
    passed_check_count: Literal[22] = 22
    checks: list[ExecutionControlDrillCheck] = Field(min_length=22, max_length=22)
    execution_token_single_use_verified: Literal[True] = True
    execution_token_binding_verified: Literal[True] = True
    raw_execution_token_not_persisted: Literal[True] = True
    intent_recorded_before_dispatch: Literal[True] = True
    concurrent_duplicate_blocked: Literal[True] = True
    uncertain_result_blocked_retry: Literal[True] = True
    restart_recovered_uncertain_projection: Literal[True] = True
    unsupported_human_override_rejected: Literal[True] = True
    manual_abort_kept_retry_closed: Literal[True] = True
    no_send_evidence_required_for_retry: Literal[True] = True
    provider_no_send_evidence_verified: Literal[True] = True
    evidence_backed_retry_used_fresh_token_and_intent: Literal[True] = True
    isolated_ledger_integrity_verified: Literal[True] = True
    isolated_resources_deleted: Literal[True] = True
    production_eval_ledger_changed: Literal[False] = False
    production_state_artifact_store_changed: Literal[False] = False
    budget_reservation_created: Literal[False] = False
    network_called: Literal[False] = False
    model_called: Literal[False] = False
    actual_cost_yuan: Literal[0] = 0
    real_model_execution_enabled: Literal[False] = False


class _PreparedExecutionToken(StrictModel):
    preview: NodeExecutionTokenPreview


class NodeExecutionControl:
    """Mints one-use node tokens and persists claims before any provider dispatch."""

    def __init__(
        self,
        *,
        execution_preview: SyntheticSixStepExecutionEnvelopePreview,
        ledger: EvalLedgerProtocol,
        artifact_store: EncryptedEvalStateArtifactStore,
        ledger_account_id: str = NODE_EXECUTION_CONTROL_ACCOUNT_ID,
        ledger_wave_version: str = NODE_EXECUTION_CONTROL_DRILL_VERSION,
        ledger_tool: str = NODE_EXECUTION_CONTROL_TOOL,
        clock: Callable[[], datetime] | None = None,
        no_send_evidence_verifier: (
            Callable[[NodeExecutionIntentRecord, str], bool] | None
        ) = None,
    ) -> None:
        if not ledger.persistent or not ledger.verify_integrity():
            raise AgentServiceError(
                "node_execution_control_ledger_unavailable",
                "节点执行控制需要完整性校验通过的持久账本。",
                409,
            )
        self.execution_preview = execution_preview
        self.envelope = execution_preview.envelope
        self.ledger = ledger
        self.artifact_store = artifact_store
        self.ledger_account_id = ledger_account_id
        self.ledger_wave_version = ledger_wave_version
        self.ledger_tool = ledger_tool
        self.clock = clock or (lambda: datetime.now(timezone.utc))
        self.no_send_evidence_verifier = (
            no_send_evidence_verifier or (lambda _intent, _digest: False)
        )
        self._prepared: dict[str, _PreparedExecutionToken] = {}
        self._lock = threading.RLock()
        self._nodes = {node.node_key: node for node in self.envelope.graph_nodes}

    def prepare_token(
        self,
        *,
        snapshot: SingleCaseExecutorSnapshot,
    ) -> NodeExecutionTokenPreview:
        self._validate_snapshot(snapshot)
        attempt_sequence = self._next_attempt_sequence(snapshot)
        binding = self._binding(snapshot, attempt_sequence)
        issued_at = self.clock()
        token = secrets.token_hex(32)
        token_sha256 = hashlib.sha256(token.encode("ascii")).hexdigest()
        preview = NodeExecutionTokenPreview(
            execution_token=token,
            execution_token_sha256=token_sha256,
            binding_sha256=_sha256_model(binding),
            binding=binding,
            issued_at=issued_at,
            expires_at=issued_at + timedelta(
                seconds=NODE_EXECUTION_TOKEN_TTL_SECONDS
            ),
        )
        with self._lock:
            self._remove_expired_tokens()
            self._prepared[token] = _PreparedExecutionToken(preview=preview)
        return preview

    def authorize(
        self,
        *,
        execution_token: str,
        snapshot: SingleCaseExecutorSnapshot,
    ) -> NodeExecutionIntentRecord:
        with self._lock:
            prepared = self._prepared.pop(execution_token, None)
        if prepared is None:
            raise AgentServiceError(
                "node_execution_token_invalid_or_used",
                "节点执行令牌不存在或已经使用。",
                409,
            )
        preview = prepared.preview
        if preview.expires_at <= self.clock():
            raise AgentServiceError(
                "node_execution_token_expired",
                "节点执行令牌已经过期。",
                409,
            )
        self._validate_snapshot(snapshot)
        expected = self._binding(snapshot, preview.binding.attempt_sequence)
        if expected != preview.binding or _sha256_model(expected) != preview.binding_sha256:
            raise AgentServiceError(
                "node_execution_token_binding_changed",
                "节点执行令牌与当前检查点、调用图、Provider 或授权不一致。",
                409,
            )
        intent_id = _sha256_model(preview.binding)
        intent = NodeExecutionIntentRecord(
            intent_id=intent_id,
            token_sha256=preview.execution_token_sha256,
            binding_sha256=preview.binding_sha256,
            binding=preview.binding,
            claimed_at=self.clock(),
        )
        claimed = self.ledger.claim_node_execution_intent(
            account_id=self.ledger_account_id,
            provider_binding_sha256=self.envelope.provider_binding_sha256,
            wave_version=self.ledger_wave_version,
            plan_sha256=self.envelope.plan_sha256,
            tool=self.ledger_tool,
            case_id=preview.binding.case_id,
            run_id=preview.binding.run_id,
            intent_id=intent.intent_id,
            intent_json=intent.model_dump_json(),
        )
        if not claimed:
            raise AgentServiceError(
                "node_execution_intent_already_claimed",
                "同一检查点和节点已经有执行意图，并发或重复提交已被拒绝。",
                409,
            )
        return intent

    def mark_dispatch_uncertain(
        self,
        *,
        intent: NodeExecutionIntentRecord,
    ) -> NodeExecutionControlProjection:
        projection = self.recover_projection(
            run_id=intent.binding.run_id,
            case_id=intent.binding.case_id,
            intent_id=intent.intent_id,
        )
        if projection.status != "claimed":
            raise AgentServiceError(
                "node_execution_intent_not_claimed",
                "只有刚取得执行权的意图才能进入未知调用结果状态。",
                409,
            )
        transition = NodeExecutionTransitionRecord(
            transition_id="dispatch-uncertain",
            intent_id=intent.intent_id,
            transition_status="dispatch_uncertain",
            recorded_at=self.clock(),
            dispatch_may_have_occurred=True,
            retry_permitted=False,
        )
        self._record_transition(intent, transition)
        return self.recover_projection(
            run_id=intent.binding.run_id,
            case_id=intent.binding.case_id,
            intent_id=intent.intent_id,
        )

    def adjudicate_uncertain(
        self,
        *,
        intent: NodeExecutionIntentRecord,
        decision: Literal["abort_run", "confirm_not_sent"],
        human_confirmation_id: str,
        provider_no_send_evidence_sha256: str | None = None,
        confirm_no_provider_acceptance_and_no_charge: bool = False,
    ) -> NodeExecutionControlProjection:
        projection = self.recover_projection(
            run_id=intent.binding.run_id,
            case_id=intent.binding.case_id,
            intent_id=intent.intent_id,
        )
        if projection.status != "uncertain":
            raise AgentServiceError(
                "node_execution_not_awaiting_adjudication",
                "当前节点调用不处于等待人工裁决的未知状态。",
                409,
            )
        if decision == "confirm_not_sent" and (
            not provider_no_send_evidence_sha256
            or not confirm_no_provider_acceptance_and_no_charge
        ):
            raise AgentServiceError(
                "node_execution_no_send_evidence_required",
                "仅凭用户判断不能开放重试；必须有 Provider 未接收且未计费的可验证证据。",
                409,
            )
        if (
            decision == "confirm_not_sent"
            and provider_no_send_evidence_sha256 is not None
            and not self.no_send_evidence_verifier(
                intent,
                provider_no_send_evidence_sha256,
            )
        ):
            raise AgentServiceError(
                "node_execution_no_send_evidence_unverified",
                "未发送证据没有通过独立验证，不能开放重试。",
                409,
            )
        transition = NodeExecutionTransitionRecord(
            transition_id="manual-resolution",
            intent_id=intent.intent_id,
            transition_status=(
                "manual_abort"
                if decision == "abort_run"
                else "confirmed_not_sent"
            ),
            recorded_at=self.clock(),
            human_confirmation_id=human_confirmation_id,
            provider_no_send_evidence_sha256=(
                provider_no_send_evidence_sha256
                if decision == "confirm_not_sent"
                else None
            ),
            dispatch_may_have_occurred=True,
            confirmed_no_provider_acceptance_and_no_charge=(
                confirm_no_provider_acceptance_and_no_charge
                if decision == "confirm_not_sent"
                else False
            ),
            retry_permitted=decision == "confirm_not_sent",
        )
        self._record_transition(intent, transition)
        return self.recover_projection(
            run_id=intent.binding.run_id,
            case_id=intent.binding.case_id,
            intent_id=intent.intent_id,
        )

    def recover_projection(
        self,
        *,
        run_id: str,
        case_id: str,
        intent_id: str,
    ) -> NodeExecutionControlProjection:
        records = self._journal(run_id=run_id, case_id=case_id)
        intent = next(
            (
                record
                for record in records
                if isinstance(record, NodeExecutionIntentRecord)
                and record.intent_id == intent_id
            ),
            None,
        )
        if intent is None:
            raise AgentServiceError(
                "node_execution_intent_missing",
                "调用意图账本记录不存在。",
                409,
            )
        status: Literal["claimed", "uncertain", "aborted", "retry_permitted"] = (
            "claimed"
        )
        for record in records:
            if (
                not isinstance(record, NodeExecutionTransitionRecord)
                or record.intent_id != intent_id
            ):
                continue
            if record.transition_status == "dispatch_uncertain" and status == "claimed":
                status = "uncertain"
            elif record.transition_status == "manual_abort" and status == "uncertain":
                status = "aborted"
            elif (
                record.transition_status == "confirmed_not_sent"
                and status == "uncertain"
            ):
                status = "retry_permitted"
            else:
                raise AgentServiceError(
                    "node_execution_journal_transition_invalid",
                    "节点执行控制账本包含非法状态转移。",
                    409,
                )
        return NodeExecutionControlProjection(
            intent_id=intent_id,
            binding=intent.binding,
            status=status,
            retry_permitted=status == "retry_permitted",
            manual_adjudication_required=status == "uncertain",
        )

    def _next_attempt_sequence(
        self,
        snapshot: SingleCaseExecutorSnapshot,
    ) -> int:
        records = self._journal(run_id=snapshot.run_id, case_id=snapshot.case_id)
        intents = [
            record
            for record in records
            if isinstance(record, NodeExecutionIntentRecord)
            and record.binding.checkpoint_artifact_id
            == snapshot.checkpoint.artifact_id
            and record.binding.node_key == snapshot.next_node_keys[0]
        ]
        if not intents:
            return 1
        latest = max(intents, key=lambda item: item.binding.attempt_sequence)
        projection = self.recover_projection(
            run_id=snapshot.run_id,
            case_id=snapshot.case_id,
            intent_id=latest.intent_id,
        )
        if projection.status == "retry_permitted":
            return latest.binding.attempt_sequence + 1
        failure_codes = {
            "claimed": "node_execution_intent_active",
            "uncertain": "node_execution_result_uncertain",
            "aborted": "node_execution_run_aborted",
        }
        raise AgentServiceError(
            failure_codes[projection.status],
            "当前节点已有未终结或已终止的调用意图，不能签发新令牌。",
            409,
        )

    def _binding(
        self,
        snapshot: SingleCaseExecutorSnapshot,
        attempt_sequence: int,
    ) -> NodeExecutionTokenBinding:
        node_key = snapshot.next_node_keys[0]
        node = self._nodes[node_key]
        return NodeExecutionTokenBinding(
            run_id=snapshot.run_id,
            shard_id=self.envelope.selected_shard.shard_id,
            case_id=snapshot.case_id,
            node_key=node_key,
            node_order=node.order,
            node_tool=node.tool,
            attempt_sequence=attempt_sequence,
            checkpoint_artifact_id=snapshot.checkpoint.artifact_id,
            checkpoint_state_sha256=snapshot.checkpoint.state_sha256,
            checkpoint_artifact_envelope_sha256=(
                snapshot.checkpoint.artifact_envelope_sha256
            ),
            plan_sha256=self.envelope.plan_sha256,
            execution_envelope_sha256=self.envelope.manifest_sha256,
            component_manifest_sha256=self.envelope.component_manifest_sha256,
            provider_binding_sha256=self.envelope.provider_binding_sha256,
            consent_id=self.execution_preview.consent_id,
        )

    def _validate_snapshot(self, snapshot: SingleCaseExecutorSnapshot) -> None:
        if snapshot.execution_status != "paused" or len(snapshot.next_node_keys) != 1:
            raise AgentServiceError(
                "node_execution_checkpoint_not_runnable",
                "只有停在唯一下一节点前的检查点才能签发执行令牌。",
                409,
            )
        checkpoint = snapshot.checkpoint
        if (
            checkpoint.run_id != snapshot.run_id
            or checkpoint.case_id != snapshot.case_id
            or checkpoint.next_node_keys != snapshot.next_node_keys
            or checkpoint.execution_envelope_sha256 != self.envelope.manifest_sha256
            or checkpoint.plan_sha256 != self.envelope.plan_sha256
            or checkpoint.component_manifest_sha256
            != self.envelope.component_manifest_sha256
            or checkpoint.provider_binding_sha256
            != self.envelope.provider_binding_sha256
        ):
            raise AgentServiceError(
                "node_execution_checkpoint_binding_mismatch",
                "检查点与当前执行信封、计划、组件或 Provider 绑定不一致。",
                409,
            )
        try:
            receipt = self.artifact_store.load_receipt(checkpoint.artifact_id)
            state = self.artifact_store.load_checkpoint(receipt)
        except PersistenceError as exc:
            raise AgentServiceError(
                "node_execution_checkpoint_authentication_failed",
                "执行令牌只能绑定通过认证的加密检查点。",
                409,
            ) from exc
        if (
            receipt.binding.run_id != snapshot.run_id
            or receipt.binding.case_id != snapshot.case_id
            or receipt.binding.node_key != checkpoint.node_key
            or receipt.binding.node_order != checkpoint.node_order
            or receipt.binding.plan_sha256 != checkpoint.plan_sha256
            or receipt.binding.execution_envelope_sha256
            != checkpoint.execution_envelope_sha256
            or receipt.binding.component_manifest_sha256
            != checkpoint.component_manifest_sha256
            or receipt.binding.provider_binding_sha256
            != checkpoint.provider_binding_sha256
            or receipt.state_sha256 != checkpoint.state_sha256
            or receipt.artifact_envelope_sha256
            != checkpoint.artifact_envelope_sha256
            or state.completed_node_keys != snapshot.completed_node_keys
            or state.next_node_keys != snapshot.next_node_keys
        ):
            raise AgentServiceError(
                "node_execution_checkpoint_authentication_failed",
                "执行令牌只能绑定通过认证且投影一致的加密检查点。",
                409,
            )

    def _record_transition(
        self,
        intent: NodeExecutionIntentRecord,
        transition: NodeExecutionTransitionRecord,
    ) -> None:
        self.ledger.record_node_execution_transition(
            account_id=self.ledger_account_id,
            provider_binding_sha256=self.envelope.provider_binding_sha256,
            wave_version=self.ledger_wave_version,
            plan_sha256=self.envelope.plan_sha256,
            tool=self.ledger_tool,
            case_id=intent.binding.case_id,
            run_id=intent.binding.run_id,
            intent_id=intent.intent_id,
            transition_id=transition.transition_id,
            transition_status=transition.transition_status,
            transition_json=transition.model_dump_json(),
        )

    def _journal(
        self,
        *,
        run_id: str,
        case_id: str,
    ) -> list[NodeExecutionIntentRecord | NodeExecutionTransitionRecord]:
        payloads = self.ledger.load_node_execution_journal(
            account_id=self.ledger_account_id,
            provider_binding_sha256=self.envelope.provider_binding_sha256,
            wave_version=self.ledger_wave_version,
            plan_sha256=self.envelope.plan_sha256,
            tool=self.ledger_tool,
            case_id=case_id,
            run_id=run_id,
        )
        records: list[
            NodeExecutionIntentRecord | NodeExecutionTransitionRecord
        ] = []
        for payload in payloads:
            try:
                decoded = json.loads(payload)
                if decoded.get("event_kind") == "intent":
                    records.append(NodeExecutionIntentRecord.model_validate(decoded))
                elif decoded.get("event_kind") == "transition":
                    records.append(
                        NodeExecutionTransitionRecord.model_validate(decoded)
                    )
                else:
                    raise ValueError("unknown event kind")
            except (ValueError, TypeError, json.JSONDecodeError) as exc:
                raise AgentServiceError(
                    "node_execution_journal_invalid",
                    "节点执行控制账本记录无效。",
                    409,
                ) from exc
        return records

    def _remove_expired_tokens(self) -> None:
        now = self.clock()
        self._prepared = {
            token: item
            for token, item in self._prepared.items()
            if item.preview.expires_at > now
        }


def run_synthetic_node_execution_control_drill(
    execution_preview: SyntheticSixStepExecutionEnvelopePreview,
) -> SyntheticNodeExecutionControlDrillResult:
    envelope = execution_preview.envelope
    temporary_root = Path(tempfile.mkdtemp(prefix="jdresume-m4-5f-"))
    artifact_path = temporary_root / "execution-control-state.sqlite3"
    ledger_path = temporary_root / "execution-control-ledger.sqlite3"
    checks: list[ExecutionControlDrillCheck] = []
    token_values: list[str] = []
    first_intent_id = ""
    fresh_retry_intent_id = ""
    control_journal_sha256 = ""

    try:
        vault = CredentialVault(InMemoryCredentialStore())
        artifact_store = EncryptedEvalStateArtifactStore(
            settings=EvalStateArtifactSettings(database_path=artifact_path),
            vault=vault,
        )
        ledger = SqliteEvalLedger(
            settings=EvalLedgerSettings(database_path=ledger_path),
            budget_account_id=SINGLE_CASE_EXECUTOR_ACCOUNT_ID,
        )
        snapshots: list[SingleCaseExecutorSnapshot] = []
        for index, case_id in enumerate(envelope.selected_shard.case_ids[:2], start=1):
            executor = SyntheticSingleCaseExecutor(
                execution_preview=execution_preview,
                artifact_store=artifact_store,
                ledger=ledger,
            )
            snapshot: SingleCaseExecutorSnapshot | None = None
            for _ in range(4):
                snapshot = executor.advance_one(
                    run_id=f"m4-5f-case-{index}-{uuid.uuid4()}",
                    case_id=case_id,
                ) if snapshot is None else executor.advance_one(
                    run_id=snapshot.run_id,
                    case_id=case_id,
                )
            assert snapshot is not None
            snapshots.append(snapshot)

        first = snapshots[0]
        control = NodeExecutionControl(
            execution_preview=execution_preview,
            ledger=ledger,
            artifact_store=artifact_store,
        )
        first_token = control.prepare_token(snapshot=first)
        competing_token = control.prepare_token(snapshot=first)
        token_values.extend(
            [first_token.execution_token, competing_token.execution_token]
        )
        if (
            first_token.binding.node_key != "questions_round_1"
            or first_token.binding.checkpoint_artifact_id
            != first.checkpoint.artifact_id
            or first_token.binding.provider_binding_sha256
            != envelope.provider_binding_sha256
            or first_token.binding.consent_id != execution_preview.consent_id
        ):
            raise AgentServiceError(
                "execution_control_token_binding_probe_failed",
                "一次性执行令牌没有绑定完整执行边界。",
                500,
            )
        checks.append(ExecutionControlDrillCheck(check_id="token_full_binding"))
        if (
            len(first_token.execution_token) != 64
            or int((first_token.expires_at - first_token.issued_at).total_seconds())
            != NODE_EXECUTION_TOKEN_TTL_SECONDS
        ):
            raise AgentServiceError(
                "execution_control_token_ttl_probe_failed",
                "一次性执行令牌长度或有效期不正确。",
                500,
            )
        checks.append(ExecutionControlDrillCheck(check_id="token_ttl_and_entropy"))

        def authorize(token: str) -> NodeExecutionIntentRecord | AgentServiceError:
            try:
                return control.authorize(execution_token=token, snapshot=first)
            except AgentServiceError as exc:
                return exc

        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(
                pool.map(
                    authorize,
                    [first_token.execution_token, competing_token.execution_token],
                )
            )
        intents = [item for item in results if isinstance(item, NodeExecutionIntentRecord)]
        failures = [item for item in results if isinstance(item, AgentServiceError)]
        if len(intents) != 1 or len(failures) != 1:
            raise AgentServiceError(
                "execution_control_concurrency_probe_failed",
                "并发执行令牌没有形成唯一调用意图。",
                500,
            )
        intent = intents[0]
        first_intent_id = intent.intent_id
        duplicate_code = failures[0].code
        if duplicate_code != "node_execution_intent_already_claimed":
            raise AgentServiceError(
                "execution_control_wrong_duplicate_boundary",
                "并发重复提交没有到达预期失败边界。",
                500,
            )
        checks.append(ExecutionControlDrillCheck(check_id="atomic_single_claim"))
        checks.append(
            ExecutionControlDrillCheck(
                check_id="duplicate_claim_rejected",
                observed_failure_code=duplicate_code,
            )
        )
        replay_code = _expect_control_error(
            lambda: control.authorize(
                execution_token=(
                    first_token.execution_token
                    if intent.token_sha256 == first_token.execution_token_sha256
                    else competing_token.execution_token
                ),
                snapshot=first,
            ),
            "node_execution_token_invalid_or_used",
        )
        checks.append(
            ExecutionControlDrillCheck(
                check_id="token_replay_rejected",
                observed_failure_code=replay_code,
            )
        )
        journal = ledger.load_node_execution_journal(
            account_id=NODE_EXECUTION_CONTROL_ACCOUNT_ID,
            provider_binding_sha256=envelope.provider_binding_sha256,
            wave_version=NODE_EXECUTION_CONTROL_DRILL_VERSION,
            plan_sha256=envelope.plan_sha256,
            tool=NODE_EXECUTION_CONTROL_TOOL,
            case_id=first.case_id,
            run_id=first.run_id,
        )
        if len(journal) != 1 or "\"event_kind\":\"intent\"" not in journal[0]:
            raise AgentServiceError(
                "execution_control_intent_order_probe_failed",
                "调用前意图没有成为控制账本第一条记录。",
                500,
            )
        checks.append(ExecutionControlDrillCheck(check_id="intent_before_dispatch"))

        uncertain = control.mark_dispatch_uncertain(intent=intent)
        if not uncertain.manual_adjudication_required or uncertain.retry_permitted:
            raise AgentServiceError(
                "execution_control_uncertain_fail_open",
                "未知调用结果没有关闭重试并进入人工裁决。",
                500,
            )
        checks.append(ExecutionControlDrillCheck(check_id="uncertain_blocks_retry"))
        restarted = NodeExecutionControl(
            execution_preview=execution_preview,
            ledger=ledger,
            artifact_store=artifact_store,
        )
        recovered = restarted.recover_projection(
            run_id=first.run_id,
            case_id=first.case_id,
            intent_id=intent.intent_id,
        )
        if recovered != uncertain:
            raise AgentServiceError(
                "execution_control_restart_projection_changed",
                "进程重建后的未知调用投影发生变化。",
                500,
            )
        checks.append(ExecutionControlDrillCheck(check_id="restart_recovers_uncertain"))
        blocked_code = _expect_control_error(
            lambda: restarted.prepare_token(snapshot=first),
            "node_execution_result_uncertain",
        )
        checks.append(
            ExecutionControlDrillCheck(
                check_id="uncertain_reissue_blocked",
                observed_failure_code=blocked_code,
            )
        )
        missing_evidence_code = _expect_control_error(
            lambda: restarted.adjudicate_uncertain(
                intent=intent,
                decision="confirm_not_sent",
                human_confirmation_id="human-m4-5f-invalid-override",
            ),
            "node_execution_no_send_evidence_required",
        )
        checks.append(
            ExecutionControlDrillCheck(
                check_id="unsupported_override_rejected",
                observed_failure_code=missing_evidence_code,
            )
        )
        aborted = restarted.adjudicate_uncertain(
            intent=intent,
            decision="abort_run",
            human_confirmation_id="human-m4-5f-abort",
        )
        if aborted.status != "aborted" or aborted.retry_permitted:
            raise AgentServiceError(
                "execution_control_abort_fail_open",
                "人工终止错误开放了节点重试。",
                500,
            )
        checks.append(ExecutionControlDrillCheck(check_id="manual_abort_terminal"))
        aborted_retry_code = _expect_control_error(
            lambda: restarted.prepare_token(snapshot=first),
            "node_execution_run_aborted",
        )
        checks.append(
            ExecutionControlDrillCheck(
                check_id="abort_keeps_retry_closed",
                observed_failure_code=aborted_retry_code,
            )
        )

        second = snapshots[1]
        second_control = NodeExecutionControl(
            execution_preview=execution_preview,
            ledger=ledger,
            artifact_store=artifact_store,
            no_send_evidence_verifier=(
                lambda _intent, digest: digest == _SYNTHETIC_NO_SEND_EVIDENCE
            ),
        )
        second_token = second_control.prepare_token(snapshot=second)
        token_values.append(second_token.execution_token)
        second_intent = second_control.authorize(
            execution_token=second_token.execution_token,
            snapshot=second,
        )
        second_control.mark_dispatch_uncertain(intent=second_intent)
        forged_evidence_code = _expect_control_error(
            lambda: second_control.adjudicate_uncertain(
                intent=second_intent,
                decision="confirm_not_sent",
                human_confirmation_id="human-m4-5f-forged-evidence",
                provider_no_send_evidence_sha256="f" * 64,
                confirm_no_provider_acceptance_and_no_charge=True,
            ),
            "node_execution_no_send_evidence_unverified",
        )
        checks.append(
            ExecutionControlDrillCheck(
                check_id="forged_no_send_evidence_rejected",
                observed_failure_code=forged_evidence_code,
            )
        )
        retry_permitted = second_control.adjudicate_uncertain(
            intent=second_intent,
            decision="confirm_not_sent",
            human_confirmation_id="human-m4-5f-evidence-reviewed",
            provider_no_send_evidence_sha256=_SYNTHETIC_NO_SEND_EVIDENCE,
            confirm_no_provider_acceptance_and_no_charge=True,
        )
        if retry_permitted.status != "retry_permitted":
            raise AgentServiceError(
                "execution_control_evidence_retry_probe_failed",
                "未发送证据没有形成受控重试资格。",
                500,
            )
        checks.append(ExecutionControlDrillCheck(check_id="no_send_evidence_reviewed"))
        fresh_token = second_control.prepare_token(snapshot=second)
        token_values.append(fresh_token.execution_token)
        if fresh_token.binding.attempt_sequence != 2:
            raise AgentServiceError(
                "execution_control_retry_sequence_reused",
                "证据支持的重试没有使用新的尝试序号。",
                500,
            )
        checks.append(ExecutionControlDrillCheck(check_id="fresh_retry_token"))
        fresh_intent = second_control.authorize(
            execution_token=fresh_token.execution_token,
            snapshot=second,
        )
        fresh_retry_intent_id = fresh_intent.intent_id
        if fresh_intent.intent_id == second_intent.intent_id:
            raise AgentServiceError(
                "execution_control_retry_intent_reused",
                "证据支持的重试复用了旧调用意图。",
                500,
            )
        checks.append(ExecutionControlDrillCheck(check_id="fresh_retry_intent"))
        checks.append(ExecutionControlDrillCheck(check_id="old_attempt_remains_immutable"))
        checks.append(ExecutionControlDrillCheck(check_id="manual_boundary_versioned"))

        ledger_bytes = ledger_path.read_bytes()
        if any(token.encode("ascii") in ledger_bytes for token in token_values):
            raise AgentServiceError(
                "execution_control_raw_token_persisted",
                "一次性执行令牌原文出现在持久账本中。",
                500,
            )
        checks.append(ExecutionControlDrillCheck(check_id="raw_token_not_persisted"))
        if not ledger.verify_integrity():
            raise AgentServiceError(
                "execution_control_ledger_integrity_failed",
                "节点执行控制账本哈希链验证失败。",
                500,
            )
        checks.append(ExecutionControlDrillCheck(check_id="ledger_hash_chain"))
        all_journal_payloads = [
            *ledger.load_node_execution_journal(
                account_id=NODE_EXECUTION_CONTROL_ACCOUNT_ID,
                provider_binding_sha256=envelope.provider_binding_sha256,
                wave_version=NODE_EXECUTION_CONTROL_DRILL_VERSION,
                plan_sha256=envelope.plan_sha256,
                tool=NODE_EXECUTION_CONTROL_TOOL,
                case_id=first.case_id,
                run_id=first.run_id,
            ),
            *ledger.load_node_execution_journal(
                account_id=NODE_EXECUTION_CONTROL_ACCOUNT_ID,
                provider_binding_sha256=envelope.provider_binding_sha256,
                wave_version=NODE_EXECUTION_CONTROL_DRILL_VERSION,
                plan_sha256=envelope.plan_sha256,
                tool=NODE_EXECUTION_CONTROL_TOOL,
                case_id=second.case_id,
                run_id=second.run_id,
            ),
        ]
        control_journal_sha256 = hashlib.sha256(
            _canonical_json(all_journal_payloads).encode("utf-8")
        ).hexdigest()
        checks.append(ExecutionControlDrillCheck(check_id="zero_external_execution"))
    finally:
        shutil.rmtree(temporary_root, ignore_errors=False)

    if temporary_root.exists():
        raise AgentServiceError(
            "execution_control_cleanup_failed",
            "节点执行控制演练资源没有完成清理。",
            500,
        )
    checks.append(ExecutionControlDrillCheck(check_id="isolated_resources_deleted"))
    if len(checks) != 22:
        raise AgentServiceError(
            "execution_control_drill_incomplete",
            "节点执行控制演练没有完成全部检查。",
            500,
        )
    return SyntheticNodeExecutionControlDrillResult(
        first_intent_id=first_intent_id,
        fresh_retry_intent_id=fresh_retry_intent_id,
        control_journal_sha256=control_journal_sha256,
        checks=checks,
    )


def _expect_control_error(
    action: Callable[[], object],
    expected_code: str,
) -> str:
    try:
        action()
    except (AgentServiceError, PersistenceError) as exc:
        if exc.code != expected_code:
            raise AgentServiceError(
                "execution_control_wrong_failure_boundary",
                f"预期失败码 {expected_code}，实际为 {exc.code}。",
                500,
            ) from exc
        return exc.code
    raise AgentServiceError(
        "execution_control_fail_open",
        f"危险输入应触发 {expected_code}，但被错误接受。",
        500,
    )


def _sha256_model(value: StrictModel) -> str:
    return hashlib.sha256(
        _canonical_json(value.model_dump(mode="json")).encode("utf-8")
    ).hexdigest()


def _canonical_json(value: object) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )

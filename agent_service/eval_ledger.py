from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import threading
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol

from pydantic import Field

from .domain import StrictModel
from .errors import PersistenceError
from .privacy_gateway import (
    InMemoryOutboundAuditLedger,
    OutboundAuditEvent,
    OutboundAuditStatus,
)


EVAL_LEDGER_SCHEMA_VERSION = 1
EVAL_LEDGER_FORMAT_VERSION = "eval-ledger-v1"
_GENESIS_HASH = "0" * 64
_FORBIDDEN_PAYLOAD_KEYS = {
    "api_key",
    "endpoint",
    "job_description",
    "messages",
    "output_contract",
    "output_text",
    "prompt",
    "raw_response",
    "source_quote",
    "workspace_id",
}


class EvalLedgerSettings(StrictModel):
    database_path: Path | None = None
    sqlite_busy_timeout_ms: int = Field(default=5_000, ge=100, le=60_000)
    max_event_payload_bytes: int = Field(default=2 * 1024 * 1024, gt=0)


class EvalLedgerProtocol(Protocol):
    persistent: bool

    def record(self, event: OutboundAuditEvent) -> None: ...

    def all(self) -> list[OutboundAuditEvent]: ...

    def record_case_checkpoint(
        self,
        *,
        account_id: str,
        provider_binding_sha256: str,
        wave_version: str,
        plan_sha256: str,
        tool: str,
        case_id: str,
        attempt_id: str,
        result_json: str,
    ) -> None: ...

    def invalidate_case_checkpoint(
        self,
        *,
        account_id: str,
        provider_binding_sha256: str,
        wave_version: str,
        plan_sha256: str,
        tool: str,
        case_id: str,
        attempt_id: str,
        reason_code: str,
    ) -> None: ...

    def record_wave_result(
        self,
        *,
        account_id: str,
        provider_binding_sha256: str,
        wave_version: str,
        plan_sha256: str,
        tool: str,
        run_id: str,
        result_json: str,
    ) -> None: ...

    def load_case_checkpoints(
        self,
        *,
        account_id: str,
        provider_binding_sha256: str,
        wave_version: str,
        plan_sha256: str,
        tool: str,
    ) -> dict[str, str]: ...

    def load_last_wave_result(
        self,
        *,
        account_id: str,
        provider_binding_sha256: str,
        wave_version: str,
        plan_sha256: str,
        tool: str,
    ) -> str | None: ...

    def claim_node_execution_intent(
        self,
        *,
        account_id: str,
        provider_binding_sha256: str,
        wave_version: str,
        plan_sha256: str,
        tool: str,
        case_id: str,
        run_id: str,
        intent_id: str,
        intent_json: str,
    ) -> bool: ...

    def record_node_execution_transition(
        self,
        *,
        account_id: str,
        provider_binding_sha256: str,
        wave_version: str,
        plan_sha256: str,
        tool: str,
        case_id: str,
        run_id: str,
        intent_id: str,
        transition_id: str,
        transition_status: str,
        transition_json: str,
    ) -> None: ...

    def load_node_execution_journal(
        self,
        *,
        account_id: str,
        provider_binding_sha256: str,
        wave_version: str,
        plan_sha256: str,
        tool: str,
        case_id: str,
        run_id: str,
    ) -> list[str]: ...

    def record_node_transaction_event(
        self,
        *,
        account_id: str,
        provider_binding_sha256: str,
        wave_version: str,
        plan_sha256: str,
        tool: str,
        case_id: str,
        run_id: str,
        transaction_id: str,
        transaction_event_id: str,
        transaction_status: str,
        transaction_json: str,
    ) -> None: ...

    def load_node_transaction_journal(
        self,
        *,
        account_id: str,
        provider_binding_sha256: str,
        wave_version: str,
        plan_sha256: str,
        tool: str,
        case_id: str,
        run_id: str,
        transaction_id: str,
    ) -> list[str]: ...

    def record_budget_adjustment(
        self,
        *,
        account_id: str,
        adjustment_id: str,
        actual_cost_yuan: float,
        provenance: str,
    ) -> None: ...

    def record_budget_reservation_event(
        self,
        *,
        account_id: str,
        reservation_id: str,
        status: str,
        reserved_yuan: float,
        provenance: str,
    ) -> None: ...

    def total_spent_yuan(self, account_id: str) -> float: ...

    def total_reserved_yuan(self, account_id: str) -> float: ...

    def verify_integrity(self) -> bool: ...


@dataclass(frozen=True)
class EvalWaveProjection:
    plan_sha256: str
    case_checkpoints: dict[str, str]
    last_wave_result: str | None


def load_first_complete_wave_projection(
    ledger: EvalLedgerProtocol,
    *,
    account_id: str,
    provider_binding_sha256: str,
    wave_version: str,
    tool: str,
    compatible_plan_sha256s: Iterable[str],
) -> EvalWaveProjection:
    """Loads one exact plan projection without combining records across plans."""

    plan_candidates = tuple(dict.fromkeys(compatible_plan_sha256s))
    if not plan_candidates:
        raise ValueError("Eval 恢复至少需要一个兼容计划哈希。")

    first_partial: EvalWaveProjection | None = None
    for plan_sha256 in plan_candidates:
        checkpoints = ledger.load_case_checkpoints(
            account_id=account_id,
            provider_binding_sha256=provider_binding_sha256,
            wave_version=wave_version,
            plan_sha256=plan_sha256,
            tool=tool,
        )
        last_result = ledger.load_last_wave_result(
            account_id=account_id,
            provider_binding_sha256=provider_binding_sha256,
            wave_version=wave_version,
            plan_sha256=plan_sha256,
            tool=tool,
        )
        projection = EvalWaveProjection(
            plan_sha256=plan_sha256,
            case_checkpoints=checkpoints,
            last_wave_result=last_result,
        )
        if last_result is not None:
            return projection
        if checkpoints and first_partial is None:
            first_partial = projection

    return first_partial or EvalWaveProjection(
        plan_sha256=plan_candidates[0],
        case_checkpoints={},
        last_wave_result=None,
    )


def default_eval_ledger_path() -> Path:
    if os.name == "nt":
        local_app_data = os.environ.get("LOCALAPPDATA")
        if not local_app_data:
            return (
                Path.home()
                / "AppData"
                / "Local"
                / "JDResumeAgent"
                / "eval-ledger.sqlite3"
            )
        return Path(local_app_data) / "JDResumeAgent" / "eval-ledger.sqlite3"
    data_home = os.environ.get("XDG_DATA_HOME")
    root = Path(data_home) if data_home else Path.home() / ".local" / "share"
    return root / "jd-resume-agent" / "eval-ledger.sqlite3"


def provider_binding_sha256(
    *,
    provider_id: str,
    endpoint: str,
    model_snapshot: str,
    adapter_version: str,
    privacy_policy_version: str,
    price_version: str,
) -> str:
    payload = {
        "adapter_version": adapter_version,
        "endpoint": endpoint,
        "model_snapshot": model_snapshot,
        "price_version": price_version,
        "privacy_policy_version": privacy_policy_version,
        "provider_id": provider_id,
    }
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


class InMemoryEvalLedger(InMemoryOutboundAuditLedger):
    """Test double with the same persistence semantics but no filesystem writes."""

    persistent = False

    def __init__(self) -> None:
        super().__init__()
        self._eval_events: list[dict[str, str]] = []
        self._budget_adjustments: dict[str, tuple[str, int]] = {}
        self._eval_lock = threading.RLock()

    def record_case_checkpoint(
        self,
        *,
        account_id: str,
        provider_binding_sha256: str,
        wave_version: str,
        plan_sha256: str,
        tool: str,
        case_id: str,
        attempt_id: str,
        result_json: str,
    ) -> None:
        self._append_eval_event(
            event_id=f"eval-case:{attempt_id}",
            event_type="eval_case_checkpoint",
            account_id=account_id,
            provider_binding_sha256=provider_binding_sha256,
            wave_version=wave_version,
            plan_sha256=plan_sha256,
            tool=tool,
            case_id=case_id,
            run_id="",
            payload_json=result_json,
        )

    def invalidate_case_checkpoint(
        self,
        *,
        account_id: str,
        provider_binding_sha256: str,
        wave_version: str,
        plan_sha256: str,
        tool: str,
        case_id: str,
        attempt_id: str,
        reason_code: str,
    ) -> None:
        self._append_eval_event(
            event_id=f"eval-case-invalidation:{attempt_id}",
            event_type="eval_case_invalidation",
            account_id=account_id,
            provider_binding_sha256=provider_binding_sha256,
            wave_version=wave_version,
            plan_sha256=plan_sha256,
            tool=tool,
            case_id=case_id,
            run_id="",
            payload_json=_canonical_json(
                {
                    "attempt_id": attempt_id,
                    "case_id": case_id,
                    "reason_code": reason_code,
                }
            ),
        )

    def record_wave_result(
        self,
        *,
        account_id: str,
        provider_binding_sha256: str,
        wave_version: str,
        plan_sha256: str,
        tool: str,
        run_id: str,
        result_json: str,
    ) -> None:
        self._append_eval_event(
            event_id=f"eval-run:{run_id}",
            event_type="eval_wave_result",
            account_id=account_id,
            provider_binding_sha256=provider_binding_sha256,
            wave_version=wave_version,
            plan_sha256=plan_sha256,
            tool=tool,
            case_id="",
            run_id=run_id,
            payload_json=result_json,
        )

    def load_case_checkpoints(
        self,
        *,
        account_id: str,
        provider_binding_sha256: str,
        wave_version: str,
        plan_sha256: str,
        tool: str,
    ) -> dict[str, str]:
        selected: dict[str, str] = {}
        for event in self._matching_events(
            account_id=account_id,
            provider_binding_sha256=provider_binding_sha256,
            wave_version=wave_version,
            plan_sha256=plan_sha256,
            tool=tool,
        ):
            if event["event_type"] == "eval_case_checkpoint":
                selected[event["case_id"]] = event["payload_json"]
            elif event["event_type"] == "eval_case_invalidation":
                selected.pop(event["case_id"], None)
        return selected

    def load_last_wave_result(
        self,
        *,
        account_id: str,
        provider_binding_sha256: str,
        wave_version: str,
        plan_sha256: str,
        tool: str,
    ) -> str | None:
        events = self._matching_events(
            account_id=account_id,
            provider_binding_sha256=provider_binding_sha256,
            wave_version=wave_version,
            plan_sha256=plan_sha256,
            tool=tool,
        )
        return next(
            (
                event["payload_json"]
                for event in reversed(events)
                if event["event_type"] == "eval_wave_result"
            ),
            None,
        )

    def claim_node_execution_intent(
        self,
        *,
        account_id: str,
        provider_binding_sha256: str,
        wave_version: str,
        plan_sha256: str,
        tool: str,
        case_id: str,
        run_id: str,
        intent_id: str,
        intent_json: str,
    ) -> bool:
        try:
            return self._append_eval_event(
                event_id=f"node-intent:{intent_id}",
                event_type="node_execution_intent",
                account_id=account_id,
                provider_binding_sha256=provider_binding_sha256,
                wave_version=wave_version,
                plan_sha256=plan_sha256,
                tool=tool,
                case_id=case_id,
                run_id=run_id,
                payload_json=intent_json,
            )
        except PersistenceError as exc:
            if exc.code == "eval_ledger_immutable_conflict":
                return False
            raise

    def record_node_execution_transition(
        self,
        *,
        account_id: str,
        provider_binding_sha256: str,
        wave_version: str,
        plan_sha256: str,
        tool: str,
        case_id: str,
        run_id: str,
        intent_id: str,
        transition_id: str,
        transition_status: str,
        transition_json: str,
    ) -> None:
        self._append_eval_event(
            event_id=f"node-transition:{intent_id}:{transition_id}",
            event_type=f"node_execution_transition:{transition_status}",
            account_id=account_id,
            provider_binding_sha256=provider_binding_sha256,
            wave_version=wave_version,
            plan_sha256=plan_sha256,
            tool=tool,
            case_id=case_id,
            run_id=run_id,
            payload_json=transition_json,
        )

    def load_node_execution_journal(
        self,
        *,
        account_id: str,
        provider_binding_sha256: str,
        wave_version: str,
        plan_sha256: str,
        tool: str,
        case_id: str,
        run_id: str,
    ) -> list[str]:
        return [
            event["payload_json"]
            for event in self._matching_events(
                account_id=account_id,
                provider_binding_sha256=provider_binding_sha256,
                wave_version=wave_version,
                plan_sha256=plan_sha256,
                tool=tool,
            )
            if event["case_id"] == case_id
            and event["run_id"] == run_id
            and event["event_type"].startswith("node_execution_")
        ]

    def record_node_transaction_event(
        self,
        *,
        account_id: str,
        provider_binding_sha256: str,
        wave_version: str,
        plan_sha256: str,
        tool: str,
        case_id: str,
        run_id: str,
        transaction_id: str,
        transaction_event_id: str,
        transaction_status: str,
        transaction_json: str,
    ) -> None:
        self._append_eval_event(
            event_id=(
                f"node-transaction:{transaction_id}:{transaction_event_id}"
            ),
            event_type=f"node_transaction:{transaction_status}",
            account_id=account_id,
            provider_binding_sha256=provider_binding_sha256,
            wave_version=wave_version,
            plan_sha256=plan_sha256,
            tool=tool,
            case_id=case_id,
            run_id=run_id,
            payload_json=transaction_json,
        )

    def load_node_transaction_journal(
        self,
        *,
        account_id: str,
        provider_binding_sha256: str,
        wave_version: str,
        plan_sha256: str,
        tool: str,
        case_id: str,
        run_id: str,
        transaction_id: str,
    ) -> list[str]:
        prefix = f"node-transaction:{transaction_id}:"
        return [
            event["payload_json"]
            for event in self._matching_events(
                account_id=account_id,
                provider_binding_sha256=provider_binding_sha256,
                wave_version=wave_version,
                plan_sha256=plan_sha256,
                tool=tool,
            )
            if event["case_id"] == case_id
            and event["run_id"] == run_id
            and event["event_id"].startswith(prefix)
            and event["event_type"].startswith("node_transaction:")
        ]

    def record_budget_adjustment(
        self,
        *,
        account_id: str,
        adjustment_id: str,
        actual_cost_yuan: float,
        provenance: str,
    ) -> None:
        cost_micros = _cost_micros(actual_cost_yuan)
        with self._eval_lock:
            existing = self._budget_adjustments.get(adjustment_id)
            candidate = (account_id, cost_micros)
            if existing is not None and existing != candidate:
                raise PersistenceError(
                    "eval_ledger_immutable_conflict",
                    "同一 Eval 预算调整标识对应了不同内容。",
                    409,
                )
            self._budget_adjustments[adjustment_id] = candidate
            self._append_eval_event(
                event_id=f"budget-adjustment:{adjustment_id}",
                event_type="eval_budget_adjustment",
                account_id=account_id,
                provider_binding_sha256="",
                wave_version="",
                plan_sha256="",
                tool="",
                case_id="",
                run_id="",
                payload_json=_canonical_json(
                    {
                        "actual_cost_yuan": round(actual_cost_yuan, 6),
                        "adjustment_id": adjustment_id,
                        "provenance": provenance,
                    }
                ),
            )

    def total_spent_yuan(self, account_id: str) -> float:
        terminal_by_call: dict[str, int] = {}
        for event in self.all():
            if event.status in {
                OutboundAuditStatus.SUCCEEDED,
                OutboundAuditStatus.FAILED,
            }:
                terminal_by_call[event.call_id] = max(
                    terminal_by_call.get(event.call_id, 0),
                    _cost_micros(event.estimated_or_actual_cost_yuan),
                )
        adjustment_total = sum(
            cost
            for stored_account, cost in self._budget_adjustments.values()
            if stored_account == account_id
        )
        return round(
            (sum(terminal_by_call.values()) + adjustment_total) / 1_000_000,
            6,
        )

    def record_budget_reservation_event(
        self,
        *,
        account_id: str,
        reservation_id: str,
        status: str,
        reserved_yuan: float,
        provenance: str,
    ) -> None:
        if status not in {"reserved", "released", "committed"}:
            raise PersistenceError(
                "eval_budget_reservation_status_invalid",
                "Eval 预算预留事件状态无效。",
                422,
            )
        self._append_eval_event(
            event_id=f"budget-reservation:{reservation_id}:{status}",
            event_type=f"eval_budget_reservation:{status}",
            account_id=account_id,
            provider_binding_sha256="",
            wave_version="",
            plan_sha256="",
            tool="",
            case_id="",
            run_id=reservation_id,
            payload_json=_canonical_json(
                {
                    "provenance": provenance,
                    "reservation_id": reservation_id,
                    "reserved_yuan": round(reserved_yuan, 6),
                    "status": status,
                }
            ),
        )

    def total_reserved_yuan(self, account_id: str) -> float:
        latest: dict[str, tuple[str, int]] = {}
        with self._eval_lock:
            events = [event.copy() for event in self._eval_events]
        for event in events:
            if (
                event["account_id"] != account_id
                or not event["event_type"].startswith(
                    "eval_budget_reservation:"
                )
            ):
                continue
            payload = json.loads(event["payload_json"])
            latest[str(payload["reservation_id"])] = (
                str(payload["status"]),
                _cost_micros(float(payload["reserved_yuan"])),
            )
        return round(
            sum(
                amount
                for status, amount in latest.values()
                if status == "reserved"
            )
            / 1_000_000,
            6,
        )

    def verify_integrity(self) -> bool:
        return True

    def _append_eval_event(
        self,
        *,
        event_id: str,
        event_type: str,
        account_id: str,
        provider_binding_sha256: str,
        wave_version: str,
        plan_sha256: str,
        tool: str,
        case_id: str,
        run_id: str,
        payload_json: str,
    ) -> bool:
        canonical = _validated_payload(payload_json, max_bytes=2 * 1024 * 1024)
        candidate = {
            "event_id": event_id,
            "event_type": event_type,
            "account_id": account_id,
            "provider_binding_sha256": provider_binding_sha256,
            "wave_version": wave_version,
            "plan_sha256": plan_sha256,
            "tool": tool,
            "case_id": case_id,
            "run_id": run_id,
            "payload_json": canonical,
        }
        with self._eval_lock:
            existing = next(
                (
                    event
                    for event in self._eval_events
                    if event["event_id"] == event_id
                ),
                None,
            )
            if existing is not None:
                if existing != candidate:
                    raise PersistenceError(
                        "eval_ledger_immutable_conflict",
                        "同一 Eval 账本事件标识对应了不同内容。",
                        409,
                    )
                return False
            self._eval_events.append(candidate)
            return True

    def _matching_events(
        self,
        *,
        account_id: str,
        provider_binding_sha256: str,
        wave_version: str,
        plan_sha256: str,
        tool: str,
    ) -> list[dict[str, str]]:
        with self._eval_lock:
            return [
                event.copy()
                for event in self._eval_events
                if event["account_id"] == account_id
                and event["provider_binding_sha256"]
                == provider_binding_sha256
                and event["wave_version"] == wave_version
                and event["plan_sha256"] == plan_sha256
                and event["tool"] == tool
            ]


class SqliteEvalLedger(InMemoryOutboundAuditLedger):
    """Append-only, hash-chained local ledger for synthetic model Eval facts."""

    persistent = True

    def __init__(
        self,
        *,
        settings: EvalLedgerSettings | None = None,
        budget_account_id: str,
    ) -> None:
        self.settings = settings or EvalLedgerSettings()
        self.database_path = (
            self.settings.database_path or default_eval_ledger_path()
        )
        self.budget_account_id = budget_account_id
        self._lock = threading.RLock()

    def record(self, event: OutboundAuditEvent) -> None:
        cost_micros = (
            _cost_micros(event.estimated_or_actual_cost_yuan)
            if event.status
            in {OutboundAuditStatus.SUCCEEDED, OutboundAuditStatus.FAILED}
            else 0
        )
        self._append(
            event_id=f"outbound-audit:{event.event_id}",
            event_type="outbound_audit",
            account_id=self.budget_account_id,
            provider_binding_sha256="",
            wave_version="",
            plan_sha256="",
            tool=event.tool,
            case_id="",
            run_id="",
            call_id=event.call_id,
            event_status=event.status.value,
            cost_micros=cost_micros,
            payload_json=event.model_dump_json(),
        )

    def all(self) -> list[OutboundAuditEvent]:
        return [
            OutboundAuditEvent.model_validate_json(row["payload_json"])
            for row in self._verified_rows()
            if row["event_type"] == "outbound_audit"
        ]

    def record_case_checkpoint(
        self,
        *,
        account_id: str,
        provider_binding_sha256: str,
        wave_version: str,
        plan_sha256: str,
        tool: str,
        case_id: str,
        attempt_id: str,
        result_json: str,
    ) -> None:
        self._append(
            event_id=f"eval-case:{attempt_id}",
            event_type="eval_case_checkpoint",
            account_id=account_id,
            provider_binding_sha256=provider_binding_sha256,
            wave_version=wave_version,
            plan_sha256=plan_sha256,
            tool=tool,
            case_id=case_id,
            run_id="",
            call_id=attempt_id,
            event_status="accepted",
            cost_micros=0,
            payload_json=result_json,
        )

    def invalidate_case_checkpoint(
        self,
        *,
        account_id: str,
        provider_binding_sha256: str,
        wave_version: str,
        plan_sha256: str,
        tool: str,
        case_id: str,
        attempt_id: str,
        reason_code: str,
    ) -> None:
        self._append(
            event_id=f"eval-case-invalidation:{attempt_id}",
            event_type="eval_case_invalidation",
            account_id=account_id,
            provider_binding_sha256=provider_binding_sha256,
            wave_version=wave_version,
            plan_sha256=plan_sha256,
            tool=tool,
            case_id=case_id,
            run_id="",
            call_id=attempt_id,
            event_status="invalidated",
            cost_micros=0,
            payload_json=_canonical_json(
                {
                    "attempt_id": attempt_id,
                    "case_id": case_id,
                    "reason_code": reason_code,
                }
            ),
        )

    def record_wave_result(
        self,
        *,
        account_id: str,
        provider_binding_sha256: str,
        wave_version: str,
        plan_sha256: str,
        tool: str,
        run_id: str,
        result_json: str,
    ) -> None:
        self._append(
            event_id=f"eval-run:{run_id}",
            event_type="eval_wave_result",
            account_id=account_id,
            provider_binding_sha256=provider_binding_sha256,
            wave_version=wave_version,
            plan_sha256=plan_sha256,
            tool=tool,
            case_id="",
            run_id=run_id,
            call_id="",
            event_status="recorded",
            cost_micros=0,
            payload_json=result_json,
        )

    def load_case_checkpoints(
        self,
        *,
        account_id: str,
        provider_binding_sha256: str,
        wave_version: str,
        plan_sha256: str,
        tool: str,
    ) -> dict[str, str]:
        selected: dict[str, str] = {}
        for row in self._matching_rows(
            account_id=account_id,
            provider_binding_sha256=provider_binding_sha256,
            wave_version=wave_version,
            plan_sha256=plan_sha256,
            tool=tool,
        ):
            if row["event_type"] == "eval_case_checkpoint":
                selected[row["case_id"]] = row["payload_json"]
            elif row["event_type"] == "eval_case_invalidation":
                selected.pop(row["case_id"], None)
        return selected

    def load_last_wave_result(
        self,
        *,
        account_id: str,
        provider_binding_sha256: str,
        wave_version: str,
        plan_sha256: str,
        tool: str,
    ) -> str | None:
        rows = self._matching_rows(
            account_id=account_id,
            provider_binding_sha256=provider_binding_sha256,
            wave_version=wave_version,
            plan_sha256=plan_sha256,
            tool=tool,
        )
        return next(
            (
                row["payload_json"]
                for row in reversed(rows)
                if row["event_type"] == "eval_wave_result"
            ),
            None,
        )

    def claim_node_execution_intent(
        self,
        *,
        account_id: str,
        provider_binding_sha256: str,
        wave_version: str,
        plan_sha256: str,
        tool: str,
        case_id: str,
        run_id: str,
        intent_id: str,
        intent_json: str,
    ) -> bool:
        try:
            return self._append(
                event_id=f"node-intent:{intent_id}",
                event_type="node_execution_intent",
                account_id=account_id,
                provider_binding_sha256=provider_binding_sha256,
                wave_version=wave_version,
                plan_sha256=plan_sha256,
                tool=tool,
                case_id=case_id,
                run_id=run_id,
                call_id=intent_id,
                event_status="claimed",
                cost_micros=0,
                payload_json=intent_json,
            )
        except PersistenceError as exc:
            if exc.code == "eval_ledger_immutable_conflict":
                return False
            raise

    def record_node_execution_transition(
        self,
        *,
        account_id: str,
        provider_binding_sha256: str,
        wave_version: str,
        plan_sha256: str,
        tool: str,
        case_id: str,
        run_id: str,
        intent_id: str,
        transition_id: str,
        transition_status: str,
        transition_json: str,
    ) -> None:
        self._append(
            event_id=f"node-transition:{intent_id}:{transition_id}",
            event_type="node_execution_transition",
            account_id=account_id,
            provider_binding_sha256=provider_binding_sha256,
            wave_version=wave_version,
            plan_sha256=plan_sha256,
            tool=tool,
            case_id=case_id,
            run_id=run_id,
            call_id=intent_id,
            event_status=transition_status,
            cost_micros=0,
            payload_json=transition_json,
        )

    def load_node_execution_journal(
        self,
        *,
        account_id: str,
        provider_binding_sha256: str,
        wave_version: str,
        plan_sha256: str,
        tool: str,
        case_id: str,
        run_id: str,
    ) -> list[str]:
        return [
            row["payload_json"]
            for row in self._matching_rows(
                account_id=account_id,
                provider_binding_sha256=provider_binding_sha256,
                wave_version=wave_version,
                plan_sha256=plan_sha256,
                tool=tool,
            )
            if row["case_id"] == case_id
            and row["run_id"] == run_id
            and row["event_type"]
            in {"node_execution_intent", "node_execution_transition"}
        ]

    def record_node_transaction_event(
        self,
        *,
        account_id: str,
        provider_binding_sha256: str,
        wave_version: str,
        plan_sha256: str,
        tool: str,
        case_id: str,
        run_id: str,
        transaction_id: str,
        transaction_event_id: str,
        transaction_status: str,
        transaction_json: str,
    ) -> None:
        self._append(
            event_id=(
                f"node-transaction:{transaction_id}:{transaction_event_id}"
            ),
            event_type="node_transaction",
            account_id=account_id,
            provider_binding_sha256=provider_binding_sha256,
            wave_version=wave_version,
            plan_sha256=plan_sha256,
            tool=tool,
            case_id=case_id,
            run_id=run_id,
            call_id=transaction_id,
            event_status=transaction_status,
            cost_micros=0,
            payload_json=transaction_json,
        )

    def load_node_transaction_journal(
        self,
        *,
        account_id: str,
        provider_binding_sha256: str,
        wave_version: str,
        plan_sha256: str,
        tool: str,
        case_id: str,
        run_id: str,
        transaction_id: str,
    ) -> list[str]:
        return [
            row["payload_json"]
            for row in self._matching_rows(
                account_id=account_id,
                provider_binding_sha256=provider_binding_sha256,
                wave_version=wave_version,
                plan_sha256=plan_sha256,
                tool=tool,
            )
            if row["case_id"] == case_id
            and row["run_id"] == run_id
            and row["call_id"] == transaction_id
            and row["event_type"] == "node_transaction"
        ]

    def record_budget_adjustment(
        self,
        *,
        account_id: str,
        adjustment_id: str,
        actual_cost_yuan: float,
        provenance: str,
    ) -> None:
        self._append(
            event_id=f"budget-adjustment:{adjustment_id}",
            event_type="eval_budget_adjustment",
            account_id=account_id,
            provider_binding_sha256="",
            wave_version="",
            plan_sha256="",
            tool="",
            case_id="",
            run_id="",
            call_id="",
            event_status="recorded",
            cost_micros=_cost_micros(actual_cost_yuan),
            payload_json=_canonical_json(
                {
                    "actual_cost_yuan": round(actual_cost_yuan, 6),
                    "adjustment_id": adjustment_id,
                    "provenance": provenance,
                }
            ),
        )

    def record_budget_reservation_event(
        self,
        *,
        account_id: str,
        reservation_id: str,
        status: str,
        reserved_yuan: float,
        provenance: str,
    ) -> None:
        if status not in {"reserved", "released", "committed"}:
            raise PersistenceError(
                "eval_budget_reservation_status_invalid",
                "Eval 预算预留事件状态无效。",
                422,
            )
        self._append(
            event_id=f"budget-reservation:{reservation_id}:{status}",
            event_type="eval_budget_reservation",
            account_id=account_id,
            provider_binding_sha256="",
            wave_version="",
            plan_sha256="",
            tool="",
            case_id="",
            run_id="",
            call_id=reservation_id,
            event_status=status,
            cost_micros=_cost_micros(reserved_yuan),
            payload_json=_canonical_json(
                {
                    "provenance": provenance,
                    "reservation_id": reservation_id,
                    "reserved_yuan": round(reserved_yuan, 6),
                    "status": status,
                }
            ),
        )

    def total_spent_yuan(self, account_id: str) -> float:
        terminal_by_call: dict[str, int] = {}
        adjustment_total = 0
        for row in self._verified_rows():
            if row["account_id"] != account_id:
                continue
            if (
                row["event_type"] == "outbound_audit"
                and row["event_status"]
                in {
                    OutboundAuditStatus.SUCCEEDED.value,
                    OutboundAuditStatus.FAILED.value,
                }
            ):
                terminal_by_call[row["call_id"]] = max(
                    terminal_by_call.get(row["call_id"], 0),
                    int(row["cost_micros"]),
                )
            elif row["event_type"] == "eval_budget_adjustment":
                adjustment_total += int(row["cost_micros"])
        return round(
            (sum(terminal_by_call.values()) + adjustment_total) / 1_000_000,
            6,
        )

    def total_reserved_yuan(self, account_id: str) -> float:
        latest: dict[str, tuple[str, int]] = {}
        for row in self._verified_rows():
            if (
                row["account_id"] == account_id
                and row["event_type"] == "eval_budget_reservation"
            ):
                latest[str(row["call_id"])] = (
                    str(row["event_status"]),
                    int(row["cost_micros"]),
                )
        return round(
            sum(
                amount
                for status, amount in latest.values()
                if status == "reserved"
            )
            / 1_000_000,
            6,
        )

    def verify_integrity(self) -> bool:
        self._verified_rows()
        return True

    def _matching_rows(
        self,
        *,
        account_id: str,
        provider_binding_sha256: str,
        wave_version: str,
        plan_sha256: str,
        tool: str,
    ) -> list[sqlite3.Row]:
        return [
            row
            for row in self._verified_rows()
            if row["account_id"] == account_id
            and row["provider_binding_sha256"]
            == provider_binding_sha256
            and row["wave_version"] == wave_version
            and row["plan_sha256"] == plan_sha256
            and row["tool"] == tool
        ]

    def _append(
        self,
        *,
        event_id: str,
        event_type: str,
        account_id: str,
        provider_binding_sha256: str,
        wave_version: str,
        plan_sha256: str,
        tool: str,
        case_id: str,
        run_id: str,
        call_id: str,
        event_status: str,
        cost_micros: int,
        payload_json: str,
    ) -> bool:
        canonical_payload = _validated_payload(
            payload_json,
            max_bytes=self.settings.max_event_payload_bytes,
        )
        payload_sha256 = hashlib.sha256(
            canonical_payload.encode("utf-8")
        ).hexdigest()
        metadata = {
            "account_id": account_id,
            "call_id": call_id,
            "case_id": case_id,
            "cost_micros": cost_micros,
            "event_id": event_id,
            "event_status": event_status,
            "event_type": event_type,
            "plan_sha256": plan_sha256,
            "provider_binding_sha256": provider_binding_sha256,
            "run_id": run_id,
            "tool": tool,
            "wave_version": wave_version,
        }
        with self._lock:
            connection = self._connect(create=True)
            try:
                self._ensure_schema(connection)
                connection.execute("BEGIN IMMEDIATE")
                existing = connection.execute(
                    "SELECT * FROM ledger_events WHERE event_id = ?",
                    (event_id,),
                ).fetchone()
                if existing is not None:
                    if (
                        existing["payload_sha256"] != payload_sha256
                        or any(existing[key] != value for key, value in metadata.items())
                    ):
                        raise PersistenceError(
                            "eval_ledger_immutable_conflict",
                            "同一 Eval 账本事件标识对应了不同内容。",
                            409,
                        )
                    connection.rollback()
                    return False
                previous = connection.execute(
                    "SELECT sequence, event_sha256 FROM ledger_events "
                    "ORDER BY sequence DESC LIMIT 1"
                ).fetchone()
                sequence = int(previous["sequence"]) + 1 if previous else 1
                previous_hash = (
                    str(previous["event_sha256"])
                    if previous
                    else _GENESIS_HASH
                )
                recorded_at = datetime.now(timezone.utc).isoformat()
                event_hash = self._event_hash(
                    sequence=sequence,
                    recorded_at=recorded_at,
                    previous_event_sha256=previous_hash,
                    payload_sha256=payload_sha256,
                    metadata=metadata,
                )
                connection.execute(
                    "INSERT INTO ledger_events ("
                    "sequence, event_id, recorded_at, event_type, account_id, "
                    "provider_binding_sha256, wave_version, plan_sha256, tool, "
                    "case_id, run_id, call_id, event_status, cost_micros, "
                    "payload_json, payload_sha256, previous_event_sha256, event_sha256"
                    ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        sequence,
                        event_id,
                        recorded_at,
                        event_type,
                        account_id,
                        provider_binding_sha256,
                        wave_version,
                        plan_sha256,
                        tool,
                        case_id,
                        run_id,
                        call_id,
                        event_status,
                        cost_micros,
                        canonical_payload,
                        payload_sha256,
                        previous_hash,
                        event_hash,
                    ),
                )
                connection.commit()
                return True
            except Exception:
                if connection.in_transaction:
                    connection.rollback()
                raise
            finally:
                connection.close()

    def _verified_rows(self) -> list[sqlite3.Row]:
        with self._lock:
            if not self.database_path.exists():
                return []
            connection = self._connect(create=False)
            try:
                self._ensure_schema(connection)
                rows = list(
                    connection.execute(
                        "SELECT * FROM ledger_events ORDER BY sequence"
                    )
                )
            finally:
                connection.close()
        previous_hash = _GENESIS_HASH
        expected_sequence = 1
        for row in rows:
            canonical_payload = _validated_payload(
                row["payload_json"],
                max_bytes=self.settings.max_event_payload_bytes,
            )
            payload_hash = hashlib.sha256(
                canonical_payload.encode("utf-8")
            ).hexdigest()
            metadata = {
                "account_id": row["account_id"],
                "call_id": row["call_id"],
                "case_id": row["case_id"],
                "cost_micros": row["cost_micros"],
                "event_id": row["event_id"],
                "event_status": row["event_status"],
                "event_type": row["event_type"],
                "plan_sha256": row["plan_sha256"],
                "provider_binding_sha256": row[
                    "provider_binding_sha256"
                ],
                "run_id": row["run_id"],
                "tool": row["tool"],
                "wave_version": row["wave_version"],
            }
            expected_hash = self._event_hash(
                sequence=expected_sequence,
                recorded_at=row["recorded_at"],
                previous_event_sha256=previous_hash,
                payload_sha256=payload_hash,
                metadata=metadata,
            )
            if (
                row["sequence"] != expected_sequence
                or row["payload_sha256"] != payload_hash
                or row["previous_event_sha256"] != previous_hash
                or row["event_sha256"] != expected_hash
            ):
                raise PersistenceError(
                    "eval_ledger_integrity_failed",
                    "本地 Eval 账本哈希链校验失败，结果与预算均已关闭失败。",
                    503,
                )
            previous_hash = expected_hash
            expected_sequence += 1
        return rows

    def _connect(self, *, create: bool) -> sqlite3.Connection:
        path = self.database_path
        if path.exists() and path.is_symlink():
            raise PersistenceError(
                "eval_ledger_path_unsafe",
                "Eval 账本路径不能是符号链接。",
                503,
            )
        if create:
            path.parent.mkdir(parents=True, exist_ok=True)
            connection = sqlite3.connect(
                path,
                timeout=self.settings.sqlite_busy_timeout_ms / 1000,
            )
        else:
            try:
                connection = sqlite3.connect(
                    f"file:{path.as_posix()}?mode=rw",
                    uri=True,
                    timeout=self.settings.sqlite_busy_timeout_ms / 1000,
                )
            except sqlite3.Error as exc:
                raise PersistenceError(
                    "eval_ledger_open_failed",
                    "本地 Eval 账本无法打开，没有创建降级副本。",
                    503,
                ) from exc
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA secure_delete = ON")
        connection.execute("PRAGMA trusted_schema = OFF")
        connection.execute(
            f"PRAGMA busy_timeout = {self.settings.sqlite_busy_timeout_ms}"
        )
        connection.execute("PRAGMA synchronous = FULL")
        return connection

    @staticmethod
    def _ensure_schema(connection: sqlite3.Connection) -> None:
        current_version = int(
            connection.execute("PRAGMA user_version").fetchone()[0]
        )
        if current_version not in {0, EVAL_LEDGER_SCHEMA_VERSION}:
            raise PersistenceError(
                "eval_ledger_schema_unsupported",
                "本地 Eval 账本版本不兼容，需要人工迁移。",
                409,
            )
        if current_version == 0:
            try:
                connection.execute("BEGIN IMMEDIATE")
                connection.execute(
                    "CREATE TABLE ledger_events ("
                    "sequence INTEGER PRIMARY KEY CHECK(sequence >= 1), "
                    "event_id TEXT NOT NULL UNIQUE, "
                    "recorded_at TEXT NOT NULL, "
                    "event_type TEXT NOT NULL, "
                    "account_id TEXT NOT NULL, "
                    "provider_binding_sha256 TEXT NOT NULL, "
                    "wave_version TEXT NOT NULL, "
                    "plan_sha256 TEXT NOT NULL, "
                    "tool TEXT NOT NULL, "
                    "case_id TEXT NOT NULL, "
                    "run_id TEXT NOT NULL, "
                    "call_id TEXT NOT NULL, "
                    "event_status TEXT NOT NULL, "
                    "cost_micros INTEGER NOT NULL CHECK(cost_micros >= 0), "
                    "payload_json TEXT NOT NULL, "
                    "payload_sha256 TEXT NOT NULL, "
                    "previous_event_sha256 TEXT NOT NULL, "
                    "event_sha256 TEXT NOT NULL UNIQUE"
                    ") STRICT"
                )
                connection.execute(
                    "CREATE INDEX ledger_eval_projection_idx ON ledger_events ("
                    "account_id, provider_binding_sha256, wave_version, "
                    "plan_sha256, tool, sequence)"
                )
                connection.execute(
                    "CREATE INDEX ledger_budget_idx ON ledger_events ("
                    "account_id, event_type, event_status, call_id)"
                )
                connection.execute(
                    f"PRAGMA user_version = {EVAL_LEDGER_SCHEMA_VERSION}"
                )
                connection.commit()
            except Exception as exc:
                if connection.in_transaction:
                    connection.rollback()
                if isinstance(exc, PersistenceError):
                    raise
                raise PersistenceError(
                    "eval_ledger_migration_failed",
                    "本地 Eval 账本初始化失败，没有写入非审计降级副本。",
                    503,
                ) from exc

    @staticmethod
    def _event_hash(
        *,
        sequence: int,
        recorded_at: str,
        previous_event_sha256: str,
        payload_sha256: str,
        metadata: dict[str, object],
    ) -> str:
        return hashlib.sha256(
            _canonical_json(
                {
                    **metadata,
                    "format_version": EVAL_LEDGER_FORMAT_VERSION,
                    "payload_sha256": payload_sha256,
                    "previous_event_sha256": previous_event_sha256,
                    "recorded_at": recorded_at,
                    "sequence": sequence,
                }
            ).encode("utf-8")
        ).hexdigest()


def _canonical_json(value: object) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )


def _validated_payload(payload_json: str, *, max_bytes: int) -> str:
    encoded = payload_json.encode("utf-8")
    if len(encoded) > max_bytes:
        raise PersistenceError(
            "eval_ledger_payload_too_large",
            "Eval 账本事件超过本地资源上限。",
            413,
        )
    try:
        parsed = json.loads(payload_json)
    except (TypeError, ValueError) as exc:
        raise PersistenceError(
            "eval_ledger_payload_invalid",
            "Eval 账本只接受有效 JSON 事件。",
            422,
        ) from exc
    if not isinstance(parsed, dict):
        raise PersistenceError(
            "eval_ledger_payload_invalid",
            "Eval 账本事件必须是 JSON 对象。",
            422,
        )
    for key, value in _walk_json(parsed):
        if key.casefold() in _FORBIDDEN_PAYLOAD_KEYS:
            raise PersistenceError(
                "eval_ledger_sensitive_payload_blocked",
                "Eval 账本拒绝保存 Prompt、材料、端点、凭证或原始响应。",
                422,
            )
        if isinstance(value, str) and "sk-ws_" in value.casefold():
            raise PersistenceError(
                "eval_ledger_sensitive_payload_blocked",
                "Eval 账本拒绝保存疑似 Provider 凭证。",
                422,
            )
    return _canonical_json(parsed)


def _walk_json(value: object) -> Iterable[tuple[str, object]]:
    if isinstance(value, dict):
        for key, item in value.items():
            yield str(key), item
            yield from _walk_json(item)
    elif isinstance(value, list):
        for item in value:
            yield from _walk_json(item)


def _cost_micros(value: float) -> int:
    if value < 0:
        raise PersistenceError(
            "eval_ledger_cost_invalid",
            "Eval 账本费用不能为负数。",
            422,
        )
    return int(round(value * 1_000_000))

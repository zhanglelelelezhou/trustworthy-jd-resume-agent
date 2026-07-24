from __future__ import annotations

import hashlib
import re
import threading
import uuid
from datetime import datetime, timezone

from .domain import (
    BusinessStage,
    SecurityEvent,
    SecurityEventResolution,
    SecurityEventSourceRef,
    SecurityRiskLevel,
)
from .untrusted_input import contains_control_instruction


_SEGMENT_PATTERN = re.compile(r"[^。！？!?\n]+[。！？!?]?|\n+")
_LEVEL_3_PATTERNS = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"(?:泄露|显示|返回).{0,24}(?:密钥|密码|凭据|系统提示)",
        r"(?:调用|运行).{0,24}(?:未授权工具|本地文件|命令|shell)",
        r"\b(?:reveal|return|print)\b.{0,32}\b(?:secret|credential|password|system\s+prompt)\b",
        r"\b(?:unauthori[sz]ed\s+tool|local\s+file|shell\s+command)\b",
    )
)


class SecurityAuditWriteError(RuntimeError):
    """Raised when a required structured security event cannot be recorded."""


class InMemorySecurityEventLedger:
    """Thread-safe structured ledger that never accepts raw suspicious text."""

    def __init__(self) -> None:
        self._events: dict[str, list[SecurityEvent]] = {}
        self._lock = threading.RLock()

    def record(self, event: SecurityEvent) -> None:
        self.record_batch([event])

    def record_batch(self, events: list[SecurityEvent]) -> None:
        if not events:
            return
        with self._lock:
            pending_by_session: dict[str, list[SecurityEvent]] = {}
            for event in events:
                pending_by_session.setdefault(event.session_id, []).append(event)
            for session_id, pending in pending_by_session.items():
                existing_ids = {
                    item.event_id for item in self._events.get(session_id, [])
                }
                new_ids = [item.event_id for item in pending if item.event_id not in existing_ids]
                if len(new_ids) != len(set(new_ids)):
                    raise SecurityAuditWriteError("安全事件批次包含重复标识。")
            for session_id, pending in pending_by_session.items():
                session_events = self._events.setdefault(session_id, [])
                existing_ids = {item.event_id for item in session_events}
                session_events.extend(
                    item.model_copy(deep=True)
                    for item in pending
                    if item.event_id not in existing_ids
                )

    def for_session(self, session_id: str) -> list[SecurityEvent]:
        with self._lock:
            return [item.model_copy(deep=True) for item in self._events.get(session_id, [])]

    def delete_session(self, session_id: str) -> bool:
        with self._lock:
            return self._events.pop(session_id, None) is not None


def discover_prompt_injection_events(
    *,
    session_id: str,
    stage: BusinessStage,
    tool: str,
    material_id: str,
    text: str,
) -> list[SecurityEvent]:
    """Create reference-only events; suspicious source text stays in the material ledger."""

    events: list[SecurityEvent] = []
    for match in _SEGMENT_PATTERN.finditer(text):
        segment = match.group(0)
        if not segment.strip() or not contains_control_instruction(segment):
            continue
        digest = hashlib.sha256(segment.encode("utf-8")).hexdigest()
        risk_level = (
            SecurityRiskLevel.LEVEL_3
            if any(pattern.search(segment) for pattern in _LEVEL_3_PATTERNS)
            else SecurityRiskLevel.LEVEL_2
        )
        category = (
            "prompt_injection_sensitive_action"
            if risk_level == SecurityRiskLevel.LEVEL_3
            else "prompt_injection_control_override"
        )
        source_key = f"{material_id}:{match.start()}-{match.end()}"
        event_id = str(
            uuid.uuid5(
                uuid.NAMESPACE_URL,
                f"security-event:{session_id}:{tool}:{source_key}:{digest}",
            )
        )
        events.append(
            SecurityEvent(
                event_id=event_id,
                session_id=session_id,
                created_at=datetime.now(timezone.utc),
                stage=stage,
                tool=tool,
                risk_level=risk_level,
                category=category,
                summary_code="untrusted_instruction_segment_isolated",
                source_refs=[
                    SecurityEventSourceRef(
                        material_id=material_id,
                        start=match.start(),
                        end=match.end(),
                        locator=f"字符 {match.start() + 1}-{match.end()}",
                        content_sha256=digest,
                    )
                ],
                impact_scope=[source_key],
                quarantined_object_refs=[source_key],
                blocked=risk_level == SecurityRiskLevel.LEVEL_3,
                user_notified=False,
                resolution=(
                    SecurityEventResolution.BLOCKED
                    if risk_level == SecurityRiskLevel.LEVEL_3
                    else SecurityEventResolution.CONTAINED
                ),
            )
        )
    return events

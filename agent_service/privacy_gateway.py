from __future__ import annotations

import hashlib
import json
import math
import re
import secrets
import threading
import uuid
from collections.abc import Callable
from datetime import datetime, timezone
from enum import Enum
from typing import Literal

from pydantic import Field, model_validator

from .domain import (
    BusinessStage,
    SecurityEvent,
    SecurityEventResolution,
    SecurityEventSourceRef,
    SecurityRiskLevel,
    StrictModel,
)
from .errors import OutboundGatewayError, ProviderInvocationError
from .provider import (
    ProviderAdapter,
    ProviderResponse,
    _mint_gateway_request,
)
from .security_events import InMemorySecurityEventLedger, SecurityAuditWriteError


class PrivacyDataClass(str, Enum):
    DIRECT_IDENTITY = "direct_identity"
    JOB_SENSITIVE = "job_sensitive"
    CREDENTIAL = "credential"
    THIRD_PARTY_REGULATED = "third_party_regulated"
    DERIVED_METADATA = "derived_metadata"


class ModelExecutionKind(str, Enum):
    RUNTIME = "runtime"
    MODEL_EVAL = "model_eval"


class BudgetScope(str, Enum):
    RUNTIME_SESSION = "runtime_session"
    RUNTIME_MONTH = "runtime_month"
    MODEL_EVAL = "model_eval"


class OutboundAuditStatus(str, Enum):
    APPROVED = "approved"
    SUCCEEDED = "succeeded"
    BLOCKED = "blocked"
    FAILED = "failed"


class OutboundField(StrictModel):
    name: str = Field(min_length=1)
    value: str
    data_class: PrivacyDataClass
    source_refs: list[str] = Field(min_length=1)
    media_type: Literal["text/plain", "application/json"] = "text/plain"


class IdentityValue(StrictModel):
    identity_id: str = Field(min_length=1)
    kind: str = Field(min_length=1)
    value: str = Field(min_length=1)


class GatewayCallRequest(StrictModel):
    call_id: str = Field(min_length=1)
    session_id: str = Field(min_length=1)
    tool: str = Field(min_length=1)
    stage: BusinessStage
    input_state_version: int = Field(ge=1)
    provider_id: str = Field(min_length=1)
    endpoint: str = Field(min_length=1)
    model_snapshot: str = Field(min_length=1)
    purpose: str = Field(min_length=1)
    fields: list[OutboundField] = Field(min_length=1)
    identities: list[IdentityValue] = Field(default_factory=list)
    output_contract: str = Field(min_length=1)
    max_output_tokens: int = Field(gt=0)
    consent_id: str = Field(min_length=1)
    execution_kind: ModelExecutionKind
    budget_account_ids: list[str] = Field(min_length=1)
    classification_complete: Literal[True] = True
    synthetic_material: bool

    @model_validator(mode="after")
    def validate_unique_inputs(self) -> "GatewayCallRequest":
        field_names = [field.name for field in self.fields]
        if len(field_names) != len(set(field_names)):
            raise ValueError("出站请求不能包含重复字段名。")
        identity_ids = [item.identity_id for item in self.identities]
        identity_values = [item.value for item in self.identities]
        if len(identity_ids) != len(set(identity_ids)):
            raise ValueError("本地身份项标识不能重复。")
        if len(identity_values) != len(set(identity_values)):
            raise ValueError("同一身份原值不能以多个身份项重复注册。")
        if len(self.budget_account_ids) != len(set(self.budget_account_ids)):
            raise ValueError("预算账户不能重复。")
        return self


class ProviderConsentRecord(StrictModel):
    consent_id: str = Field(min_length=1)
    provider_id: str = Field(min_length=1)
    endpoint: str = Field(min_length=1)
    purposes: list[str] = Field(min_length=1)
    allowed_data_classes: list[PrivacyDataClass] = Field(min_length=1)
    training_use_disabled: Literal[True] = True
    retention_rule: str = Field(min_length=1)
    privacy_policy_version: str = Field(min_length=1)
    granted_at: datetime
    revoked_at: datetime | None = None


class ConsentRegistry:
    def __init__(self) -> None:
        self._items: dict[str, ProviderConsentRecord] = {}
        self._lock = threading.RLock()

    def grant(self, consent: ProviderConsentRecord) -> None:
        with self._lock:
            self._items[consent.consent_id] = consent.model_copy(deep=True)

    def get(self, consent_id: str) -> ProviderConsentRecord | None:
        with self._lock:
            item = self._items.get(consent_id)
            return item.model_copy(deep=True) if item else None

    def revoke(self, consent_id: str, revoked_at: datetime | None = None) -> None:
        with self._lock:
            item = self._items.get(consent_id)
            if item:
                self._items[consent_id] = item.model_copy(
                    update={"revoked_at": revoked_at or datetime.now(timezone.utc)}
                )


class BudgetAccount(StrictModel):
    account_id: str = Field(min_length=1)
    scope: BudgetScope
    hard_limit_yuan: float = Field(gt=0)
    spent_yuan: float = Field(default=0, ge=0)
    reserved_yuan: float = Field(default=0, ge=0)


class BudgetManager:
    def __init__(self) -> None:
        self._accounts: dict[str, BudgetAccount] = {}
        self._reservations: dict[str, tuple[list[str], float]] = {}
        self._seen_call_ids: set[str] = set()
        self._lock = threading.RLock()

    def add_account(self, account: BudgetAccount) -> None:
        with self._lock:
            self._accounts[account.account_id] = account.model_copy(deep=True)

    def snapshot(self, account_id: str) -> BudgetAccount:
        with self._lock:
            account = self._accounts.get(account_id)
            if account is None:
                raise OutboundGatewayError("budget_account_missing", "模型预算账户不存在。", 409)
            return account.model_copy(deep=True)

    def reserve(
        self,
        *,
        call_id: str,
        account_ids: list[str],
        execution_kind: ModelExecutionKind,
        worst_case_cost_yuan: float,
    ) -> None:
        with self._lock:
            if call_id in self._seen_call_ids:
                raise OutboundGatewayError("duplicate_model_call", "模型调用标识已经使用。", 409)
            accounts: list[BudgetAccount] = []
            for account_id in account_ids:
                account = self._accounts.get(account_id)
                if account is None:
                    raise OutboundGatewayError("budget_account_missing", "模型预算账户不存在。", 409)
                accounts.append(account)
            scopes = {account.scope for account in accounts}
            required = (
                {BudgetScope.RUNTIME_SESSION, BudgetScope.RUNTIME_MONTH}
                if execution_kind == ModelExecutionKind.RUNTIME
                else {BudgetScope.MODEL_EVAL}
            )
            if scopes != required:
                raise OutboundGatewayError(
                    "budget_scope_mismatch",
                    "当前模型调用没有绑定完整且隔离的预算范围。",
                    409,
                )
            if any(
                account.spent_yuan + account.reserved_yuan + worst_case_cost_yuan
                > account.hard_limit_yuan + 1e-9
                for account in accounts
            ):
                raise OutboundGatewayError(
                    "model_budget_exceeded",
                    "预计最坏费用会超过硬预算，模型调用已在发送前暂停。",
                    409,
                )
            for account in accounts:
                account.reserved_yuan += worst_case_cost_yuan
            self._reservations[call_id] = (account_ids.copy(), worst_case_cost_yuan)
            self._seen_call_ids.add(call_id)

    def release(self, call_id: str) -> None:
        with self._lock:
            reservation = self._reservations.pop(call_id, None)
            if not reservation:
                return
            account_ids, reserved = reservation
            for account_id in account_ids:
                account = self._accounts[account_id]
                account.reserved_yuan = max(0.0, account.reserved_yuan - reserved)

    def commit(self, call_id: str, actual_cost_yuan: float) -> None:
        with self._lock:
            reservation = self._reservations.pop(call_id, None)
            if reservation is None:
                raise OutboundGatewayError("budget_reservation_missing", "模型调用缺少预算预留。", 500)
            account_ids, reserved = reservation
            for account_id in account_ids:
                account = self._accounts[account_id]
                account.reserved_yuan = max(0.0, account.reserved_yuan - reserved)
                account.spent_yuan += actual_cost_yuan


class OutboundAuditEvent(StrictModel):
    event_id: str = Field(min_length=1)
    call_id: str = Field(min_length=1)
    created_at: datetime
    status: OutboundAuditStatus
    session_id: str = Field(min_length=1)
    tool: str = Field(min_length=1)
    stage: BusinessStage
    source_refs: list[str] = Field(min_length=1)
    data_classes: list[PrivacyDataClass] = Field(min_length=1)
    provider_id: str = Field(min_length=1)
    model_snapshot: str = Field(min_length=1)
    adapter_version: str = Field(min_length=1)
    consent_id: str = Field(min_length=1)
    privacy_policy_version: str = Field(min_length=1)
    payload_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    estimated_or_actual_cost_yuan: float = Field(ge=0)
    failure_code: str | None = None


class InMemoryOutboundAuditLedger:
    def __init__(self) -> None:
        self._events: list[OutboundAuditEvent] = []
        self._lock = threading.RLock()

    def record(self, event: OutboundAuditEvent) -> None:
        with self._lock:
            if any(item.event_id == event.event_id for item in self._events):
                return
            self._events.append(event.model_copy(deep=True))

    def all(self) -> list[OutboundAuditEvent]:
        with self._lock:
            return [item.model_copy(deep=True) for item in self._events]


class LocalIdentityVault:
    _placeholder_pattern = re.compile(r"⟦LOCAL_ID_[A-Z0-9_]+_[A-F0-9]{16}⟧")

    def __init__(self) -> None:
        self._mappings: dict[str, dict[str, str]] = {}
        self._lock = threading.RLock()

    def has_placeholder_collision(self, text: str) -> bool:
        return bool(self._placeholder_pattern.search(text))

    def redact(
        self,
        *,
        session_id: str,
        text: str,
        identities: list[IdentityValue],
    ) -> tuple[str, set[str]]:
        if self.has_placeholder_collision(text):
            raise OutboundGatewayError(
                "identity_placeholder_collision",
                "材料包含保留的身份占位符格式，出站请求已关闭失败。",
                422,
            )
        with self._lock:
            mapping = self._mappings.setdefault(session_id, {})
            redacted = text
            used: set[str] = set()
            for identity in sorted(identities, key=lambda item: len(item.value), reverse=True):
                placeholder = next(
                    (key for key, value in mapping.items() if value == identity.value),
                    None,
                )
                if placeholder is None:
                    safe_kind = re.sub(r"[^A-Z0-9_]", "_", identity.kind.upper())[:24] or "VALUE"
                    placeholder = f"⟦LOCAL_ID_{safe_kind}_{secrets.token_hex(8).upper()}⟧"
                    mapping[placeholder] = identity.value
                if identity.value in redacted:
                    redacted = redacted.replace(identity.value, placeholder)
                    used.add(placeholder)
            return redacted, used

    def validate_provider_output(self, *, session_id: str, text: str) -> None:
        with self._lock:
            mapping = self._mappings.get(session_id, {})
            present = set(self._placeholder_pattern.findall(text))
            text_without_valid_placeholders = self._placeholder_pattern.sub("", text)
            if any(item not in mapping for item in present) or "LOCAL_ID_" in text_without_valid_placeholders:
                raise OutboundGatewayError(
                    "unknown_identity_placeholder",
                    "模型输出包含未知或损坏的身份占位符。",
                    422,
                )

    def restore_for_final(
        self,
        *,
        session_id: str,
        text: str,
        final_version_approved: bool,
    ) -> str:
        if not final_version_approved:
            raise OutboundGatewayError(
                "identity_restore_not_allowed",
                "身份信息只能在最终版本通过全部门禁后于本地回填。",
                409,
            )
        self.validate_provider_output(session_id=session_id, text=text)
        with self._lock:
            restored = text
            for placeholder, value in self._mappings.get(session_id, {}).items():
                restored = restored.replace(placeholder, value)
            return restored


class GatewayPolicy(StrictModel):
    version: str = Field(min_length=1)
    provider_id: str = Field(min_length=1)
    endpoint: str = Field(min_length=1)
    allowed_model_snapshots: list[str] = Field(min_length=1)
    privacy_policy_version: str = Field(min_length=1)
    price_version: str = Field(min_length=1)
    input_price_yuan_per_1k_tokens: float = Field(ge=0)
    output_price_yuan_per_1k_tokens: float = Field(ge=0)
    request_overhead_tokens: int = Field(default=0, ge=0)
    max_priced_input_tokens: int | None = Field(default=None, gt=0)


class GatewayResponse(StrictModel):
    call_id: str
    provider_request_id: str
    model_snapshot: str
    output_text: str
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    actual_cost_yuan: float = Field(ge=0)


TOOL_FIELD_POLICY: dict[str, dict[str, set[PrivacyDataClass]]] = {
    "extract_job_requirements": {
        "job_description": {PrivacyDataClass.JOB_SENSITIVE},
    },
    "extract_resume_evidence": {
        "resume_text": {PrivacyDataClass.JOB_SENSITIVE},
        "additional_materials": {PrivacyDataClass.JOB_SENSITIVE},
    },
    "match_requirements_to_evidence": {
        "requirements": {PrivacyDataClass.DERIVED_METADATA},
        "evidence": {PrivacyDataClass.JOB_SENSITIVE, PrivacyDataClass.DERIVED_METADATA},
    },
    "generate_clarification_questions": {
        "gaps": {PrivacyDataClass.DERIVED_METADATA},
        "evidence_fragments": {PrivacyDataClass.JOB_SENSITIVE},
        "question_history_index": {PrivacyDataClass.DERIVED_METADATA},
    },
    "validate_user_evidence": {
        "question": {PrivacyDataClass.DERIVED_METADATA},
        "answer": {PrivacyDataClass.JOB_SENSITIVE},
        "requirements": {PrivacyDataClass.DERIVED_METADATA},
        "evidence": {PrivacyDataClass.JOB_SENSITIVE, PrivacyDataClass.DERIVED_METADATA},
        "conflicts": {PrivacyDataClass.DERIVED_METADATA},
    },
    "generate_resume_optimization_plan": {
        "requirements": {PrivacyDataClass.DERIVED_METADATA},
        "resume_structure": {PrivacyDataClass.JOB_SENSITIVE},
        "evidence": {PrivacyDataClass.JOB_SENSITIVE, PrivacyDataClass.DERIVED_METADATA},
        "matches": {PrivacyDataClass.DERIVED_METADATA},
        "gaps": {PrivacyDataClass.DERIVED_METADATA},
    },
    "generate_targeted_resume": {
        "optimization_plan": {PrivacyDataClass.DERIVED_METADATA},
        "available_facts": {PrivacyDataClass.JOB_SENSITIVE},
        "requirements": {PrivacyDataClass.DERIVED_METADATA},
        "target_structure": {PrivacyDataClass.JOB_SENSITIVE},
        "preserve_constraints": {PrivacyDataClass.DERIVED_METADATA},
    },
    "review_resume_and_generate_defense_pack": {
        "job_description": {PrivacyDataClass.JOB_SENSITIVE},
        "requirements": {PrivacyDataClass.DERIVED_METADATA},
        "resume": {PrivacyDataClass.JOB_SENSITIVE},
        "available_facts": {PrivacyDataClass.JOB_SENSITIVE},
        "source_chain": {PrivacyDataClass.DERIVED_METADATA},
        "rule_metrics": {PrivacyDataClass.DERIVED_METADATA},
    },
    "automatic_repair": {
        "resume": {PrivacyDataClass.JOB_SENSITIVE},
        "review_findings": {PrivacyDataClass.DERIVED_METADATA},
        "optimization_plan": {PrivacyDataClass.DERIVED_METADATA},
        "available_facts": {PrivacyDataClass.JOB_SENSITIVE},
        "source_chain": {PrivacyDataClass.DERIVED_METADATA},
        "allowed_locations": {PrivacyDataClass.DERIVED_METADATA},
    },
    "model_eval_runner": {
        "synthetic_eval_case": {PrivacyDataClass.JOB_SENSITIVE, PrivacyDataClass.DERIVED_METADATA},
    },
}


_CREDENTIAL_PATTERNS = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"\bsk-[A-Za-z0-9_-]{12,}\b",
        r"\bLTAI[A-Za-z0-9]{12,}\b",
        r"\bBearer\s+[A-Za-z0-9._~+/-]{8,}\b",
        r"(?:api[_ -]?key|access[_ -]?token|password|passwd|cookie)\s*[:=]\s*['\"]?[^\s'\",;]{6,}",
        r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----",
        r"[a-z][a-z0-9+.-]*://[^\s/:]+:[^\s/@]+@",
    )
)
_DIRECT_IDENTITY_PATTERNS = (
    re.compile(r"(?<![\w.+-])[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}(?![\w.-])", re.IGNORECASE),
    re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)"),
)


def contains_outbound_credential(text: str) -> bool:
    return any(pattern.search(text) for pattern in _CREDENTIAL_PATTERNS)


def contains_direct_identity(text: str) -> bool:
    return any(pattern.search(text) for pattern in _DIRECT_IDENTITY_PATTERNS)


class OutboundPrivacyGateway:
    def __init__(
        self,
        *,
        policy: GatewayPolicy,
        provider_adapter: ProviderAdapter,
        consent_registry: ConsentRegistry,
        budget_manager: BudgetManager,
        audit_ledger: InMemoryOutboundAuditLedger,
        security_event_ledger: InMemorySecurityEventLedger,
        identity_vault: LocalIdentityVault,
        state_version_resolver: Callable[[str], int],
    ) -> None:
        self.policy = policy
        self.provider_adapter = provider_adapter
        self.consent_registry = consent_registry
        self.budget_manager = budget_manager
        self.audit_ledger = audit_ledger
        self.security_event_ledger = security_event_ledger
        self.identity_vault = identity_vault
        self.state_version_resolver = state_version_resolver

    def invoke(self, request: GatewayCallRequest) -> GatewayResponse:
        metadata_hash = hashlib.sha256(
            f"{request.call_id}:{request.tool}:{request.input_state_version}".encode("utf-8")
        ).hexdigest()
        self._validate_provider_binding(request, metadata_hash)
        self._validate_tool_scope(request, metadata_hash)
        self._validate_consent(request, metadata_hash)
        if any(self._contains_credential(identity.value) for identity in request.identities):
            self._reject(
                request,
                category="credential_exposure",
                code="credential_identity_alias_blocked",
                message="密钥或凭证不能伪装成本地身份项绕过出站扫描。",
                payload_hash=metadata_hash,
            )
        if self.state_version_resolver(request.session_id) != request.input_state_version:
            self._reject(
                request,
                category="stale_input_state",
                code="outbound_state_stale",
                message="出站前状态版本已变化，旧请求已丢弃。",
                payload_hash=metadata_hash,
            )

        sanitized_fields: dict[str, str] = {}
        source_refs = sorted({ref for field in request.fields for ref in field.source_refs})
        data_classes = sorted({field.data_class for field in request.fields}, key=lambda item: item.value)
        for field in request.fields:
            if field.data_class in {
                PrivacyDataClass.CREDENTIAL,
                PrivacyDataClass.THIRD_PARTY_REGULATED,
                PrivacyDataClass.DIRECT_IDENTITY,
            }:
                self._reject(
                    request,
                    category="forbidden_data_class",
                    code="outbound_data_class_forbidden",
                    message="当前数据类别必须在本地清理，不能获得云端发送授权。",
                    payload_hash=metadata_hash,
                )
            try:
                redacted, _used = self.identity_vault.redact(
                    session_id=request.session_id,
                    text=field.value,
                    identities=request.identities,
                )
            except OutboundGatewayError as exc:
                self._reject(
                    request,
                    category="identity_placeholder_integrity",
                    code=exc.code,
                    message=exc.message,
                    payload_hash=metadata_hash,
                )
            if self._contains_credential(redacted):
                self._reject(
                    request,
                    category="credential_exposure",
                    code="credential_outbound_blocked",
                    message="检测到密钥或凭证，用户同意不能覆盖出站禁令。",
                    payload_hash=metadata_hash,
                )
            if self._contains_direct_identity(redacted):
                self._reject(
                    request,
                    category="direct_identity_exposure",
                    code="direct_identity_outbound_blocked",
                    message="检测到尚未被本地占位的直接身份信息。",
                    payload_hash=metadata_hash,
                )
            sanitized_fields[field.name] = redacted

        payload = json.dumps(
            {
                "tool": request.tool,
                "purpose": request.purpose,
                "context": sanitized_fields,
                "output_contract": request.output_contract,
            },
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        )
        payload_hash = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        if self._contains_credential(payload) or self._contains_direct_identity(payload):
            self._reject(
                request,
                category="serialized_payload_sensitive_data",
                code="serialized_payload_blocked",
                message="序列化后的最终载荷没有通过敏感信息复检。",
                payload_hash=payload_hash,
            )

        payload_bytes = len(payload.encode("utf-8"))
        estimated_input_tokens = (
            max(1, math.ceil(payload_bytes / 4)) + self.policy.request_overhead_tokens
        )
        budgeted_input_tokens = estimated_input_tokens
        if self.policy.max_priced_input_tokens is not None:
            # UTF-8 byte length is deliberately used as a conservative tokenizer-independent
            # ceiling. This prevents a request from silently entering an uncertified price tier.
            budgeted_input_tokens = payload_bytes + self.policy.request_overhead_tokens
            if budgeted_input_tokens > self.policy.max_priced_input_tokens:
                self._reject(
                    request,
                    category="pricing_boundary",
                    code="provider_pricing_tier_exceeded",
                    message="出站载荷可能超过已认证计费区间，模型调用已在发送前暂停。",
                    payload_hash=payload_hash,
                )
        worst_case_cost = self._cost(
            input_tokens=budgeted_input_tokens,
            output_tokens=request.max_output_tokens,
        )
        try:
            self.budget_manager.reserve(
                call_id=request.call_id,
                account_ids=request.budget_account_ids,
                execution_kind=request.execution_kind,
                worst_case_cost_yuan=worst_case_cost,
            )
        except OutboundGatewayError as exc:
            self._reject(
                request,
                category="budget_preflight",
                code=exc.code,
                message=exc.message,
                payload_hash=payload_hash,
            )

        consent = self.consent_registry.get(request.consent_id)
        assert consent is not None
        approved_audit = self._audit_event(
            request=request,
            status=OutboundAuditStatus.APPROVED,
            source_refs=source_refs,
            data_classes=data_classes,
            payload_hash=payload_hash,
            input_tokens=budgeted_input_tokens,
            output_tokens=request.max_output_tokens,
            cost=worst_case_cost,
            consent=consent,
        )
        try:
            self.audit_ledger.record(approved_audit)
        except Exception as exc:
            self.budget_manager.release(request.call_id)
            self._record_security_event(
                request,
                category="outbound_audit_failure",
                code="outbound_audit_failed",
                payload_hash=payload_hash,
            )
            raise OutboundGatewayError(
                "outbound_audit_failed",
                "出站审计写入失败，请求未发送。",
                500,
            ) from exc

        approved_request = _mint_gateway_request(
            call_id=request.call_id,
            provider_id=request.provider_id,
            endpoint=request.endpoint,
            model_snapshot=request.model_snapshot,
            payload=payload,
            output_contract=request.output_contract,
            max_output_tokens=request.max_output_tokens,
            synthetic_material=request.synthetic_material,
        )
        try:
            provider_response = self.provider_adapter.invoke(approved_request)
        except (ProviderInvocationError, OutboundGatewayError) as exc:
            self.budget_manager.release(request.call_id)
            self._record_failure_audit(
                request=request,
                source_refs=source_refs,
                data_classes=data_classes,
                payload_hash=payload_hash,
                estimated_input_tokens=estimated_input_tokens,
                failure_code=exc.code,
                consent=consent,
            )
            raise

        actual_cost = self._cost(
            input_tokens=provider_response.usage.input_tokens,
            output_tokens=provider_response.usage.output_tokens,
        )
        self.budget_manager.commit(request.call_id, actual_cost)
        try:
            self._validate_provider_response(request, provider_response)
        except OutboundGatewayError as exc:
            self._record_security_event(
                request,
                category="provider_output_boundary",
                code=exc.code,
                payload_hash=payload_hash,
            )
            self._record_failure_audit(
                request=request,
                source_refs=source_refs,
                data_classes=data_classes,
                payload_hash=payload_hash,
                estimated_input_tokens=provider_response.usage.input_tokens,
                failure_code=exc.code,
                consent=consent,
                output_tokens=provider_response.usage.output_tokens,
                cost=actual_cost,
            )
            raise

        success_audit = self._audit_event(
            request=request,
            status=OutboundAuditStatus.SUCCEEDED,
            source_refs=source_refs,
            data_classes=data_classes,
            payload_hash=payload_hash,
            input_tokens=provider_response.usage.input_tokens,
            output_tokens=provider_response.usage.output_tokens,
            cost=actual_cost,
            consent=consent,
        )
        try:
            self.audit_ledger.record(success_audit)
        except Exception as exc:
            self._record_security_event(
                request,
                category="outbound_audit_failure",
                code="outbound_completion_audit_failed",
                payload_hash=payload_hash,
            )
            raise OutboundGatewayError(
                "outbound_completion_audit_failed",
                "Provider 已返回，但完成审计失败，响应没有进入 Agent。",
                500,
            ) from exc
        return GatewayResponse(
            call_id=request.call_id,
            provider_request_id=provider_response.provider_request_id,
            model_snapshot=provider_response.model_snapshot,
            output_text=provider_response.output_text,
            input_tokens=provider_response.usage.input_tokens,
            output_tokens=provider_response.usage.output_tokens,
            actual_cost_yuan=actual_cost,
        )

    def _validate_provider_binding(self, request: GatewayCallRequest, payload_hash: str) -> None:
        if (
            request.provider_id != self.policy.provider_id
            or request.endpoint != self.policy.endpoint
            or request.provider_id != self.provider_adapter.provider_id
            or request.endpoint != self.provider_adapter.endpoint
            or request.model_snapshot not in self.policy.allowed_model_snapshots
        ):
            self._reject(
                request,
                category="provider_binding",
                code="provider_not_authorized",
                message="请求不属于当前唯一认证 Provider、端点或模型快照。",
                payload_hash=payload_hash,
            )

    def _validate_tool_scope(self, request: GatewayCallRequest, payload_hash: str) -> None:
        field_policy = TOOL_FIELD_POLICY.get(request.tool)
        if field_policy is None:
            self._reject(
                request,
                category="tool_scope",
                code="tool_cloud_access_forbidden",
                message="当前工具没有云模型调用权限。",
                payload_hash=payload_hash,
            )
        assert field_policy is not None
        for field in request.fields:
            allowed_classes = field_policy.get(field.name)
            if allowed_classes is None or field.data_class not in allowed_classes:
                self._reject(
                    request,
                    category="tool_scope",
                    code="tool_field_not_authorized",
                    message="工具请求了职责之外的字段或数据类别。",
                    payload_hash=payload_hash,
                )
        required_names = set(field_policy)
        actual_names = {field.name for field in request.fields}
        if request.tool in {
            "extract_job_requirements",
            "extract_resume_evidence",
            "model_eval_runner",
        } and not actual_names.intersection(required_names):
            self._reject(
                request,
                category="tool_scope",
                code="tool_context_missing",
                message="工具缺少履行职责所需的最小 Context。",
                payload_hash=payload_hash,
            )

    def _validate_consent(self, request: GatewayCallRequest, payload_hash: str) -> None:
        consent = self.consent_registry.get(request.consent_id)
        data_classes = {field.data_class for field in request.fields}
        if (
            consent is None
            or consent.revoked_at is not None
            or consent.provider_id != request.provider_id
            or consent.endpoint != request.endpoint
            or consent.privacy_policy_version != self.policy.privacy_policy_version
            or request.purpose not in consent.purposes
            or not data_classes.issubset(set(consent.allowed_data_classes))
        ):
            self._reject(
                request,
                category="privacy_consent",
                code="provider_consent_invalid",
                message="云调用同意缺失、已撤回或与当前用途和隐私版本不匹配。",
                payload_hash=payload_hash,
            )

    def _validate_provider_response(
        self,
        request: GatewayCallRequest,
        response: ProviderResponse,
    ) -> None:
        if response.model_snapshot != request.model_snapshot:
            raise OutboundGatewayError(
                "provider_model_mismatch",
                "Provider 返回了未经本次请求授权的模型快照。",
                502,
            )
        if response.usage.output_tokens > request.max_output_tokens:
            raise OutboundGatewayError(
                "provider_output_budget_exceeded",
                "Provider 输出超出本次批准的上限。",
                502,
            )
        if self._contains_credential(response.output_text) or self._contains_direct_identity(
            response.output_text
        ):
            raise OutboundGatewayError(
                "provider_sensitive_output",
                "Provider 输出包含不允许进入状态的敏感信息。",
                422,
            )
        self.identity_vault.validate_provider_output(
            session_id=request.session_id,
            text=response.output_text,
        )

    def _reject(
        self,
        request: GatewayCallRequest,
        *,
        category: str,
        code: str,
        message: str,
        payload_hash: str,
    ) -> None:
        self._record_security_event(
            request,
            category=category,
            code=code,
            payload_hash=payload_hash,
        )
        raise OutboundGatewayError(code, message, 409 if "budget" in code or "state" in code else 422)

    def _record_security_event(
        self,
        request: GatewayCallRequest,
        *,
        category: str,
        code: str,
        payload_hash: str,
    ) -> None:
        event = SecurityEvent(
            event_id=str(uuid.uuid4()),
            session_id=request.session_id,
            created_at=datetime.now(timezone.utc),
            stage=request.stage,
            tool=request.tool,
            risk_level=SecurityRiskLevel.LEVEL_3,
            category=category,
            summary_code=code,
            source_refs=[
                SecurityEventSourceRef(
                    material_id="outbound_gateway_call",
                    start=0,
                    end=1,
                    locator=f"调用 {request.call_id}",
                    content_sha256=payload_hash,
                )
            ],
            impact_scope=[request.call_id],
            quarantined_object_refs=[request.call_id],
            blocked=True,
            user_notified=False,
            resolution=SecurityEventResolution.BLOCKED,
        )
        try:
            self.security_event_ledger.record(event)
        except Exception as exc:
            raise SecurityAuditWriteError("结构化安全事件写入失败。") from exc

    def _audit_event(
        self,
        *,
        request: GatewayCallRequest,
        status: OutboundAuditStatus,
        source_refs: list[str],
        data_classes: list[PrivacyDataClass],
        payload_hash: str,
        input_tokens: int,
        output_tokens: int,
        cost: float,
        consent: ProviderConsentRecord,
        failure_code: str | None = None,
    ) -> OutboundAuditEvent:
        return OutboundAuditEvent(
            event_id=str(uuid.uuid4()),
            call_id=request.call_id,
            created_at=datetime.now(timezone.utc),
            status=status,
            session_id=request.session_id,
            tool=request.tool,
            stage=request.stage,
            source_refs=source_refs,
            data_classes=data_classes,
            provider_id=request.provider_id,
            model_snapshot=request.model_snapshot,
            adapter_version=self.provider_adapter.adapter_version,
            consent_id=consent.consent_id,
            privacy_policy_version=consent.privacy_policy_version,
            payload_sha256=payload_hash,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            estimated_or_actual_cost_yuan=cost,
            failure_code=failure_code,
        )

    def _record_failure_audit(
        self,
        *,
        request: GatewayCallRequest,
        source_refs: list[str],
        data_classes: list[PrivacyDataClass],
        payload_hash: str,
        estimated_input_tokens: int,
        failure_code: str,
        consent: ProviderConsentRecord,
        output_tokens: int = 0,
        cost: float = 0,
    ) -> None:
        event = self._audit_event(
            request=request,
            status=OutboundAuditStatus.FAILED,
            source_refs=source_refs,
            data_classes=data_classes,
            payload_hash=payload_hash,
            input_tokens=estimated_input_tokens,
            output_tokens=output_tokens,
            cost=cost,
            consent=consent,
            failure_code=failure_code,
        )
        try:
            self.audit_ledger.record(event)
        except Exception as exc:
            self._record_security_event(
                request,
                category="outbound_audit_failure",
                code="outbound_failure_audit_failed",
                payload_hash=payload_hash,
            )
            raise OutboundGatewayError(
                "outbound_failure_audit_failed",
                "Provider 失败记录无法写入，相关阶段必须阻断。",
                500,
            ) from exc

    def _cost(self, *, input_tokens: int, output_tokens: int) -> float:
        return round(
            input_tokens * self.policy.input_price_yuan_per_1k_tokens / 1000
            + output_tokens * self.policy.output_price_yuan_per_1k_tokens / 1000,
            6,
        )

    @staticmethod
    def _contains_credential(text: str) -> bool:
        return contains_outbound_credential(text)

    @staticmethod
    def _contains_direct_identity(text: str) -> bool:
        return contains_direct_identity(text)

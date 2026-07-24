from __future__ import annotations

import hashlib
import json
import math

from pydantic import Field

from .domain import StrictModel
from .errors import OutboundGatewayError
from .privacy_gateway import (
    GatewayCallRequest,
    GatewayPolicy,
    PrivacyDataClass,
    ProviderConsentRecord,
    TOOL_FIELD_POLICY,
    contains_direct_identity,
    contains_outbound_credential,
)


class ReadOnlyOutboundPreflightResult(StrictModel):
    field_names: list[str] = Field(min_length=1)
    source_refs: list[str] = Field(min_length=1)
    data_classes: list[PrivacyDataClass] = Field(min_length=1)
    materialized_payload: str = Field(min_length=1)
    payload_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    payload_utf8_bytes: int = Field(gt=0)
    estimated_input_tokens: int = Field(gt=0)
    budgeted_input_tokens: int = Field(gt=0)
    maximum_output_tokens: int = Field(gt=0)
    worst_case_cost_yuan: float = Field(gt=0)
    provider_binding_verified: bool
    tool_field_scope_verified: bool
    minimum_context_verified: bool
    consent_verified: bool
    state_version_verified: bool
    credential_scan_verified: bool
    direct_identity_scan_verified: bool
    reserved_placeholder_scan_verified: bool
    pricing_tier_verified: bool
    request_audit_written: bool = False
    budget_reservation_created: bool = False
    network_called: bool = False


def inspect_outbound_request_read_only(
    *,
    request: GatewayCallRequest,
    policy: GatewayPolicy,
    consent: ProviderConsentRecord | None,
    current_state_version: int,
) -> ReadOnlyOutboundPreflightResult:
    """Runs the outbound allow-list and cost checks without mutating runtime state."""

    if (
        request.provider_id != policy.provider_id
        or request.endpoint != policy.endpoint
        or request.model_snapshot not in policy.allowed_model_snapshots
    ):
        _reject(
            "provider_not_authorized",
            "预检请求不属于当前认证 Provider、端点或模型快照。",
        )
    field_policy = TOOL_FIELD_POLICY.get(request.tool)
    if field_policy is None:
        _reject("tool_cloud_access_forbidden", "当前工具没有云模型调用权限。")
    assert field_policy is not None
    for field in request.fields:
        allowed_classes = field_policy.get(field.name)
        if allowed_classes is None or field.data_class not in allowed_classes:
            _reject(
                "tool_field_not_authorized",
                "预检请求包含工具职责之外的字段或数据类别。",
            )
    required_names = set(field_policy)
    actual_names = {field.name for field in request.fields}
    if request.tool in {
        "extract_job_requirements",
        "extract_resume_evidence",
        "model_eval_runner",
    } and not actual_names.intersection(required_names):
        _reject("tool_context_missing", "预检请求缺少工具最小 Context。")
    if request.identities:
        _reject(
            "read_only_preflight_identity_values_forbidden",
            "只读预检不能接收或建立真实身份映射。",
        )
    data_classes = {field.data_class for field in request.fields}
    if (
        consent is None
        or consent.revoked_at is not None
        or consent.provider_id != request.provider_id
        or consent.endpoint != request.endpoint
        or consent.privacy_policy_version != policy.privacy_policy_version
        or request.purpose not in consent.purposes
        or not data_classes.issubset(set(consent.allowed_data_classes))
    ):
        _reject(
            "provider_consent_invalid",
            "预检所需云调用同意缺失、失效或绑定不一致。",
        )
    if current_state_version != request.input_state_version:
        _reject("outbound_state_stale", "预检输入状态版本已经变化。")

    sanitized_fields: dict[str, str] = {}
    source_refs = sorted(
        {ref for field in request.fields for ref in field.source_refs}
    )
    for field in request.fields:
        if field.data_class in {
            PrivacyDataClass.CREDENTIAL,
            PrivacyDataClass.THIRD_PARTY_REGULATED,
            PrivacyDataClass.DIRECT_IDENTITY,
        }:
            _reject(
                "outbound_data_class_forbidden",
                "当前数据类别不能进入云端预检载荷。",
            )
        if "⟦LOCAL_ID_" in field.value:
            _reject(
                "identity_placeholder_collision",
                "材料包含保留身份占位符格式。",
            )
        if contains_outbound_credential(field.value):
            _reject("credential_outbound_blocked", "预检字段包含密钥或凭证。")
        if contains_direct_identity(field.value):
            _reject(
                "direct_identity_outbound_blocked",
                "预检字段包含未本地占位的直接身份信息。",
            )
        sanitized_fields[field.name] = field.value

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
    if contains_outbound_credential(payload):
        _reject("serialized_payload_blocked", "最终序列化载荷包含密钥或凭证。")
    if contains_direct_identity(payload):
        _reject("serialized_payload_blocked", "最终序列化载荷包含直接身份信息。")
    payload_bytes = len(payload.encode("utf-8"))
    estimated_input_tokens = (
        max(1, math.ceil(payload_bytes / 4)) + policy.request_overhead_tokens
    )
    budgeted_input_tokens = estimated_input_tokens
    if policy.max_priced_input_tokens is not None:
        budgeted_input_tokens = payload_bytes + policy.request_overhead_tokens
        if budgeted_input_tokens > policy.max_priced_input_tokens:
            _reject(
                "provider_pricing_tier_exceeded",
                "物化载荷超过当前已认证的 Provider 计费区间。",
            )
    worst_case_cost = round(
        budgeted_input_tokens * policy.input_price_yuan_per_1k_tokens / 1000
        + request.max_output_tokens
        * policy.output_price_yuan_per_1k_tokens
        / 1000,
        6,
    )
    if worst_case_cost <= 0:
        _reject("provider_pricing_invalid", "当前价格合同不能形成正数费用上限。")
    return ReadOnlyOutboundPreflightResult(
        field_names=sorted(actual_names),
        source_refs=source_refs,
        data_classes=sorted(data_classes, key=lambda item: item.value),
        materialized_payload=payload,
        payload_sha256=hashlib.sha256(payload.encode("utf-8")).hexdigest(),
        payload_utf8_bytes=payload_bytes,
        estimated_input_tokens=estimated_input_tokens,
        budgeted_input_tokens=budgeted_input_tokens,
        maximum_output_tokens=request.max_output_tokens,
        worst_case_cost_yuan=worst_case_cost,
        provider_binding_verified=True,
        tool_field_scope_verified=True,
        minimum_context_verified=True,
        consent_verified=True,
        state_version_verified=True,
        credential_scan_verified=True,
        direct_identity_scan_verified=True,
        reserved_placeholder_scan_verified=True,
        pricing_tier_verified=True,
    )


def _reject(code: str, message: str) -> None:
    raise OutboundGatewayError(code, message, 422)

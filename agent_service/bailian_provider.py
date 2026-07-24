from __future__ import annotations

import json
import re
from datetime import date
from typing import Literal

import httpx
from pydantic import ConfigDict, Field, field_validator, model_validator

from .credential_store import CredentialVault
from .domain import StrictModel
from .errors import PersistenceError, ProviderInvocationError
from .privacy_gateway import GatewayPolicy
from .provider import ApprovedProviderRequest, ProviderAdapter, ProviderResponse, ProviderUsage


BAILIAN_PROVIDER_ID = "alibaba-cloud-bailian"
BAILIAN_REGION = "cn-beijing"
BAILIAN_MODEL_SNAPSHOT = "qwen3.7-plus-2026-05-26"
BAILIAN_ADAPTER_VERSION = "bailian-openai-chat-v1"
BAILIAN_PRIVACY_POLICY_VERSION = (
    "bailian-service-agreement-2026-04-11+privacy-review-2026-07-16"
)
BAILIAN_PRICE_VERSION = "qwen3.7-plus-2026-05-26-cn-beijing-reviewed-2026-07-16"

_WORKSPACE_ID_PATTERN = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$")
_SYSTEM_INSTRUCTION = (
    "Return exactly one JSON object. Follow the output contract in the user payload. "
    "Do not add Markdown or prose outside the JSON object."
)


def validate_bailian_workspace_api_key(value: str) -> str:
    normalized = value.strip()
    if (
        not normalized.startswith("sk-ws")
        or len(normalized) < 16
        or len(normalized) > 2_048
        or any(ord(character) < 33 or ord(character) > 126 for character in normalized)
    ):
        raise ValueError("只接受当前 Workspace 新版 sk-ws... API Key。")
    return normalized


class BailianCertificationProfile(StrictModel):
    """Versioned evidence and hard boundaries for the first certified-provider candidate."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    workspace_id: str = Field(min_length=1, max_length=63)
    provider_id: Literal[BAILIAN_PROVIDER_ID] = BAILIAN_PROVIDER_ID
    region: Literal[BAILIAN_REGION] = BAILIAN_REGION
    model_snapshot: Literal[BAILIAN_MODEL_SNAPSHOT] = BAILIAN_MODEL_SNAPSHOT
    adapter_version: Literal[BAILIAN_ADAPTER_VERSION] = BAILIAN_ADAPTER_VERSION
    privacy_policy_version: Literal[BAILIAN_PRIVACY_POLICY_VERSION] = (
        BAILIAN_PRIVACY_POLICY_VERSION
    )
    price_version: Literal[BAILIAN_PRICE_VERSION] = BAILIAN_PRICE_VERSION
    reviewed_at: date = date(2026, 7, 16)
    certification_level: Literal["policy-reviewed-adapter-mock-only"] = (
        "policy-reviewed-adapter-mock-only"
    )
    real_material_enabled: Literal[False] = False
    request_overhead_tokens: int = Field(default=128, ge=128, le=128)
    max_priced_input_tokens: int = Field(default=256_000, ge=256_000, le=256_000)
    max_payload_bytes: int = Field(default=200_000, ge=200_000, le=200_000)
    max_response_bytes: int = Field(default=2_000_000, ge=2_000_000, le=2_000_000)
    official_sources: tuple[str, ...] = (
        "https://help.aliyun.com/zh/model-studio/privacy-notice",
        "https://terms.alicdn.com/legal-agreement/terms/common_platform_service/20230728213935489/20230728213935489.html",
        "https://help.aliyun.com/zh/model-studio/compatibility-of-openai-with-dashscope",
        "https://help.aliyun.com/zh/model-studio/model-pricing",
        "https://help.aliyun.com/zh/model-studio/get-api-key/",
    )

    @field_validator("workspace_id")
    @classmethod
    def validate_workspace_id(cls, value: str) -> str:
        normalized = value.strip().casefold()
        if not _WORKSPACE_ID_PATTERN.fullmatch(normalized):
            raise ValueError("百炼 Workspace ID 不能包含点号、路径、端口或其他非 DNS 标签字符。")
        return normalized

    @model_validator(mode="after")
    def validate_certification_evidence(self) -> "BailianCertificationProfile":
        if self.reviewed_at != date(2026, 7, 16) or self.official_sources != (
            "https://help.aliyun.com/zh/model-studio/privacy-notice",
            "https://terms.alicdn.com/legal-agreement/terms/common_platform_service/20230728213935489/20230728213935489.html",
            "https://help.aliyun.com/zh/model-studio/compatibility-of-openai-with-dashscope",
            "https://help.aliyun.com/zh/model-studio/model-pricing",
            "https://help.aliyun.com/zh/model-studio/get-api-key/",
        ):
            raise ValueError("认证复核日期和官方证据链只能随新策略版本在代码中更新。")
        return self

    @property
    def endpoint(self) -> str:
        return (
            f"https://{self.workspace_id}.cn-beijing.maas.aliyuncs.com/"
            "compatible-mode/v1/chat/completions"
        )

    def gateway_policy(self) -> GatewayPolicy:
        return GatewayPolicy(
            version="bailian-gateway-policy-v1",
            provider_id=self.provider_id,
            endpoint=self.endpoint,
            allowed_model_snapshots=[self.model_snapshot],
            privacy_policy_version=self.privacy_policy_version,
            price_version=self.price_version,
            input_price_yuan_per_1k_tokens=0.002,
            output_price_yuan_per_1k_tokens=0.008,
            request_overhead_tokens=self.request_overhead_tokens,
            max_priced_input_tokens=self.max_priced_input_tokens,
        )


class BailianProviderAdapter(ProviderAdapter):
    """Official Bailian chat-completions transport, locked to synthetic data in M4.1."""

    def __init__(
        self,
        *,
        profile: BailianCertificationProfile,
        credential_vault: CredentialVault,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        super().__init__(
            provider_id=profile.provider_id,
            endpoint=profile.endpoint,
            adapter_version=profile.adapter_version,
        )
        self.profile = profile
        self._credential_vault = credential_vault
        self._client = httpx.Client(
            transport=transport,
            timeout=httpx.Timeout(connect=10.0, read=90.0, write=30.0, pool=10.0),
            follow_redirects=False,
            trust_env=False,
            headers={
                "Accept": "application/json",
                "Content-Type": "application/json",
                "User-Agent": "JDResumeAgent/bailian-openai-chat-v1",
            },
        )

    def close(self) -> None:
        self._client.close()

    def _invoke_approved(self, request: ApprovedProviderRequest) -> ProviderResponse:
        if not request.synthetic_material:
            raise ProviderInvocationError(
                "bailian_real_material_not_certified",
                "百炼候选目前只允许合成材料验证；真实简历尚未通过模型 Eval 与启用确认。",
                retryable=False,
            )
        if request.model_snapshot != self.profile.model_snapshot:
            raise ProviderInvocationError(
                "bailian_model_snapshot_not_certified",
                "请求模型不是当前冻结的百炼快照。",
                retryable=False,
            )
        if len(request.payload.encode("utf-8")) > self.profile.max_payload_bytes:
            raise ProviderInvocationError(
                "bailian_payload_too_large",
                "请求载荷超过 M4.1 已认证的大小边界。",
                retryable=False,
            )

        api_key = self._load_api_key()
        body = {
            "model": self.profile.model_snapshot,
            "messages": [
                {"role": "system", "content": _SYSTEM_INSTRUCTION},
                {"role": "user", "content": request.payload},
            ],
            "response_format": {"type": "json_object"},
            "enable_thinking": False,
            "temperature": 0,
            "max_tokens": request.max_output_tokens,
            "stream": False,
        }
        try:
            with self._client.stream(
                "POST",
                self.endpoint,
                headers={"Authorization": f"Bearer {api_key}"},
                json=body,
            ) as response:
                self._raise_for_status(response)
                content_type = response.headers.get("content-type", "").casefold()
                if "application/json" not in content_type:
                    raise ProviderInvocationError(
                        "bailian_response_content_type_invalid",
                        "百炼返回了非 JSON 响应，结果已拒绝进入 Agent。",
                        retryable=False,
                    )
                raw = self._read_limited(response)
        except ProviderInvocationError:
            raise
        except httpx.TimeoutException as exc:
            raise ProviderInvocationError(
                "bailian_timeout",
                "百炼请求超时；状态机可在预算与重试策略允许时决定是否重试。",
                retryable=True,
            ) from exc
        except httpx.NetworkError as exc:
            raise ProviderInvocationError(
                "bailian_network_error",
                "无法通过官方 HTTPS 端点连接百炼。",
                retryable=True,
            ) from exc
        except httpx.HTTPError as exc:
            raise ProviderInvocationError(
                "bailian_http_transport_error",
                "百炼 HTTP 传输失败。",
                retryable=True,
            ) from exc

        return self._parse_response(raw, request)

    def _load_api_key(self) -> str:
        try:
            encoded = self._credential_vault.get_provider_api_key(self.provider_id)
        except PersistenceError as exc:
            raise ProviderInvocationError(
                "bailian_credential_unavailable",
                "百炼按量付费 API Key 尚未安全配置或当前无法读取。",
                retryable=False,
            ) from exc
        try:
            api_key = encoded.decode("ascii")
        except UnicodeDecodeError as exc:
            raise ProviderInvocationError(
                "bailian_credential_invalid",
                "百炼 API Key 格式无效。",
                retryable=False,
            ) from exc
        try:
            api_key = validate_bailian_workspace_api_key(api_key)
        except ValueError as exc:
            raise ProviderInvocationError(
                "bailian_credential_invalid",
                "只接受当前 Workspace 新版 API Key；Coding Plan 等其他产品 Key 被明确禁止。",
                retryable=False,
            ) from exc
        return api_key

    def _raise_for_status(self, response: httpx.Response) -> None:
        status = response.status_code
        if 200 <= status < 300:
            return
        if 300 <= status < 400:
            raise ProviderInvocationError(
                "bailian_redirect_blocked",
                "百炼官方端点返回了重定向；为防止载荷离开认证端点，请求已停止。",
                retryable=False,
            )
        if status in {401, 403}:
            raise ProviderInvocationError(
                "bailian_authentication_failed",
                "百炼拒绝了 Workspace 或 API Key 鉴权。",
                retryable=False,
            )
        if status == 429:
            raise ProviderInvocationError(
                "bailian_rate_limited",
                "百炼当前限流或账户计费状态阻止了调用。",
                retryable=True,
            )
        if status in {408, 425} or status >= 500:
            raise ProviderInvocationError(
                "bailian_provider_temporarily_unavailable",
                "百炼服务暂时不可用。",
                retryable=True,
            )
        raise ProviderInvocationError(
            "bailian_request_rejected",
            "百炼拒绝了当前请求合同。",
            retryable=False,
        )

    def _read_limited(self, response: httpx.Response) -> bytes:
        chunks: list[bytes] = []
        total = 0
        for chunk in response.iter_bytes():
            total += len(chunk)
            if total > self.profile.max_response_bytes:
                raise ProviderInvocationError(
                    "bailian_response_too_large",
                    "百炼响应超过已认证大小上限。",
                    retryable=False,
                )
            chunks.append(chunk)
        return b"".join(chunks)

    def _parse_response(
        self,
        raw: bytes,
        request: ApprovedProviderRequest,
    ) -> ProviderResponse:
        try:
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ProviderInvocationError(
                "bailian_response_json_invalid",
                "百炼响应不是有效 UTF-8 JSON。",
                retryable=False,
            ) from exc
        if not isinstance(payload, dict):
            self._invalid_response()

        request_id = payload.get("id")
        returned_model = payload.get("model")
        choices = payload.get("choices")
        usage = payload.get("usage")
        if not isinstance(request_id, str) or not request_id:
            self._invalid_response()
        if returned_model != request.model_snapshot:
            raise ProviderInvocationError(
                "bailian_model_drift_detected",
                "百炼返回的模型标识与冻结快照不一致。",
                retryable=False,
            )
        if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
            self._invalid_response()
        choice = choices[0]
        if choice.get("finish_reason") == "length":
            raise ProviderInvocationError(
                "bailian_output_truncated",
                "百炼输出达到本次 Token 上限，结构化结果不完整。",
                retryable=True,
            )
        if choice.get("finish_reason") != "stop":
            raise ProviderInvocationError(
                "bailian_finish_reason_rejected",
                "百炼没有以已认证的正常停止原因结束。",
                retryable=False,
            )
        message = choice.get("message")
        if not isinstance(message, dict) or message.get("refusal"):
            self._invalid_response()
        output_text = message.get("content")
        if not isinstance(output_text, str) or not output_text:
            self._invalid_response()
        try:
            structured_output = json.loads(output_text)
        except json.JSONDecodeError as exc:
            raise ProviderInvocationError(
                "bailian_structured_output_invalid",
                "百炼没有返回单一 JSON 对象；业务结构校验不会被绕过。",
                retryable=True,
            ) from exc
        if not isinstance(structured_output, dict):
            raise ProviderInvocationError(
                "bailian_structured_output_invalid",
                "百炼结构化输出必须是 JSON 对象。",
                retryable=True,
            )
        if not isinstance(usage, dict):
            self._invalid_response()
        input_tokens = self._strict_nonnegative_int(usage.get("prompt_tokens"))
        output_tokens = self._strict_nonnegative_int(usage.get("completion_tokens"))
        if input_tokens > self.profile.max_priced_input_tokens:
            raise ProviderInvocationError(
                "bailian_usage_outside_certified_price_tier",
                "百炼报告的输入 Token 超过已认证计费区间。",
                retryable=False,
            )
        return ProviderResponse(
            provider_request_id=request_id,
            model_snapshot=returned_model,
            output_text=output_text,
            usage=ProviderUsage(input_tokens=input_tokens, output_tokens=output_tokens),
        )

    @staticmethod
    def _strict_nonnegative_int(value: object) -> int:
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            BailianProviderAdapter._invalid_response()
        return value

    @staticmethod
    def _invalid_response() -> None:
        raise ProviderInvocationError(
            "bailian_response_contract_invalid",
            "百炼响应不符合已认证的 OpenAI 兼容合同。",
            retryable=False,
        )

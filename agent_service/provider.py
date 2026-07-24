from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable

from pydantic import Field

from .domain import StrictModel
from .errors import OutboundGatewayError, ProviderInvocationError


_GATEWAY_SEAL = object()


class ProviderUsage(StrictModel):
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)


class ProviderResponse(StrictModel):
    provider_request_id: str = Field(min_length=1)
    model_snapshot: str = Field(min_length=1)
    output_text: str
    usage: ProviderUsage


class ApprovedProviderRequest:
    """Opaque request that can only be minted by the outbound privacy gateway."""

    __slots__ = (
        "call_id",
        "provider_id",
        "endpoint",
        "model_snapshot",
        "payload",
        "output_contract",
        "max_output_tokens",
        "synthetic_material",
        "_approval_seal",
    )

    def __init__(
        self,
        *,
        call_id: str,
        provider_id: str,
        endpoint: str,
        model_snapshot: str,
        payload: str,
        output_contract: str,
        max_output_tokens: int,
        synthetic_material: bool,
        _approval_seal: object,
    ) -> None:
        if _approval_seal is not _GATEWAY_SEAL:
            raise OutboundGatewayError(
                "provider_gateway_bypass",
                "Provider Adapter 只接受隐私网关签发的请求。",
                403,
            )
        self.call_id = call_id
        self.provider_id = provider_id
        self.endpoint = endpoint
        self.model_snapshot = model_snapshot
        self.payload = payload
        self.output_contract = output_contract
        self.max_output_tokens = max_output_tokens
        self.synthetic_material = synthetic_material
        self._approval_seal = _approval_seal

    def is_gateway_approved(self) -> bool:
        return self._approval_seal is _GATEWAY_SEAL


def _mint_gateway_request(
    *,
    call_id: str,
    provider_id: str,
    endpoint: str,
    model_snapshot: str,
    payload: str,
    output_contract: str,
    max_output_tokens: int,
    synthetic_material: bool,
) -> ApprovedProviderRequest:
    return ApprovedProviderRequest(
        call_id=call_id,
        provider_id=provider_id,
        endpoint=endpoint,
        model_snapshot=model_snapshot,
        payload=payload,
        output_contract=output_contract,
        max_output_tokens=max_output_tokens,
        synthetic_material=synthetic_material,
        _approval_seal=_GATEWAY_SEAL,
    )


class ProviderAdapter(ABC):
    """Provider-specific code sits behind one sealed gateway-only entry point."""

    def __init__(self, *, provider_id: str, endpoint: str, adapter_version: str) -> None:
        self.provider_id = provider_id
        self.endpoint = endpoint
        self.adapter_version = adapter_version

    def invoke(self, request: ApprovedProviderRequest) -> ProviderResponse:
        if not isinstance(request, ApprovedProviderRequest) or not request.is_gateway_approved():
            raise OutboundGatewayError(
                "provider_gateway_bypass",
                "未密封请求不能调用 Provider Adapter。",
                403,
            )
        if request.provider_id != self.provider_id or request.endpoint != self.endpoint:
            raise OutboundGatewayError(
                "provider_binding_mismatch",
                "网关请求与当前唯一 Provider Adapter 不匹配。",
                409,
            )
        return self._invoke_approved(request)

    @abstractmethod
    def _invoke_approved(self, request: ApprovedProviderRequest) -> ProviderResponse:
        raise NotImplementedError


class DisabledProviderAdapter(ProviderAdapter):
    """Default production-safe adapter until credentials and model certification exist."""

    def _invoke_approved(self, request: ApprovedProviderRequest) -> ProviderResponse:
        raise ProviderInvocationError(
            "provider_not_enabled",
            "真实模型 Provider 尚未通过凭据、隐私和 Eval 认证。",
            retryable=False,
        )


class SyntheticRecordingProviderAdapter(ProviderAdapter):
    """Network-free adapter used only to test the gateway contract with synthetic data."""

    def __init__(
        self,
        *,
        provider_id: str,
        endpoint: str,
        responder: Callable[[ApprovedProviderRequest], ProviderResponse],
        adapter_version: str = "synthetic-recording-provider-v1",
    ) -> None:
        super().__init__(
            provider_id=provider_id,
            endpoint=endpoint,
            adapter_version=adapter_version,
        )
        self.responder = responder
        self.calls: list[ApprovedProviderRequest] = []

    def _invoke_approved(self, request: ApprovedProviderRequest) -> ProviderResponse:
        if not request.synthetic_material:
            raise ProviderInvocationError(
                "synthetic_provider_real_data_rejected",
                "测试 Provider 不能处理真实材料。",
                retryable=False,
            )
        self.calls.append(request)
        return self.responder(request)

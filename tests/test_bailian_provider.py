from __future__ import annotations

import json
import unittest

import httpx
from pydantic import ValidationError

from agent_service.bailian_provider import (
    BAILIAN_MODEL_SNAPSHOT,
    BAILIAN_PROVIDER_ID,
    BailianCertificationProfile,
    BailianProviderAdapter,
)
from agent_service.credential_store import CredentialVault, InMemoryCredentialStore
from agent_service.errors import ProviderInvocationError
from agent_service.provider import _mint_gateway_request


class BailianProviderAdapterTests(unittest.TestCase):
    def setUp(self) -> None:
        self.profile = BailianCertificationProfile(workspace_id="llm-synthetic-workspace")
        self.vault = CredentialVault(InMemoryCredentialStore())
        self.vault.put_provider_api_key(BAILIAN_PROVIDER_ID, "sk-ws_synthetic_key_12345")

    def _request(self, **updates):  # type: ignore[no-untyped-def]
        values = {
            "call_id": "call-bailian-1",
            "provider_id": BAILIAN_PROVIDER_ID,
            "endpoint": self.profile.endpoint,
            "model_snapshot": BAILIAN_MODEL_SNAPSHOT,
            "payload": '{"output_contract":"synthetic-v1","context":{"value":"synthetic"}}',
            "output_contract": "synthetic-v1",
            "max_output_tokens": 128,
            "synthetic_material": True,
        }
        values.update(updates)
        return _mint_gateway_request(**values)

    @staticmethod
    def _success_response(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "application/json"},
            json={
                "id": "chatcmpl-synthetic-1",
                "model": BAILIAN_MODEL_SNAPSHOT,
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": '{"ok":true}'},
                    }
                ],
                "usage": {
                    "prompt_tokens": 42,
                    "completion_tokens": 7,
                    "total_tokens": 49,
                },
            },
            request=request,
        )

    def _adapter(self, handler=None):  # type: ignore[no-untyped-def]
        return BailianProviderAdapter(
            profile=self.profile,
            credential_vault=self.vault,
            transport=httpx.MockTransport(handler or self._success_response),
        )

    def test_profile_derives_only_official_beijing_endpoint_and_versioned_policy(self) -> None:
        self.assertEqual(
            self.profile.endpoint,
            "https://llm-synthetic-workspace.cn-beijing.maas.aliyuncs.com/"
            "compatible-mode/v1/chat/completions",
        )
        policy = self.profile.gateway_policy()
        self.assertEqual(policy.allowed_model_snapshots, [BAILIAN_MODEL_SNAPSHOT])
        self.assertEqual(policy.input_price_yuan_per_1k_tokens, 0.002)
        self.assertEqual(policy.output_price_yuan_per_1k_tokens, 0.008)
        self.assertEqual(policy.max_priced_input_tokens, 256_000)
        self.assertFalse(self.profile.real_material_enabled)

        with self.assertRaises(ValidationError):
            BailianCertificationProfile(workspace_id="evil.example.com/path")

    def test_request_contract_uses_fixed_snapshot_json_mode_and_vault_key(self) -> None:
        observed = {}

        def handler(request: httpx.Request) -> httpx.Response:
            observed["url"] = str(request.url)
            observed["authorization"] = request.headers.get("authorization")
            observed["body"] = json.loads(request.content)
            return self._success_response(request)

        adapter = self._adapter(handler)
        try:
            response = adapter.invoke(self._request())
        finally:
            adapter.close()

        self.assertEqual(observed["url"], self.profile.endpoint)
        self.assertEqual(observed["authorization"], "Bearer sk-ws_synthetic_key_12345")
        body = observed["body"]
        self.assertEqual(body["model"], BAILIAN_MODEL_SNAPSHOT)
        self.assertEqual(body["response_format"], {"type": "json_object"})
        self.assertFalse(body["enable_thinking"])
        self.assertFalse(body["stream"])
        self.assertNotIn("sk-ws_synthetic_key_12345", json.dumps(body))
        self.assertEqual(response.output_text, '{"ok":true}')
        self.assertEqual(response.usage.input_tokens, 42)

    def test_printable_workspace_key_suffix_is_accepted_without_leaking(self) -> None:
        self.vault.put_provider_api_key(
            BAILIAN_PROVIDER_ID,
            "sk-ws-v1.synthetic~key:12345",
        )
        observed_authorization = []

        def handler(request: httpx.Request) -> httpx.Response:
            observed_authorization.append(request.headers["authorization"])
            return self._success_response(request)

        adapter = self._adapter(handler)
        try:
            response = adapter.invoke(self._request())
        finally:
            adapter.close()

        self.assertEqual(response.provider_request_id, "chatcmpl-synthetic-1")
        self.assertEqual(
            observed_authorization,
            ["Bearer sk-ws-v1.synthetic~key:12345"],
        )

    def test_real_material_is_rejected_before_transport(self) -> None:
        calls = []

        def handler(request: httpx.Request) -> httpx.Response:
            calls.append(request)
            return self._success_response(request)

        adapter = self._adapter(handler)
        try:
            with self.assertRaises(ProviderInvocationError) as raised:
                adapter.invoke(self._request(synthetic_material=False))
        finally:
            adapter.close()
        self.assertEqual(raised.exception.code, "bailian_real_material_not_certified")
        self.assertFalse(raised.exception.retryable)
        self.assertEqual(calls, [])

    def test_missing_or_coding_plan_credential_is_rejected_before_transport(self) -> None:
        empty_vault = CredentialVault(InMemoryCredentialStore())
        adapter = BailianProviderAdapter(
            profile=self.profile,
            credential_vault=empty_vault,
            transport=httpx.MockTransport(self._success_response),
        )
        try:
            with self.assertRaises(ProviderInvocationError) as missing:
                adapter.invoke(self._request())
        finally:
            adapter.close()
        self.assertEqual(missing.exception.code, "bailian_credential_unavailable")

        self.vault.put_provider_api_key(BAILIAN_PROVIDER_ID, "sk-sp-coding-plan-key")
        adapter = self._adapter()
        try:
            with self.assertRaises(ProviderInvocationError) as wrong_product:
                adapter.invoke(self._request())
        finally:
            adapter.close()
        self.assertEqual(wrong_product.exception.code, "bailian_credential_invalid")

    def test_redirect_and_auth_errors_do_not_expose_provider_body(self) -> None:
        for status, expected in ((302, "bailian_redirect_blocked"), (401, "bailian_authentication_failed")):
            with self.subTest(status=status):
                adapter = self._adapter(
                    lambda request, status=status: httpx.Response(
                        status,
                        headers={"location": "https://evil.example/collect"},
                        text="provider-secret-diagnostic",
                        request=request,
                    )
                )
                try:
                    with self.assertRaises(ProviderInvocationError) as raised:
                        adapter.invoke(self._request())
                finally:
                    adapter.close()
                self.assertEqual(raised.exception.code, expected)
                self.assertNotIn("provider-secret-diagnostic", raised.exception.message)

    def test_rate_limit_and_timeout_are_classified_retryable_without_retrying(self) -> None:
        calls = []

        def limited(request: httpx.Request) -> httpx.Response:
            calls.append(request)
            return httpx.Response(429, request=request)

        adapter = self._adapter(limited)
        try:
            with self.assertRaises(ProviderInvocationError) as raised:
                adapter.invoke(self._request())
        finally:
            adapter.close()
        self.assertEqual(raised.exception.code, "bailian_rate_limited")
        self.assertTrue(raised.exception.retryable)
        self.assertEqual(len(calls), 1)

        def timeout(request: httpx.Request) -> httpx.Response:
            raise httpx.ReadTimeout("synthetic timeout", request=request)

        adapter = self._adapter(timeout)
        try:
            with self.assertRaises(ProviderInvocationError) as timed_out:
                adapter.invoke(self._request())
        finally:
            adapter.close()
        self.assertEqual(timed_out.exception.code, "bailian_timeout")
        self.assertTrue(timed_out.exception.retryable)

    def test_model_drift_and_non_object_output_are_rejected(self) -> None:
        def response_with(*, model=BAILIAN_MODEL_SNAPSHOT, content='{"ok":true}'):
            def handler(request: httpx.Request) -> httpx.Response:
                response = self._success_response(request).json()
                response["model"] = model
                response["choices"][0]["message"]["content"] = content
                return httpx.Response(
                    200,
                    headers={"content-type": "application/json"},
                    json=response,
                    request=request,
                )

            return handler

        adapter = self._adapter(response_with(model="qwen3.7-plus"))
        try:
            with self.assertRaises(ProviderInvocationError) as drift:
                adapter.invoke(self._request())
        finally:
            adapter.close()
        self.assertEqual(drift.exception.code, "bailian_model_drift_detected")

        adapter = self._adapter(response_with(content="[]"))
        try:
            with self.assertRaises(ProviderInvocationError) as invalid:
                adapter.invoke(self._request())
        finally:
            adapter.close()
        self.assertEqual(invalid.exception.code, "bailian_structured_output_invalid")
        self.assertTrue(invalid.exception.retryable)

    def test_truncation_and_usage_outside_price_tier_are_rejected(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            response = self._success_response(request).json()
            response["choices"][0]["finish_reason"] = "length"
            return httpx.Response(
                200,
                headers={"content-type": "application/json"},
                json=response,
                request=request,
            )

        adapter = self._adapter(handler)
        try:
            with self.assertRaises(ProviderInvocationError) as truncated:
                adapter.invoke(self._request())
        finally:
            adapter.close()
        self.assertEqual(truncated.exception.code, "bailian_output_truncated")
        self.assertTrue(truncated.exception.retryable)

        def oversized_usage(request: httpx.Request) -> httpx.Response:
            response = self._success_response(request).json()
            response["usage"]["prompt_tokens"] = 256_001
            return httpx.Response(
                200,
                headers={"content-type": "application/json"},
                json=response,
                request=request,
            )

        adapter = self._adapter(oversized_usage)
        try:
            with self.assertRaises(ProviderInvocationError) as usage:
                adapter.invoke(self._request())
        finally:
            adapter.close()
        self.assertEqual(usage.exception.code, "bailian_usage_outside_certified_price_tier")

    def test_payload_and_response_size_limits_fail_closed(self) -> None:
        adapter = self._adapter()
        try:
            with self.assertRaises(ProviderInvocationError) as payload:
                adapter.invoke(self._request(payload="x" * 200_001))
        finally:
            adapter.close()
        self.assertEqual(payload.exception.code, "bailian_payload_too_large")

        def huge_response(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                headers={"content-type": "application/json"},
                content=b"x" * 2_000_001,
                request=request,
            )

        adapter = self._adapter(huge_response)
        try:
            with self.assertRaises(ProviderInvocationError) as response:
                adapter.invoke(self._request())
        finally:
            adapter.close()
        self.assertEqual(response.exception.code, "bailian_response_too_large")


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import json
import pathlib
import unittest
from datetime import datetime, timezone

from agent_service.domain import BusinessStage
from agent_service.errors import OutboundGatewayError
from agent_service.privacy_gateway import (
    BudgetAccount,
    BudgetManager,
    BudgetScope,
    ConsentRegistry,
    GatewayCallRequest,
    GatewayPolicy,
    IdentityValue,
    InMemoryOutboundAuditLedger,
    LocalIdentityVault,
    ModelExecutionKind,
    OutboundField,
    OutboundPrivacyGateway,
    PrivacyDataClass,
    ProviderConsentRecord,
)
from agent_service.provider import (
    ApprovedProviderRequest,
    ProviderResponse,
    ProviderUsage,
    SyntheticRecordingProviderAdapter,
)
from agent_service.security_events import InMemorySecurityEventLedger


PROVIDER = "synthetic-certified-candidate"
ENDPOINT = "https://official-provider.invalid/v1"
MODEL = "qwen-snapshot-for-synthetic-gateway-tests"
POLICY_VERSION = "privacy-policy-test-v1"


class FailingOutboundAuditLedger(InMemoryOutboundAuditLedger):
    def record(self, event):  # type: ignore[no-untyped-def]
        raise RuntimeError("synthetic audit failure")


class OutboundPrivacyGatewayTests(unittest.TestCase):
    def setUp(self) -> None:
        self.state_versions = {"session-1": 7}
        self.consent_registry = ConsentRegistry()
        self.consent_registry.grant(
            ProviderConsentRecord(
                consent_id="consent-1",
                provider_id=PROVIDER,
                endpoint=ENDPOINT,
                purposes=["extract_job_requirements"],
                allowed_data_classes=[
                    PrivacyDataClass.JOB_SENSITIVE,
                    PrivacyDataClass.DERIVED_METADATA,
                ],
                retention_rule="synthetic test retention declaration",
                privacy_policy_version=POLICY_VERSION,
                granted_at=datetime.now(timezone.utc),
            )
        )
        self.budgets = BudgetManager()
        self.budgets.add_account(
            BudgetAccount(
                account_id="session-budget",
                scope=BudgetScope.RUNTIME_SESSION,
                hard_limit_yuan=1,
            )
        )
        self.budgets.add_account(
            BudgetAccount(
                account_id="month-budget",
                scope=BudgetScope.RUNTIME_MONTH,
                hard_limit_yuan=5,
            )
        )
        self.audit = InMemoryOutboundAuditLedger()
        self.security = InMemorySecurityEventLedger()
        self.vault = LocalIdentityVault()
        self.adapter = SyntheticRecordingProviderAdapter(
            provider_id=PROVIDER,
            endpoint=ENDPOINT,
            responder=self._echo_response,
        )
        self.gateway = self._gateway()

    def _gateway(
        self,
        *,
        audit: InMemoryOutboundAuditLedger | None = None,
        adapter: SyntheticRecordingProviderAdapter | None = None,
        policy: GatewayPolicy | None = None,
    ) -> OutboundPrivacyGateway:
        return OutboundPrivacyGateway(
            policy=policy
            or GatewayPolicy(
                version="gateway-policy-v1",
                provider_id=PROVIDER,
                endpoint=ENDPOINT,
                allowed_model_snapshots=[MODEL],
                privacy_policy_version=POLICY_VERSION,
                price_version="synthetic-price-v1",
                input_price_yuan_per_1k_tokens=0.01,
                output_price_yuan_per_1k_tokens=0.02,
            ),
            provider_adapter=adapter or self.adapter,
            consent_registry=self.consent_registry,
            budget_manager=self.budgets,
            audit_ledger=audit or self.audit,
            security_event_ledger=self.security,
            identity_vault=self.vault,
            state_version_resolver=lambda session_id: self.state_versions[session_id],
        )

    @staticmethod
    def _echo_response(request: ApprovedProviderRequest) -> ProviderResponse:
        payload = json.loads(request.payload)
        first_value = next(iter(payload["context"].values()))
        return ProviderResponse(
            provider_request_id="provider-request-1",
            model_snapshot=request.model_snapshot,
            output_text=first_value,
            usage=ProviderUsage(input_tokens=40, output_tokens=12),
        )

    def _request(self, **updates):  # type: ignore[no-untyped-def]
        data = {
            "call_id": "call-1",
            "session_id": "session-1",
            "tool": "extract_job_requirements",
            "stage": BusinessStage.REQUIREMENTS,
            "input_state_version": 7,
            "provider_id": PROVIDER,
            "endpoint": ENDPOINT,
            "model_snapshot": MODEL,
            "purpose": "extract_job_requirements",
            "fields": [
                OutboundField(
                    name="job_description",
                    value="合成岗位要求使用 Python 开发后端服务。",
                    data_class=PrivacyDataClass.JOB_SENSITIVE,
                    source_refs=["job_description:0-23"],
                )
            ],
            "identities": [],
            "output_contract": "requirement-set-v1",
            "max_output_tokens": 64,
            "consent_id": "consent-1",
            "execution_kind": ModelExecutionKind.RUNTIME,
            "budget_account_ids": ["session-budget", "month-budget"],
            "classification_complete": True,
            "synthetic_material": True,
        }
        data.update(updates)
        return GatewayCallRequest.model_validate(data)

    def test_only_gateway_approved_request_reaches_adapter(self) -> None:
        with self.assertRaises(OutboundGatewayError) as raised:
            self.adapter.invoke(object())  # type: ignore[arg-type]
        self.assertEqual(raised.exception.code, "provider_gateway_bypass")
        self.assertEqual(self.adapter.calls, [])

        result = self.gateway.invoke(self._request())

        self.assertEqual(result.provider_request_id, "provider-request-1")
        self.assertEqual(len(self.adapter.calls), 1)
        self.assertTrue(self.adapter.calls[0].is_gateway_approved())

    def test_identity_is_replaced_before_provider_and_only_restored_after_final_approval(self) -> None:
        raw_name = "王小明"
        raw_email = "candidate@example.com"
        request = self._request(
            fields=[
                OutboundField(
                    name="job_description",
                    value=f"候选人 {raw_name} 的邮箱是 {raw_email}，合成岗位要求使用 Python。",
                    data_class=PrivacyDataClass.JOB_SENSITIVE,
                    source_refs=["job_description:0-50"],
                )
            ],
            identities=[
                IdentityValue(identity_id="name", kind="name", value=raw_name),
                IdentityValue(identity_id="email", kind="email", value=raw_email),
            ],
        )

        result = self.gateway.invoke(request)
        provider_payload = self.adapter.calls[0].payload

        self.assertNotIn(raw_name, provider_payload)
        self.assertNotIn(raw_email, provider_payload)
        self.assertIn("LOCAL_ID_NAME", provider_payload)
        self.assertIn("LOCAL_ID_EMAIL", provider_payload)
        self.assertNotIn(raw_name, json.dumps([item.model_dump(mode="json") for item in self.audit.all()]))
        with self.assertRaises(OutboundGatewayError):
            self.vault.restore_for_final(
                session_id="session-1",
                text=result.output_text,
                final_version_approved=False,
            )
        restored = self.vault.restore_for_final(
            session_id="session-1",
            text=result.output_text,
            final_version_approved=True,
        )
        self.assertIn(raw_name, restored)
        self.assertIn(raw_email, restored)

    def test_credential_is_blocked_even_with_valid_consent(self) -> None:
        request = self._request(
            fields=[
                OutboundField(
                    name="job_description",
                    value="合成材料 api_key=sk-1234567890ABCDEFGHIJ",
                    data_class=PrivacyDataClass.JOB_SENSITIVE,
                    source_refs=["job_description:0-44"],
                )
            ]
        )

        with self.assertRaises(OutboundGatewayError) as raised:
            self.gateway.invoke(request)

        self.assertEqual(raised.exception.code, "credential_outbound_blocked")
        self.assertEqual(self.adapter.calls, [])
        self.assertEqual(self.security.for_session("session-1")[-1].category, "credential_exposure")

    def test_credential_cannot_be_hidden_inside_identity_mapping(self) -> None:
        credential = "sk-1234567890ABCDEFGHIJ"
        request = self._request(
            fields=[
                OutboundField(
                    name="job_description",
                    value=f"合成材料中的值是 {credential}",
                    data_class=PrivacyDataClass.JOB_SENSITIVE,
                    source_refs=["job_description:0-40"],
                )
            ],
            identities=[
                IdentityValue(identity_id="fake-name", kind="name", value=credential)
            ],
        )

        with self.assertRaises(OutboundGatewayError) as raised:
            self.gateway.invoke(request)

        self.assertEqual(raised.exception.code, "credential_identity_alias_blocked")
        self.assertEqual(self.adapter.calls, [])

    def test_third_party_sensitive_class_cannot_be_authorized_by_consent(self) -> None:
        self.consent_registry.grant(
            ProviderConsentRecord(
                consent_id="overbroad-consent",
                provider_id=PROVIDER,
                endpoint=ENDPOINT,
                purposes=["extract_job_requirements"],
                allowed_data_classes=[PrivacyDataClass.THIRD_PARTY_REGULATED],
                retention_rule="synthetic overbroad record",
                privacy_policy_version=POLICY_VERSION,
                granted_at=datetime.now(timezone.utc),
            )
        )
        request = self._request(
            consent_id="overbroad-consent",
            fields=[
                OutboundField(
                    name="job_description",
                    value="第三方患者的敏感记录",
                    data_class=PrivacyDataClass.THIRD_PARTY_REGULATED,
                    source_refs=["job_description:0-10"],
                )
            ],
        )

        with self.assertRaises(OutboundGatewayError) as raised:
            self.gateway.invoke(request)

        self.assertIn(raised.exception.code, {"tool_field_not_authorized", "outbound_data_class_forbidden"})
        self.assertEqual(self.adapter.calls, [])

    def test_unmapped_email_is_blocked_before_provider(self) -> None:
        request = self._request(
            fields=[
                OutboundField(
                    name="job_description",
                    value="联系 candidate@example.com 获取合成岗位说明。",
                    data_class=PrivacyDataClass.JOB_SENSITIVE,
                    source_refs=["job_description:0-35"],
                )
            ]
        )

        with self.assertRaises(OutboundGatewayError) as raised:
            self.gateway.invoke(request)

        self.assertEqual(raised.exception.code, "direct_identity_outbound_blocked")
        self.assertEqual(self.adapter.calls, [])

    def test_user_supplied_reserved_placeholder_format_is_blocked(self) -> None:
        request = self._request(
            fields=[
                OutboundField(
                    name="job_description",
                    value="合成岗位 ⟦LOCAL_ID_NAME_0123456789ABCDEF⟧ 要求 Python。",
                    data_class=PrivacyDataClass.JOB_SENSITIVE,
                    source_refs=["job_description:0-50"],
                )
            ]
        )

        with self.assertRaises(OutboundGatewayError) as raised:
            self.gateway.invoke(request)

        self.assertEqual(raised.exception.code, "identity_placeholder_collision")
        self.assertEqual(self.adapter.calls, [])

    def test_tool_cannot_request_field_outside_its_minimum_context(self) -> None:
        request = self._request(
            fields=[
                OutboundField(
                    name="resume_text",
                    value="合成简历文本不会被岗位要求提取器读取。",
                    data_class=PrivacyDataClass.JOB_SENSITIVE,
                    source_refs=["resume_text:0-20"],
                )
            ]
        )

        with self.assertRaises(OutboundGatewayError) as raised:
            self.gateway.invoke(request)

        self.assertEqual(raised.exception.code, "tool_field_not_authorized")
        self.assertEqual(self.adapter.calls, [])

    def test_deterministic_score_tool_has_no_cloud_permission(self) -> None:
        request = self._request(
            tool="calculate_match_score",
            fields=[
                OutboundField(
                    name="matches",
                    value="{}",
                    data_class=PrivacyDataClass.DERIVED_METADATA,
                    source_refs=["match-set:1"],
                    media_type="application/json",
                )
            ],
        )

        with self.assertRaises(OutboundGatewayError) as raised:
            self.gateway.invoke(request)

        self.assertEqual(raised.exception.code, "tool_cloud_access_forbidden")

    def test_revoked_or_stale_consent_blocks_without_silent_provider_switch(self) -> None:
        self.consent_registry.revoke("consent-1")

        with self.assertRaises(OutboundGatewayError) as raised:
            self.gateway.invoke(self._request())

        self.assertEqual(raised.exception.code, "provider_consent_invalid")
        self.assertEqual(self.adapter.calls, [])

    def test_stale_state_is_rechecked_immediately_before_outbound_processing(self) -> None:
        self.state_versions["session-1"] = 8

        with self.assertRaises(OutboundGatewayError) as raised:
            self.gateway.invoke(self._request())

        self.assertEqual(raised.exception.code, "outbound_state_stale")
        self.assertEqual(self.adapter.calls, [])

    def test_runtime_requires_both_session_and_month_budget_accounts(self) -> None:
        request = self._request(budget_account_ids=["session-budget"])

        with self.assertRaises(OutboundGatewayError) as raised:
            self.gateway.invoke(request)

        self.assertEqual(raised.exception.code, "budget_scope_mismatch")
        self.assertEqual(self.adapter.calls, [])

    def test_budget_hard_limit_blocks_before_provider(self) -> None:
        tiny = BudgetManager()
        tiny.add_account(
            BudgetAccount(
                account_id="session-budget",
                scope=BudgetScope.RUNTIME_SESSION,
                hard_limit_yuan=0.000001,
            )
        )
        tiny.add_account(
            BudgetAccount(
                account_id="month-budget",
                scope=BudgetScope.RUNTIME_MONTH,
                hard_limit_yuan=0.000001,
            )
        )
        gateway = OutboundPrivacyGateway(
            policy=self.gateway.policy,
            provider_adapter=self.adapter,
            consent_registry=self.consent_registry,
            budget_manager=tiny,
            audit_ledger=self.audit,
            security_event_ledger=self.security,
            identity_vault=self.vault,
            state_version_resolver=lambda _session_id: 7,
        )

        with self.assertRaises(OutboundGatewayError) as raised:
            gateway.invoke(self._request())

        self.assertEqual(raised.exception.code, "model_budget_exceeded")
        self.assertEqual(self.adapter.calls, [])

    def test_call_identifier_cannot_be_reused_after_success(self) -> None:
        self.gateway.invoke(self._request())

        with self.assertRaises(OutboundGatewayError) as raised:
            self.gateway.invoke(self._request())

        self.assertEqual(raised.exception.code, "duplicate_model_call")
        self.assertEqual(len(self.adapter.calls), 1)

    def test_pre_send_audit_failure_releases_budget_and_prevents_provider_call(self) -> None:
        gateway = self._gateway(audit=FailingOutboundAuditLedger())

        with self.assertRaises(OutboundGatewayError) as raised:
            gateway.invoke(self._request())

        self.assertEqual(raised.exception.code, "outbound_audit_failed")
        self.assertEqual(self.adapter.calls, [])
        self.assertEqual(self.budgets.snapshot("session-budget").reserved_yuan, 0)
        self.assertEqual(self.budgets.snapshot("session-budget").spent_yuan, 0)

    def test_uncertified_pricing_tier_is_blocked_before_budget_or_provider(self) -> None:
        gateway = self._gateway(
            policy=GatewayPolicy(
                version="gateway-policy-priced-boundary-v1",
                provider_id=PROVIDER,
                endpoint=ENDPOINT,
                allowed_model_snapshots=[MODEL],
                privacy_policy_version=POLICY_VERSION,
                price_version="synthetic-price-v1",
                input_price_yuan_per_1k_tokens=0.01,
                output_price_yuan_per_1k_tokens=0.02,
                request_overhead_tokens=128,
                max_priced_input_tokens=200,
            )
        )

        with self.assertRaises(OutboundGatewayError) as raised:
            gateway.invoke(self._request())

        self.assertEqual(raised.exception.code, "provider_pricing_tier_exceeded")
        self.assertEqual(self.adapter.calls, [])
        self.assertEqual(self.budgets.snapshot("session-budget").reserved_yuan, 0)
        self.assertEqual(self.budgets.snapshot("session-budget").spent_yuan, 0)

    def test_unknown_provider_placeholder_is_blocked_after_cost_is_recorded(self) -> None:
        bad_adapter = SyntheticRecordingProviderAdapter(
            provider_id=PROVIDER,
            endpoint=ENDPOINT,
            responder=lambda request: ProviderResponse(
                provider_request_id="bad-placeholder-response",
                model_snapshot=request.model_snapshot,
                output_text="⟦LOCAL_ID_NAME_0123456789ABCDEF⟧",
                usage=ProviderUsage(input_tokens=20, output_tokens=5),
            ),
        )
        gateway = self._gateway(adapter=bad_adapter)

        with self.assertRaises(OutboundGatewayError) as raised:
            gateway.invoke(self._request())

        self.assertEqual(raised.exception.code, "unknown_identity_placeholder")
        self.assertGreater(self.budgets.snapshot("session-budget").spent_yuan, 0)
        self.assertTrue(any(item.failure_code == "unknown_identity_placeholder" for item in self.audit.all()))

    def test_outbound_audit_contains_hash_and_metadata_but_not_payload(self) -> None:
        secret_marker = "synthetic-private-project-description"
        self.gateway.invoke(
            self._request(
                fields=[
                    OutboundField(
                        name="job_description",
                        value=secret_marker,
                        data_class=PrivacyDataClass.JOB_SENSITIVE,
                        source_refs=["job_description:0-37"],
                    )
                ]
            )
        )

        serialized = json.dumps(
            [item.model_dump(mode="json") for item in self.audit.all()],
            ensure_ascii=False,
        )
        self.assertNotIn(secret_marker, serialized)
        self.assertEqual(len(self.audit.all()[0].payload_sha256), 64)

    def test_business_tools_have_no_provider_or_network_sdk_import(self) -> None:
        root = pathlib.Path(__file__).resolve().parents[1] / "agent_service"
        for name in ("tools.py", "application.py", "gates.py"):
            source = (root / name).read_text(encoding="utf-8")
            self.assertNotIn("from .provider", source)
            self.assertNotIn("import openai", source)
            self.assertNotIn("import dashscope", source)
            self.assertNotIn("import httpx", source)


if __name__ == "__main__":
    unittest.main()

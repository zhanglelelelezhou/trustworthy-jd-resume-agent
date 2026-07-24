from __future__ import annotations

import unittest
from datetime import datetime, timezone

from agent_service.bailian_provider import BAILIAN_PROVIDER_ID
from agent_service.domain import BusinessStage
from agent_service.errors import OutboundGatewayError
from agent_service.extract_requirements_eval import (
    EXTRACT_REQUIREMENTS_OUTPUT_CONTRACT,
)
from agent_service.outbound_preflight import inspect_outbound_request_read_only
from agent_service.privacy_gateway import (
    GatewayCallRequest,
    ModelExecutionKind,
    OutboundField,
    PrivacyDataClass,
    ProviderConsentRecord,
)
from agent_service.single_node_canary import build_single_node_canary_preview
from agent_service.six_step_execution import (
    build_synthetic_six_step_execution_envelope_preview,
)
from tests.test_six_step_execution_envelope import (
    PROVIDER_BINDING,
    _audit,
    _budget,
    _snapshot,
)


class SingleNodeCanaryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.snapshot = _snapshot()
        self.execution_preview = (
            build_synthetic_six_step_execution_envelope_preview(
                component_certification=_audit(),
                provider_snapshot=self.snapshot,
                provider_binding_sha256=PROVIDER_BINDING,
                budget=_budget(),
                eval_ledger_persistent=True,
                eval_ledger_integrity_verified=True,
            )
        )
        self.consent = ProviderConsentRecord(
            consent_id=self.snapshot.consent_id,
            provider_id=BAILIAN_PROVIDER_ID,
            endpoint=self.snapshot.profile.endpoint,
            purposes=["model_eval_runner"],
            allowed_data_classes=[
                PrivacyDataClass.JOB_SENSITIVE,
                PrivacyDataClass.DERIVED_METADATA,
            ],
            retention_rule="synthetic-only-test",
            privacy_policy_version=(
                self.snapshot.profile.privacy_policy_version
            ),
            granted_at=datetime(2026, 7, 21, tzinfo=timezone.utc),
        )

    def test_preview_materializes_one_bound_request_without_side_effects(self) -> None:
        result = build_single_node_canary_preview(
            execution_preview=self.execution_preview,
            provider_snapshot=self.snapshot,
            consent=self.consent,
            budget=_budget(),
        )

        self.assertEqual(result.passed_check_count, 20)
        self.assertEqual(result.node_key, "extract_requirements")
        self.assertEqual(result.tool, "extract_job_requirements")
        self.assertEqual(result.field_names, ["job_description"])
        self.assertIn("output_contract", result.materialized_payload)
        self.assertGreater(result.budgeted_input_tokens, result.estimated_input_tokens)
        self.assertGreater(result.worst_case_reservation_yuan, 0)
        self.assertFalse(result.actual_cost_known_before_provider_usage)
        self.assertFalse(result.budget_reservation_created)
        self.assertFalse(result.request_audit_written)
        self.assertFalse(result.execution_endpoint_available)
        self.assertFalse(result.network_called)
        self.assertFalse(result.model_called)

    def test_token_changes_but_payload_and_cost_remain_reproducible(self) -> None:
        first = build_single_node_canary_preview(
            execution_preview=self.execution_preview,
            provider_snapshot=self.snapshot,
            consent=self.consent,
            budget=_budget(),
        )
        second = build_single_node_canary_preview(
            execution_preview=self.execution_preview,
            provider_snapshot=self.snapshot,
            consent=self.consent,
            budget=_budget(),
        )

        self.assertNotEqual(first.confirmation_token, second.confirmation_token)
        self.assertNotEqual(
            first.confirmation_plan_sha256,
            second.confirmation_plan_sha256,
        )
        self.assertEqual(first.payload_sha256, second.payload_sha256)
        self.assertEqual(
            first.worst_case_reservation_yuan,
            second.worst_case_reservation_yuan,
        )

    def test_read_only_preflight_rejects_secret_identity_and_extra_field(self) -> None:
        failures = [
            (
                [self._field("联系邮箱 test@example.com")],
                1,
                "direct_identity_outbound_blocked",
            ),
            (
                [self._field("api_key=super-secret-value")],
                1,
                "credential_outbound_blocked",
            ),
            (
                [
                    self._field("合成岗位要求 Python 开发。"),
                    OutboundField(
                        name="resume_text",
                        value="合成简历内容",
                        data_class=PrivacyDataClass.JOB_SENSITIVE,
                        source_refs=["synthetic:test"],
                    ),
                ],
                1,
                "tool_field_not_authorized",
            ),
            (
                [self._field("合成岗位要求 Python 开发。")],
                2,
                "outbound_state_stale",
            ),
        ]
        for fields, current_version, expected_code in failures:
            with self.subTest(expected_code=expected_code):
                with self.assertRaises(OutboundGatewayError) as raised:
                    inspect_outbound_request_read_only(
                        request=self._request(fields),
                        policy=self.snapshot.profile.gateway_policy(),
                        consent=self.consent,
                        current_state_version=current_version,
                    )
                self.assertEqual(raised.exception.code, expected_code)

    def _field(self, value: str) -> OutboundField:
        return OutboundField(
            name="job_description",
            value=value,
            data_class=PrivacyDataClass.JOB_SENSITIVE,
            source_refs=["synthetic:test"],
        )

    def _request(self, fields: list[OutboundField]) -> GatewayCallRequest:
        return GatewayCallRequest(
            call_id="single-node-canary-test",
            session_id="single-node-canary-test",
            tool="extract_job_requirements",
            stage=BusinessStage.MATERIALS,
            input_state_version=1,
            provider_id=BAILIAN_PROVIDER_ID,
            endpoint=self.snapshot.profile.endpoint,
            model_snapshot=self.snapshot.profile.model_snapshot,
            purpose="model_eval_runner",
            fields=fields,
            output_contract=EXTRACT_REQUIREMENTS_OUTPUT_CONTRACT,
            max_output_tokens=2048,
            consent_id=self.consent.consent_id,
            execution_kind=ModelExecutionKind.MODEL_EVAL,
            budget_account_ids=["synthetic-six-step"],
            synthetic_material=True,
        )


if __name__ == "__main__":
    unittest.main()

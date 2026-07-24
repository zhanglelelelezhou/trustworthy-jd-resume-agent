from __future__ import annotations

import json
import unittest
from datetime import datetime, timezone

from agent_service.bailian_provider import BAILIAN_PROVIDER_ID
from agent_service.errors import AgentServiceError
from agent_service.privacy_gateway import PrivacyDataClass, ProviderConsentRecord
from agent_service.single_case_six_step_preflight import (
    SELECTED_CASE_ID,
    build_single_case_six_step_live_preflight,
)
from agent_service.single_node_canary import build_single_node_canary_preview
from agent_service.single_node_canary_execution import SingleNodeCanaryRunResult
from agent_service.six_step_execution import (
    build_synthetic_six_step_execution_envelope_preview,
)
from tests.test_six_step_execution_envelope import (
    PROVIDER_BINDING,
    _audit,
    _budget,
    _snapshot,
)


class SingleCaseSixStepPreflightTests(unittest.TestCase):
    def setUp(self) -> None:
        self.snapshot = _snapshot()
        self.budget = _budget()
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
        self.execution = build_synthetic_six_step_execution_envelope_preview(
            component_certification=_audit(),
            provider_snapshot=self.snapshot,
            provider_binding_sha256=PROVIDER_BINDING,
            budget=self.budget,
            eval_ledger_persistent=True,
            eval_ledger_integrity_verified=True,
        )
        first_node = build_single_node_canary_preview(
            execution_preview=self.execution,
            provider_snapshot=self.snapshot,
            consent=self.consent,
            budget=self.budget,
        )
        self.canary_result = SingleNodeCanaryRunResult(
            status="completed",
            eval_gate="pass",
            completed_at=datetime.now(timezone.utc),
            intent_id="a" * 64,
            transaction_id="b" * 64,
            execution_plan_sha256="c" * 64,
            payload_sha256=first_node.payload_sha256,
            provider_request_id="provider-request-1",
            model_snapshot=self.snapshot.profile.model_snapshot,
            synthetic_case_id=first_node.synthetic_case_id,
            input_tokens=403,
            output_tokens=362,
            actual_cost_yuan=0.003702,
            worst_case_reservation_yuan=(
                first_node.worst_case_reservation_yuan
            ),
            reservation_status="committed",
            provider_dispatch_attempted=True,
            provider_result_durably_staged=True,
            encrypted_result_artifact_id=(
                "12345678-1234-5678-1234-567812345678"
            ),
        )

    def test_materializes_one_case_graph_context_and_cost_without_side_effects(
        self,
    ) -> None:
        preview = self._build()

        self.assertEqual(preview.fixture.case_id, SELECTED_CASE_ID)
        self.assertEqual(preview.fixture.split, "calibration")
        self.assertEqual(
            preview.fixture.gold_status,
            "mentor_prelabel_pending_human_confirmation",
        )
        self.assertEqual(preview.node_count, 22)
        self.assertEqual(preview.model_node_count, 19)
        self.assertEqual(preview.deterministic_node_count, 3)
        self.assertEqual(preview.minimum_model_call_count, 7)
        self.assertEqual(preview.maximum_model_call_count, 19)
        self.assertEqual(len(preview.conditional_model_node_keys), 12)
        self.assertEqual(preview.materialized_initial_node_count, 2)
        self.assertEqual(preview.downstream_dynamic_model_node_count, 17)
        self.assertEqual(preview.case_worst_case_cost_yuan, 0.704512)
        self.assertEqual(preview.passed_check_count, 24)
        self.assertFalse(preview.execution_token_issued)
        self.assertFalse(preview.execution_endpoint_available)
        self.assertFalse(preview.budget_reservation_created)
        self.assertFalse(preview.request_audit_written)
        self.assertFalse(preview.network_called)
        self.assertFalse(preview.model_called)
        self.assertEqual(preview.actual_cost_yuan, 0)

        by_key = {item.node_key: item for item in preview.node_preflights}
        self.assertEqual(
            by_key["extract_requirements"].allowed_context_fields,
            ["job_description"],
        )
        self.assertIn(
            "resume_text",
            by_key["extract_requirements"].forbidden_context_fields,
        )
        self.assertEqual(
            by_key["extract_evidence"].allowed_context_fields,
            ["resume_text"],
        )
        self.assertIn(
            "job_description",
            by_key["extract_evidence"].forbidden_context_fields,
        )
        self.assertEqual(
            by_key["score_initial"].context_resolution,
            "deterministic_local_only",
        )
        self.assertEqual(
            by_key["optimization_plan"].context_resolution,
            "validated_upstream_required",
        )
        self.assertEqual(
            preview.materialized_initial_requests[0].payload_sha256,
            self.canary_result.payload_sha256,
        )
        self.assertIn(
            preview.fixture.job_description,
            preview.materialized_initial_requests[0].materialized_payload,
        )
        self.assertEqual(
            json.loads(
                preview.materialized_initial_requests[1].materialized_payload
            )["context"]["resume_text"],
            preview.fixture.resume_text,
        )
        self.assertAlmostEqual(
            sum(item.node_worst_case_cost_yuan for item in preview.node_preflights),
            preview.case_worst_case_cost_yuan,
            places=6,
        )

    def test_requires_passed_canary_and_current_payload_binding(self) -> None:
        with self.assertRaises(AgentServiceError) as missing:
            self._build(canary=None)
        self.assertEqual(
            missing.exception.code,
            "single_node_live_canary_not_passed",
        )

        tampered = self.canary_result.model_copy(
            update={"payload_sha256": "d" * 64}
        )
        with self.assertRaises(AgentServiceError) as changed:
            self._build(canary=tampered)
        self.assertEqual(
            changed.exception.code,
            "single_case_first_node_payload_changed",
        )

    def test_fails_closed_when_single_case_worst_cost_exceeds_budget(self) -> None:
        with self.assertRaises(AgentServiceError) as raised:
            build_single_case_six_step_live_preflight(
                execution_preview=self.execution,
                provider_snapshot=self.snapshot,
                consent=self.consent,
                budget=_budget(limit=0.7),
                single_node_canary_result=self.canary_result,
            )
        self.assertEqual(raised.exception.code, "model_budget_exceeded")

    def _build(self, canary=...):  # type: ignore[no-untyped-def]
        return build_single_case_six_step_live_preflight(
            execution_preview=self.execution,
            provider_snapshot=self.snapshot,
            consent=self.consent,
            budget=self.budget,
            single_node_canary_result=(
                self.canary_result if canary is ... else canary
            ),
        )


if __name__ == "__main__":
    unittest.main()

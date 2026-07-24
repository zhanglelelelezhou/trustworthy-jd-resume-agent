from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from agent_service.credential_store import (
    CredentialVault,
    InMemoryCredentialStore,
)
from agent_service.errors import AgentServiceError, ProviderInvocationError
from agent_service.eval_ledger import EvalLedgerSettings, SqliteEvalLedger
from agent_service.eval_state_artifact import (
    EncryptedEvalStateArtifactStore,
    EvalStateArtifactSettings,
)
from agent_service.extract_requirements_eval import (
    build_extract_requirements_calibration_cases,
)
from agent_service.privacy_gateway import (
    BudgetAccount,
    BudgetManager,
    BudgetScope,
    ConsentRegistry,
    LocalIdentityVault,
)
from agent_service.provider import (
    ProviderResponse,
    ProviderUsage,
    SyntheticRecordingProviderAdapter,
)
from agent_service.security_events import InMemorySecurityEventLedger
from agent_service.single_node_canary_execution import (
    RunSingleNodeCanaryRequest,
    SINGLE_NODE_CANARY_EXECUTION_VERSION,
    SingleNodeCanaryExecutionService,
)
from agent_service.six_step_execution import (
    build_synthetic_six_step_execution_envelope_preview,
)
from tests.test_six_step_execution_envelope import (
    PROVIDER_BINDING,
    _audit,
    _budget,
    _snapshot,
)


ACCOUNT_ID = "single-node-canary-test-budget"


class SingleNodeCanaryExecutionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory()
        root = Path(self.tempdir.name)
        self.credentials = CredentialVault(InMemoryCredentialStore())
        self.ledger = SqliteEvalLedger(
            settings=EvalLedgerSettings(database_path=root / "eval.sqlite3"),
            budget_account_id=ACCOUNT_ID,
        )
        self.artifacts = EncryptedEvalStateArtifactStore(
            settings=EvalStateArtifactSettings(
                database_path=root / "artifacts.sqlite3"
            ),
            vault=self.credentials,
        )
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
        self.consent_registry = ConsentRegistry()
        from tests.test_single_node_canary import SingleNodeCanaryTests

        consent_fixture = SingleNodeCanaryTests()
        consent_fixture.setUp()
        self.consent_registry.grant(consent_fixture.consent)
        self.budget_manager = BudgetManager()
        self.budget_manager.add_account(
            BudgetAccount(
                account_id=ACCOUNT_ID,
                scope=BudgetScope.MODEL_EVAL,
                hard_limit_yuan=100.0,
            )
        )
        self.provider_calls = []
        self.provider_mode = "success"

        def adapter_factory(profile, _vault):  # type: ignore[no-untyped-def]
            def responder(request):  # type: ignore[no-untyped-def]
                self.provider_calls.append(request)
                if self.provider_mode == "uncertain":
                    raise ProviderInvocationError(
                        "synthetic_dispatch_uncertain",
                        "synthetic uncertain dispatch",
                        retryable=True,
                    )
                case = next(
                    item
                    for item in build_extract_requirements_calibration_cases()
                    if item.role_key == "agent_application"
                )
                output = {
                    "requirements": [
                        {
                            "normalized_skill": skill,
                            "source_quote": case.job_description,
                            "importance": 5,
                            "is_mandatory": True,
                            "requirement_type": "core",
                            "reason": "岗位原文明确要求该技术。",
                            "expected_evidence": ["可核验的项目实现记录"],
                        }
                        for skill in case.gold_skills
                    ],
                    "warnings": [],
                }
                return ProviderResponse(
                    provider_request_id="provider-canary-test-1",
                    model_snapshot=profile.model_snapshot,
                    output_text=json.dumps(
                        output,
                        ensure_ascii=False,
                        separators=(",", ":"),
                    ),
                    usage=ProviderUsage(
                        input_tokens=550,
                        output_tokens=240,
                    ),
                )

            return SyntheticRecordingProviderAdapter(
                provider_id=profile.provider_id,
                endpoint=profile.endpoint,
                responder=responder,
                adapter_version=profile.adapter_version,
            )

        self.service = SingleNodeCanaryExecutionService(
            credential_vault=self.credentials,
            consent_registry=self.consent_registry,
            budget_manager=self.budget_manager,
            budget_account_id=ACCOUNT_ID,
            audit_ledger=self.ledger,
            security_event_ledger=InMemorySecurityEventLedger(),
            identity_vault=LocalIdentityVault(),
            adapter_factory=adapter_factory,
            snapshot_resolver=lambda: self.snapshot,
            state_version_resolver=lambda _session_id: 1,
            provider_binding_resolver=lambda: PROVIDER_BINDING,
            execution_preview_resolver=lambda: self.execution_preview,
            eval_ledger=self.ledger,
            artifact_store=self.artifacts,
        )

    def tearDown(self) -> None:
        self.tempdir.cleanup()

    def test_one_time_live_canary_stages_result_and_commits_known_cost(self) -> None:
        preview = self.service.prepare()

        self.assertFalse(preview.network_called)
        self.assertFalse(preview.budget_reservation_created)
        self.assertTrue(preview.execution_endpoint_available)
        result = self.service.run(self._run_request(preview))

        self.assertEqual(result.status, "completed")
        self.assertEqual(result.eval_gate, "pass")
        self.assertEqual(len(self.provider_calls), 1)
        self.assertTrue(result.provider_result_durably_staged)
        self.assertFalse(result.agent_state_committed)
        self.assertFalse(result.next_graph_node_executed)
        self.assertEqual(result.reservation_status, "committed")
        self.assertEqual(self.ledger.total_reserved_yuan(ACCOUNT_ID), 0)
        self.assertEqual(
            self.ledger.total_spent_yuan(ACCOUNT_ID),
            result.actual_cost_yuan,
        )
        self.assertGreater(result.actual_cost_yuan or 0, 0)
        artifact = self.artifacts.load_checkpoint(
            self.artifacts.load_receipt(
                result.encrypted_result_artifact_id or ""
            )
        )
        self.assertIn('"requirements"', artifact.state_objects[0].synthetic_value)
        ledger_bytes = (Path(self.tempdir.name) / "eval.sqlite3").read_bytes()
        artifact_bytes = (Path(self.tempdir.name) / "artifacts.sqlite3").read_bytes()
        self.assertNotIn("岗位原文明确要求该技术".encode("utf-8"), ledger_bytes)
        self.assertNotIn("岗位原文明确要求该技术".encode("utf-8"), artifact_bytes)

        self.service.invalidate()
        restored = self.service.restore_last_result(
            provider_binding_sha256=PROVIDER_BINDING,
            plan_sha256=self.execution_preview.envelope.plan_sha256,
        )
        self.assertIsNotNone(restored)
        self.assertEqual(restored.transaction_id, result.transaction_id)
        self.assertEqual(restored.eval_gate, "pass")

        with self.assertRaises(AgentServiceError) as reused:
            self.service.run(self._run_request(preview))
        self.assertEqual(
            reused.exception.code,
            "single_node_canary_execution_token_invalid_or_used",
        )
        with self.assertRaises(AgentServiceError) as repeated:
            self.service.prepare()
        self.assertEqual(
            repeated.exception.code,
            "single_node_canary_previous_attempt_exists",
        )

    def test_dispatch_error_becomes_uncertain_and_holds_worst_cost(self) -> None:
        self.provider_mode = "uncertain"
        preview = self.service.prepare()

        result = self.service.run(self._run_request(preview))

        self.assertEqual(result.status, "uncertain")
        self.assertEqual(result.eval_gate, "not_evaluated")
        self.assertEqual(result.reservation_status, "held")
        self.assertTrue(result.provider_dispatch_attempted)
        self.assertFalse(result.retry_permitted)
        self.assertEqual(len(self.provider_calls), 1)
        self.assertEqual(
            self.ledger.total_reserved_yuan(ACCOUNT_ID),
            preview.worst_case_reservation_yuan,
        )
        self.assertEqual(
            self.budget_manager.snapshot(ACCOUNT_ID).reserved_yuan,
            preview.worst_case_reservation_yuan,
        )

    def test_tampered_confirmation_is_consumed_without_provider_call(self) -> None:
        preview = self.service.prepare()
        request = self._run_request(preview).model_copy(
            update={"price_version": "tampered-price"}
        )

        with self.assertRaises(AgentServiceError) as raised:
            self.service.run(request)

        self.assertEqual(
            raised.exception.code,
            "single_node_canary_execution_binding_changed",
        )
        self.assertEqual(self.provider_calls, [])
        with self.assertRaises(AgentServiceError):
            self.service.run(self._run_request(preview))

    @staticmethod
    def _run_request(preview):  # type: ignore[no-untyped-def]
        return RunSingleNodeCanaryRequest(
            execution_token=preview.execution_token,
            execution_plan_sha256=preview.execution_plan_sha256,
            payload_sha256=preview.payload_sha256,
            output_contract_sha256=preview.output_contract_sha256,
            plan_sha256=preview.plan_sha256,
            execution_envelope_sha256=(
                preview.execution_envelope_sha256
            ),
            component_manifest_sha256=preview.component_manifest_sha256,
            provider_binding_sha256=preview.provider_binding_sha256,
            endpoint=preview.endpoint,
            model_snapshot=preview.model_snapshot,
            consent_id=preview.consent_id,
            privacy_policy_version=preview.privacy_policy_version,
            price_version=preview.price_version,
            worst_case_reservation_yuan=(
                preview.worst_case_reservation_yuan
            ),
            confirm_exact_visible_payload=True,
            confirm_single_billable_synthetic_call=True,
            confirm_cost_ceiling=True,
            confirm_no_real_material_or_locked_set=True,
            confirm_no_automatic_retry=True,
        )


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import json
import unittest
from pathlib import Path

from agent_service.errors import AgentServiceError, ProviderInvocationError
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
from agent_service.single_case_checkpoint_handoff import (
    CommitSingleCaseCheckpointHandoffRequest,
    SingleCaseCheckpointHandoffService,
)
from agent_service.single_case_execution_bootstrap import (
    SINGLE_CASE_LIVE_LEDGER_ACCOUNT_ID,
)
from agent_service.single_case_next_node_execution import (
    RunSingleCaseNextNodeRequest,
    SingleCaseNextNodeExecutionService,
)
from tests.test_single_case_execution_bootstrap import (
    SingleCaseExecutionBootstrapTests,
)


class SingleCaseNextNodeExecutionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.fixture = SingleCaseExecutionBootstrapTests(
            methodName=(
                "test_authenticates_handoff_and_exact_next_request_without_side_effects"
            )
        )
        self.fixture.setUp()
        self.bootstrap = self.fixture._build()
        self.runtime = SingleCaseCheckpointHandoffService(
            execution_preview=self.fixture.execution,
            artifact_store=self.fixture.artifacts,
            ledger=self.fixture.ledger,
        )
        self.handoff = self.runtime.commit(
            request=CommitSingleCaseCheckpointHandoffRequest(
                bootstrap_manifest_sha256=self.bootstrap.bootstrap_manifest_sha256,
                source_artifact_id=self.bootstrap.source_artifact_id,
                source_tool_case_id=self.bootstrap.source_tool_case_id,
                target_case_id=self.bootstrap.case_id,
                confirm_controlled_cross_case_rebinding=True,
                confirm_preserve_source_artifact=True,
                confirm_import_encrypted_checkpoint=True,
                confirm_issue_next_node_token_without_execution=True,
            ),
            bootstrap=self.bootstrap,
            source_result=self.fixture.canary,
        )
        self.consent_registry = ConsentRegistry()
        self.consent_registry.grant(self.fixture.consent)
        self.budget_manager = BudgetManager()
        self.budget_manager.add_account(
            BudgetAccount(
                account_id=SINGLE_CASE_LIVE_LEDGER_ACCOUNT_ID,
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
                case = SingleCaseNextNodeExecutionService._calibration_case()
                output = {
                    "evidence_units": (
                        []
                        if self.provider_mode == "eval_fail"
                        else [
                            {
                                "source_quote": unit.source_text,
                                "atomic_claim": unit.source_text,
                                "normalized_skill": unit.normalized_skill,
                                "support_scope": unit.support_scope,
                                "needs_clarification": unit.needs_clarification,
                                "clarification_reason": (
                                    "材料没有说明掌握深度或独立承担范围。"
                                    if unit.needs_clarification
                                    else None
                                ),
                            }
                            for unit in case.gold_units
                        ]
                    ),
                    "warnings": [],
                }
                return ProviderResponse(
                    provider_request_id="provider-next-node-test-1",
                    model_snapshot=profile.model_snapshot,
                    output_text=json.dumps(
                        output,
                        ensure_ascii=False,
                        separators=(",", ":"),
                    ),
                    usage=ProviderUsage(input_tokens=620, output_tokens=410),
                )

            return SyntheticRecordingProviderAdapter(
                provider_id=profile.provider_id,
                endpoint=profile.endpoint,
                responder=responder,
                adapter_version=profile.adapter_version,
            )

        self.service = SingleCaseNextNodeExecutionService(
            credential_vault=self.fixture.vault,
            consent_registry=self.consent_registry,
            budget_manager=self.budget_manager,
            budget_account_id=SINGLE_CASE_LIVE_LEDGER_ACCOUNT_ID,
            audit_ledger=self.fixture.ledger,
            security_event_ledger=InMemorySecurityEventLedger(),
            identity_vault=LocalIdentityVault(),
            adapter_factory=adapter_factory,
            snapshot_resolver=lambda: self.fixture.snapshot,
            state_version_resolver=(
                lambda _session_id: self.fixture.snapshot.configuration_version
            ),
            provider_binding_resolver=(
                lambda: self.bootstrap.provider_binding_sha256
            ),
            eval_ledger=self.fixture.ledger,
        )

    def tearDown(self) -> None:
        self.fixture.tearDown()

    def test_prepare_is_read_only_and_exactly_bound_to_node_two(self) -> None:
        preview = self._prepare()

        self.assertEqual(preview.passed_check_count, 24)
        self.assertEqual(preview.node_order, 2)
        self.assertEqual(preview.node_key, "extract_evidence")
        self.assertEqual(preview.tool, "extract_resume_evidence")
        self.assertEqual(
            preview.source_checkpoint_artifact_id,
            self.handoff.target_artifact_id,
        )
        self.assertEqual(
            preview.payload_sha256,
            self.bootstrap.next_request.payload_sha256,
        )
        self.assertEqual(
            preview.materialized_payload,
            self.bootstrap.next_request.materialized_payload,
        )
        self.assertFalse(preview.network_called)
        self.assertFalse(preview.model_called)
        self.assertFalse(preview.budget_reservation_created)
        self.assertEqual(self.provider_calls, [])
        self.assertEqual(
            self.budget_manager.snapshot(
                SINGLE_CASE_LIVE_LEDGER_ACCOUNT_ID
            ).reserved_yuan,
            0,
        )

    def test_one_call_passes_eval_and_commits_only_node_two(self) -> None:
        preview = self._prepare()
        result = self.service.run(self._request(preview))

        self.assertEqual(result.status, "completed")
        self.assertEqual(result.eval_gate, "pass")
        self.assertEqual(len(self.provider_calls), 1)
        self.assertTrue(result.provider_result_durably_staged)
        self.assertTrue(result.formal_eval_checkpoint_committed)
        self.assertEqual(
            result.completed_node_keys,
            ["extract_requirements", "extract_evidence"],
        )
        self.assertEqual(result.next_node_keys, ["match_initial"])
        self.assertFalse(result.next_graph_node_executed)
        self.assertFalse(result.business_agent_state_committed)
        self.assertEqual(result.reservation_status, "committed")
        self.assertEqual(
            self.fixture.ledger.total_reserved_yuan(
                SINGLE_CASE_LIVE_LEDGER_ACCOUNT_ID
            ),
            0,
        )
        self.assertEqual(
            self.fixture.ledger.total_spent_yuan(
                SINGLE_CASE_LIVE_LEDGER_ACCOUNT_ID
            ),
            result.actual_cost_yuan,
        )
        self.assertIsNotNone(result.checkpoint_after_artifact_id)
        artifact_db = Path(self.fixture.tempdir.name) / "artifacts.sqlite3"
        self.assertNotIn(
            "材料没有说明掌握深度".encode("utf-8"),
            artifact_db.read_bytes(),
        )

        with self.assertRaises(AgentServiceError) as repeated:
            self.service.prepare(
                source_result=self.fixture.canary,
                bootstrap=self.bootstrap,
                runtime=self.runtime,
            )
        self.assertEqual(
            repeated.exception.code,
            "single_case_next_node_result_already_exists",
        )

    def test_eval_failure_is_charged_without_checkpoint_advance(self) -> None:
        self.provider_mode = "eval_fail"
        preview = self._prepare()
        result = self.service.run(self._request(preview))

        self.assertEqual(result.status, "completed")
        self.assertEqual(result.eval_gate, "fail")
        self.assertEqual(len(self.provider_calls), 1)
        self.assertEqual(result.reservation_status, "committed")
        self.assertFalse(result.provider_result_durably_staged)
        self.assertFalse(result.formal_eval_checkpoint_committed)
        self.assertEqual(result.completed_node_keys, ["extract_requirements"])
        self.assertEqual(result.next_node_keys, ["extract_evidence"])
        self.assertGreater(result.actual_cost_yuan or 0, 0)

    def test_dispatch_error_is_uncertain_and_holds_worst_cost(self) -> None:
        self.provider_mode = "uncertain"
        preview = self._prepare()
        result = self.service.run(self._request(preview))

        self.assertEqual(result.status, "uncertain")
        self.assertEqual(result.eval_gate, "not_evaluated")
        self.assertEqual(result.reservation_status, "held")
        self.assertTrue(result.provider_dispatch_attempted)
        self.assertFalse(result.retry_permitted)
        self.assertEqual(len(self.provider_calls), 1)
        self.assertEqual(
            self.fixture.ledger.total_reserved_yuan(
                SINGLE_CASE_LIVE_LEDGER_ACCOUNT_ID
            ),
            preview.worst_case_reservation_yuan,
        )
        self.assertEqual(result.completed_node_keys, ["extract_requirements"])
        self.assertEqual(result.next_node_keys, ["extract_evidence"])

    def test_tampered_confirmation_consumes_token_without_provider_call(self) -> None:
        preview = self._prepare()
        tampered = self._request(preview).model_copy(
            update={"price_version": "tampered-price"}
        )

        with self.assertRaises(AgentServiceError) as raised:
            self.service.run(tampered)
        self.assertEqual(
            raised.exception.code,
            "single_case_next_node_confirmation_changed",
        )
        self.assertEqual(self.provider_calls, [])
        with self.assertRaises(AgentServiceError):
            self.service.run(self._request(preview))

    def _prepare(self):  # type: ignore[no-untyped-def]
        return self.service.prepare(
            source_result=self.fixture.canary,
            bootstrap=self.bootstrap,
            runtime=self.runtime,
        )

    @staticmethod
    def _request(preview):  # type: ignore[no-untyped-def]
        return RunSingleCaseNextNodeRequest(
            execution_token=preview.execution_confirmation.execution_token,
            execution_plan_sha256=preview.execution_plan_sha256,
            run_id=preview.run_id,
            case_id=preview.case_id,
            calibration_case_id=preview.calibration_case_id,
            source_checkpoint_artifact_id=preview.source_checkpoint_artifact_id,
            source_checkpoint_state_sha256=preview.source_checkpoint_state_sha256,
            source_checkpoint_envelope_sha256=(
                preview.source_checkpoint_envelope_sha256
            ),
            payload_sha256=preview.payload_sha256,
            output_contract_sha256=preview.output_contract_sha256,
            plan_sha256=preview.plan_sha256,
            execution_envelope_sha256=preview.execution_envelope_sha256,
            component_manifest_sha256=preview.component_manifest_sha256,
            provider_binding_sha256=preview.provider_binding_sha256,
            endpoint=preview.endpoint,
            model_snapshot=preview.model_snapshot,
            consent_id=preview.consent_id,
            privacy_policy_version=preview.privacy_policy_version,
            price_version=preview.price_version,
            worst_case_reservation_yuan=preview.worst_case_reservation_yuan,
            confirm_exact_visible_synthetic_payload=True,
            confirm_single_billable_model_call=True,
            confirm_cost_ceiling=True,
            confirm_semantic_eval_before_commit=True,
            confirm_no_automatic_retry_or_next_node=True,
        )


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import json
import unittest
from pathlib import Path

from agent_service.errors import AgentServiceError, ProviderInvocationError
from agent_service.provider import (
    ProviderResponse,
    ProviderUsage,
    SyntheticRecordingProviderAdapter,
)
from agent_service.single_case_execution_bootstrap import (
    SINGLE_CASE_LIVE_LEDGER_ACCOUNT_ID,
)
from agent_service.single_case_match_node_execution import (
    RunSingleCaseMatchNodeRequest,
    SingleCaseMatchNodeExecutionService,
)
from tests import test_single_case_next_node_execution as node_two_module


class SingleCaseMatchNodeExecutionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.node_two = node_two_module.SingleCaseNextNodeExecutionTests(
            methodName="test_one_call_passes_eval_and_commits_only_node_two"
        )
        self.node_two.setUp()
        node_two_preview = self.node_two._prepare()
        self.source_result = self.node_two.service.run(
            self.node_two._request(node_two_preview)
        )
        self.provider_calls = []
        self.provider_mode = "success"

        def adapter_factory(profile, _vault):  # type: ignore[no-untyped-def]
            def responder(request):  # type: ignore[no-untyped-def]
                self.provider_calls.append(request)
                if self.provider_mode == "uncertain":
                    raise ProviderInvocationError(
                        "synthetic_match_dispatch_uncertain",
                        "synthetic match dispatch uncertain",
                        retryable=True,
                    )
                payload = json.loads(request.payload)
                context = payload["context"]
                requirements = json.loads(context["requirements"])
                evidence = json.loads(context["evidence"])
                evidence_by_skill = {
                    item["normalized_skill"]: item
                    for item in evidence["items"]
                }
                matches = []
                for requirement in requirements["items"]:
                    item = evidence_by_skill[requirement["normalized_skill"]]
                    matches.append({
                        "requirement_id": requirement["requirement_id"],
                        "primary_evidence_id": item["evidence_id"],
                        "supporting_evidence_ids": [],
                        "match_status": "clue",
                        "reason_code": "knowledge_only",
                        "unmet_semantic_evidence": (
                            requirement["semantic_expected_evidence"]
                        ),
                        "needs_clarification": True,
                    })
                if self.provider_mode == "eval_fail":
                    matches[0]["match_status"] = "satisfied"
                    matches[0]["reason_code"] = "direct_support"
                    matches[0]["unmet_semantic_evidence"] = []
                    matches[0]["needs_clarification"] = False
                output = {
                    "requirement_version": requirements["version"],
                    "evidence_version": evidence["version"],
                    "matches": matches,
                    "warnings": [],
                }
                return ProviderResponse(
                    provider_request_id="provider-match-node-test-1",
                    model_snapshot=profile.model_snapshot,
                    output_text=json.dumps(
                        output,
                        ensure_ascii=False,
                        separators=(",", ":"),
                    ),
                    usage=ProviderUsage(input_tokens=1_200, output_tokens=600),
                )

            return SyntheticRecordingProviderAdapter(
                provider_id=profile.provider_id,
                endpoint=profile.endpoint,
                responder=responder,
                adapter_version=profile.adapter_version,
            )

        self.service = SingleCaseMatchNodeExecutionService(
            credential_vault=self.node_two.fixture.vault,
            consent_registry=self.node_two.consent_registry,
            budget_manager=self.node_two.budget_manager,
            budget_account_id=SINGLE_CASE_LIVE_LEDGER_ACCOUNT_ID,
            audit_ledger=self.node_two.fixture.ledger,
            security_event_ledger=self.node_two.service.security_event_ledger,
            identity_vault=self.node_two.service.identity_vault,
            adapter_factory=adapter_factory,
            snapshot_resolver=lambda: self.node_two.fixture.snapshot,
            state_version_resolver=(
                lambda _session_id: (
                    self.node_two.fixture.snapshot.configuration_version
                )
            ),
            provider_binding_resolver=(
                lambda: self.node_two.bootstrap.provider_binding_sha256
            ),
            eval_ledger=self.node_two.fixture.ledger,
        )

    def tearDown(self) -> None:
        self.node_two.tearDown()

    def test_prepare_revalidates_upstream_and_is_read_only(self) -> None:
        preview = self._prepare()

        self.assertEqual(preview.passed_check_count, 28)
        self.assertEqual(preview.node_order, 3)
        self.assertEqual(preview.node_key, "match_initial")
        self.assertEqual(preview.tool, "match_requirements_to_evidence")
        self.assertEqual(
            preview.source_checkpoint_artifact_id,
            self.source_result.checkpoint_after_artifact_id,
        )
        self.assertTrue(preview.upstream_provider_outputs_revalidated)
        self.assertTrue(preview.deterministic_state_projection_used)
        self.assertEqual(self.provider_calls, [])
        self.assertFalse(preview.network_called)
        self.assertFalse(preview.model_called)
        self.assertFalse(preview.budget_reservation_created)
        self.assertNotIn("合成AI 应用或 Agent岗位", preview.materialized_payload)
        self.assertNotIn("合成简历材料｜", preview.materialized_payload)

    def test_one_call_passes_eval_and_commits_only_node_three(self) -> None:
        preview = self._prepare()
        result = self.service.run(self._request(preview))

        self.assertEqual(result.status, "completed")
        self.assertEqual(result.eval_gate, "pass")
        self.assertEqual(len(self.provider_calls), 1)
        self.assertTrue(result.provider_result_durably_staged)
        self.assertTrue(result.formal_eval_checkpoint_committed)
        self.assertEqual(
            result.completed_node_keys,
            ["extract_requirements", "extract_evidence", "match_initial"],
        )
        self.assertEqual(result.next_node_keys, ["score_initial"])
        self.assertFalse(result.next_graph_node_executed)
        self.assertEqual(result.reservation_status, "committed")
        artifact_db = Path(self.node_two.fixture.tempdir.name) / "artifacts.sqlite3"
        self.assertNotIn(
            "requirement_version".encode("utf-8"),
            artifact_db.read_bytes(),
        )

        with self.assertRaises(AgentServiceError) as repeated:
            self._prepare()
        self.assertEqual(
            repeated.exception.code,
            "single_case_match_node_result_already_exists",
        )

    def test_eval_failure_is_charged_without_checkpoint_advance(self) -> None:
        self.provider_mode = "eval_fail"
        preview = self._prepare()
        result = self.service.run(self._request(preview))

        self.assertEqual(result.status, "completed")
        self.assertEqual(result.eval_gate, "fail")
        self.assertEqual(len(self.provider_calls), 1)
        self.assertEqual(result.reservation_status, "committed")
        self.assertFalse(result.formal_eval_checkpoint_committed)
        self.assertEqual(
            result.completed_node_keys,
            ["extract_requirements", "extract_evidence"],
        )
        self.assertEqual(result.next_node_keys, ["match_initial"])

    def test_dispatch_error_holds_budget_without_retry(self) -> None:
        self.provider_mode = "uncertain"
        preview = self._prepare()
        result = self.service.run(self._request(preview))

        self.assertEqual(result.status, "uncertain")
        self.assertEqual(result.eval_gate, "not_evaluated")
        self.assertEqual(result.reservation_status, "held")
        self.assertEqual(len(self.provider_calls), 1)
        self.assertEqual(result.automatic_retry_count, 0)
        self.assertFalse(result.retry_permitted)
        self.assertEqual(result.next_node_keys, ["match_initial"])

    def test_tampered_confirmation_consumes_token_before_provider(self) -> None:
        preview = self._prepare()
        tampered = self._request(preview).model_copy(
            update={"trusted_projection_sha256": "f" * 64}
        )

        with self.assertRaises(AgentServiceError) as raised:
            self.service.run(tampered)
        self.assertEqual(
            raised.exception.code,
            "single_case_match_node_confirmation_changed",
        )
        self.assertEqual(self.provider_calls, [])
        with self.assertRaises(AgentServiceError):
            self.service.run(self._request(preview))

    def _prepare(self):  # type: ignore[no-untyped-def]
        return self.service.prepare(
            source_result=self.source_result,
            runtime=self.node_two.runtime,
        )

    @staticmethod
    def _request(preview):  # type: ignore[no-untyped-def]
        return RunSingleCaseMatchNodeRequest(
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
            upstream_requirements_object_sha256=(
                preview.upstream_requirements_object_sha256
            ),
            upstream_evidence_object_sha256=(
                preview.upstream_evidence_object_sha256
            ),
            trusted_projection_sha256=preview.trusted_projection_sha256,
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
            confirm_exact_visible_structured_payload=True,
            confirm_single_billable_model_call=True,
            confirm_cost_ceiling=True,
            confirm_semantic_eval_before_commit=True,
            confirm_no_automatic_retry_or_next_node=True,
        )


if __name__ == "__main__":
    unittest.main()

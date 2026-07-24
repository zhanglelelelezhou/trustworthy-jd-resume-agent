from __future__ import annotations

import json
import unittest

from agent_service.errors import AgentServiceError, ProviderInvocationError
from agent_service.provider import ProviderResponse, ProviderUsage, SyntheticRecordingProviderAdapter
from agent_service.single_case_execution_bootstrap import SINGLE_CASE_LIVE_LEDGER_ACCOUNT_ID
from agent_service.single_case_questions_node_execution import (
    RunSingleCaseQuestionsNodeRequest,
    SingleCaseQuestionsNodeExecutionService,
)
from agent_service.single_case_questions_node_preflight import SingleCaseQuestionsNodePreflightService
from tests import test_single_case_score_node_execution as node_four_module


class SingleCaseQuestionsNodeExecutionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.node_four = node_four_module.SingleCaseScoreNodeExecutionTests(
            methodName="test_local_score_commit_advances_only_node_four"
        )
        self.node_four.setUp()
        score_preview = self.node_four._prepare()
        self.score_result = self.node_four.service.run(self.node_four._request(score_preview))
        self.match_result = self.node_four.source_result
        node_two = self.node_four.node_three.node_two
        self.provider_calls = []
        self.provider_mode = "success"

        def adapter_factory(profile, _vault):  # type: ignore[no-untyped-def]
            def responder(request):  # type: ignore[no-untyped-def]
                self.provider_calls.append(request)
                if self.provider_mode == "uncertain":
                    raise ProviderInvocationError("synthetic_questions_uncertain", "uncertain", retryable=True)
                context = json.loads(request.payload)["context"]
                gaps = json.loads(context["gaps"])
                selected = gaps["selected_gaps"]
                if self.provider_mode == "eval_fail":
                    selected = selected[:-1]
                output = {
                    "policy_version": gaps["policy_version"],
                    "round_number": 1,
                    "questions": [
                        {
                            "requirement_id": item["requirement_id"],
                            "purpose": f"核实 {item['normalized_skill']} 的真实实践范围",
                            "why_asked": "回答可能改变当前证据结论",
                            "plain_language_explanation": "请说明你真实做过的部分",
                            "prompt": f"你是否在真实任务中使用过 {item['normalized_skill']}？请说明个人动作和结果。",
                        }
                        for item in selected
                    ],
                }
                return ProviderResponse(
                    provider_request_id="provider-questions-node-test-1",
                    model_snapshot=profile.model_snapshot,
                    output_text=json.dumps(output, ensure_ascii=False, separators=(",", ":")),
                    usage=ProviderUsage(input_tokens=900, output_tokens=420),
                )
            return SyntheticRecordingProviderAdapter(
                provider_id=profile.provider_id, endpoint=profile.endpoint,
                responder=responder, adapter_version=profile.adapter_version,
            )

        preflight = SingleCaseQuestionsNodePreflightService(
            consent_registry=node_two.consent_registry,
            budget_manager=node_two.budget_manager,
            budget_account_id=SINGLE_CASE_LIVE_LEDGER_ACCOUNT_ID,
            snapshot_resolver=lambda: node_two.fixture.snapshot,
            provider_binding_resolver=lambda: node_two.bootstrap.provider_binding_sha256,
        )
        self.service = SingleCaseQuestionsNodeExecutionService(
            preflight_service=preflight,
            credential_vault=node_two.fixture.vault,
            consent_registry=node_two.consent_registry,
            budget_manager=node_two.budget_manager,
            budget_account_id=SINGLE_CASE_LIVE_LEDGER_ACCOUNT_ID,
            audit_ledger=node_two.fixture.ledger,
            security_event_ledger=node_two.service.security_event_ledger,
            identity_vault=node_two.service.identity_vault,
            adapter_factory=adapter_factory,
            snapshot_resolver=lambda: node_two.fixture.snapshot,
            state_version_resolver=lambda _session_id: node_two.fixture.snapshot.configuration_version,
            provider_binding_resolver=lambda: node_two.bootstrap.provider_binding_sha256,
            eval_ledger=node_two.fixture.ledger,
        )
        self.runtime = node_two.runtime

    def tearDown(self) -> None:
        self.node_four.tearDown()

    def test_one_call_finalizes_and_commits_only_node_five(self) -> None:
        preview = self._prepare()
        self.assertEqual(preview.passed_check_count, 34)
        self.assertEqual(self.provider_calls, [])
        result = self.service.run(self._request(preview))
        self.assertEqual(result.status, "completed")
        self.assertEqual(result.eval_gate, "pass")
        self.assertEqual(len(self.provider_calls), 1)
        self.assertEqual([q.requirement_id for q in result.question_set.questions], [
            "req-agent_application-2", "req-agent_application-4", "req-agent_application-1"
        ])
        self.assertTrue(all(q.dynamic_memory_prompts for q in result.question_set.questions))
        self.assertEqual(result.completed_node_keys[-1], "questions_round_1")
        self.assertEqual(len(result.next_node_keys), 1)
        self.assertFalse(result.next_graph_node_executed)

    def test_eval_failure_charges_without_checkpoint(self) -> None:
        self.provider_mode = "eval_fail"
        preview = self._prepare()
        result = self.service.run(self._request(preview))
        self.assertEqual(result.eval_gate, "fail")
        self.assertEqual(result.reservation_status, "committed")
        self.assertFalse(result.formal_eval_checkpoint_committed)
        self.assertEqual(result.next_node_keys, ["questions_round_1"])

    def test_uncertain_dispatch_holds_without_retry(self) -> None:
        self.provider_mode = "uncertain"
        preview = self._prepare()
        result = self.service.run(self._request(preview))
        self.assertEqual(result.status, "uncertain")
        self.assertEqual(result.reservation_status, "held")
        self.assertEqual(len(self.provider_calls), 1)
        self.assertEqual(result.automatic_retry_count, 0)

    def test_tamper_consumes_token(self) -> None:
        preview = self._prepare()
        tampered = self._request(preview).model_copy(update={"payload_sha256": "f" * 64})
        with self.assertRaises(AgentServiceError):
            self.service.run(tampered)
        with self.assertRaises(AgentServiceError):
            self.service.run(self._request(preview))
        self.assertEqual(self.provider_calls, [])

    def _prepare(self):  # type: ignore[no-untyped-def]
        return self.service.prepare(
            source_result=self.score_result,
            match_source_result=self.match_result,
            runtime=self.runtime,
        )

    @staticmethod
    def _request(preview):  # type: ignore[no-untyped-def]
        return RunSingleCaseQuestionsNodeRequest(
            execution_token=preview.execution_confirmation.execution_token,
            execution_plan_sha256=preview.execution_plan_sha256,
            run_id=preview.run_id, case_id=preview.case_id,
            calibration_case_id=preview.calibration_case_id,
            source_checkpoint_artifact_id=preview.source_checkpoint_artifact_id,
            source_checkpoint_state_sha256=preview.source_checkpoint_state_sha256,
            source_checkpoint_envelope_sha256=preview.source_checkpoint_envelope_sha256,
            deterministic_selection_sha256=preview.deterministic_selection_sha256,
            payload_sha256=preview.payload_sha256,
            output_contract_sha256=preview.output_contract_sha256,
            plan_sha256=preview.plan_sha256,
            execution_envelope_sha256=preview.execution_envelope_sha256,
            component_manifest_sha256=preview.component_manifest_sha256,
            provider_binding_sha256=preview.provider_binding_sha256,
            endpoint=preview.endpoint, model_snapshot=preview.model_snapshot,
            consent_id=preview.consent_id,
            privacy_policy_version=preview.privacy_policy_version,
            price_version=preview.price_version,
            worst_case_reservation_yuan=preview.worst_case_reservation_yuan,
            confirm_exact_visible_two_field_payload=True,
            confirm_single_billable_model_call=True,
            confirm_deterministic_selection_and_finalization=True,
            confirm_eval_before_checkpoint_commit=True,
            confirm_no_automatic_retry_or_next_node=True,
        )


if __name__ == "__main__":
    unittest.main()

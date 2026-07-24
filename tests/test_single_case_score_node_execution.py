from __future__ import annotations

import unittest

from agent_service.errors import AgentServiceError
from agent_service.single_case_score_node_execution import (
    RunSingleCaseScoreNodeRequest,
    SingleCaseScoreNodeExecutionService,
)
from tests import test_single_case_match_node_execution as node_three_module


class SingleCaseScoreNodeExecutionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.node_three = node_three_module.SingleCaseMatchNodeExecutionTests(
            methodName="test_one_call_passes_eval_and_commits_only_node_three"
        )
        self.node_three.setUp()
        preview = self.node_three._prepare()
        self.source_result = self.node_three.service.run(
            self.node_three._request(preview)
        )
        self.service = SingleCaseScoreNodeExecutionService(
            eval_ledger=self.node_three.node_two.fixture.ledger,
        )

    def tearDown(self) -> None:
        self.node_three.tearDown()

    def test_prepare_revalidates_and_recomputes_without_side_effects(self) -> None:
        preview = self._prepare()

        self.assertEqual(preview.passed_check_count, 24)
        self.assertEqual(preview.node_key, "score_initial")
        self.assertEqual(preview.node_order, 4)
        self.assertEqual(preview.tool, "calculate_match_score")
        self.assertEqual(preview.score.policy_version, "m4-score-policy-v2")
        self.assertEqual(preview.score.value, 30.0)
        self.assertEqual(preview.score.evaluation_coverage, 1.0)
        self.assertEqual(len(preview.score.contributions), 4)
        self.assertFalse(preview.network_called)
        self.assertFalse(preview.model_called)
        self.assertFalse(preview.provider_dispatch_allowed)
        self.assertFalse(preview.budget_mutation_allowed)

        recovered = self.node_three.node_two.runtime.executor.recover(
            run_id=preview.run_id,
            case_id=preview.case_id,
        )
        self.assertEqual(recovered.completed_node_keys[-1], "match_initial")
        self.assertEqual(recovered.next_node_keys, ["score_initial"])

    def test_local_score_commit_advances_only_node_four(self) -> None:
        preview = self._prepare()
        result = self.service.run(self._request(preview))

        self.assertEqual(result.status, "completed")
        self.assertEqual(result.deterministic_gate, "pass")
        self.assertEqual(result.score, preview.score)
        self.assertTrue(result.deterministic_result_durably_staged)
        self.assertTrue(result.formal_checkpoint_committed)
        self.assertEqual(result.completed_node_keys, [
            "extract_requirements",
            "extract_evidence",
            "match_initial",
            "score_initial",
        ])
        self.assertEqual(result.next_node_keys, ["questions_round_1"])
        self.assertFalse(result.provider_dispatch_attempted)
        self.assertFalse(result.network_called)
        self.assertFalse(result.model_called)
        self.assertFalse(result.budget_mutated)
        self.assertEqual(result.actual_cost_yuan, 0)

        with self.assertRaises(AgentServiceError) as repeated:
            self._prepare()
        self.assertEqual(
            repeated.exception.code,
            "single_case_score_node_result_already_exists",
        )

    def test_tampered_score_hash_consumes_preview_without_commit(self) -> None:
        preview = self._prepare()
        tampered = self._request(preview).model_copy(
            update={"score_sha256": "f" * 64}
        )

        with self.assertRaises(AgentServiceError) as raised:
            self.service.run(tampered)
        self.assertEqual(
            raised.exception.code,
            "single_case_score_node_confirmation_changed",
        )
        recovered = self.node_three.node_two.runtime.executor.recover(
            run_id=preview.run_id,
            case_id=preview.case_id,
        )
        self.assertEqual(recovered.next_node_keys, ["score_initial"])

    def _prepare(self):  # type: ignore[no-untyped-def]
        return self.service.prepare(
            source_result=self.source_result,
            runtime=self.node_three.node_two.runtime,
        )

    @staticmethod
    def _request(preview):  # type: ignore[no-untyped-def]
        return RunSingleCaseScoreNodeRequest(
            execution_token=preview.execution_confirmation.execution_token,
            execution_plan_sha256=preview.execution_plan_sha256,
            run_id=preview.run_id,
            case_id=preview.case_id,
            source_checkpoint_artifact_id=preview.source_checkpoint_artifact_id,
            source_checkpoint_state_sha256=preview.source_checkpoint_state_sha256,
            source_checkpoint_envelope_sha256=preview.source_checkpoint_envelope_sha256,
            source_match_transaction_id=preview.source_match_transaction_id,
            upstream_checkpoint_artifact_id=preview.upstream_checkpoint_artifact_id,
            trusted_projection_sha256=preview.trusted_projection_sha256,
            requirements_sha256=preview.requirements_sha256,
            evidence_sha256=preview.evidence_sha256,
            matches_sha256=preview.matches_sha256,
            score_sha256=preview.score_sha256,
            plan_sha256=preview.plan_sha256,
            execution_envelope_sha256=preview.execution_envelope_sha256,
            component_manifest_sha256=preview.component_manifest_sha256,
            provider_binding_sha256=preview.provider_binding_sha256,
            confirm_visible_score_breakdown=True,
            confirm_local_deterministic_commit=True,
            confirm_no_model_network_or_fee=True,
            confirm_no_next_node_execution=True,
        )


if __name__ == "__main__":
    unittest.main()

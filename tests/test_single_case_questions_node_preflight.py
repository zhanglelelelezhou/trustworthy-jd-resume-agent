from __future__ import annotations

import json
import unittest

from agent_service.single_case_execution_bootstrap import (
    SINGLE_CASE_LIVE_LEDGER_ACCOUNT_ID,
)
from agent_service.single_case_questions_node_preflight import (
    SingleCaseQuestionsNodePreflightService,
)
from tests import test_single_case_score_node_execution as node_four_module


class SingleCaseQuestionsNodePreflightTests(unittest.TestCase):
    def setUp(self) -> None:
        self.node_four = node_four_module.SingleCaseScoreNodeExecutionTests(
            methodName="test_local_score_commit_advances_only_node_four"
        )
        self.node_four.setUp()
        score_preview = self.node_four._prepare()
        self.score_result = self.node_four.service.run(
            self.node_four._request(score_preview)
        )
        self.match_result = self.node_four.source_result
        node_two = self.node_four.node_three.node_two
        self.service = SingleCaseQuestionsNodePreflightService(
            consent_registry=node_two.consent_registry,
            budget_manager=node_two.budget_manager,
            budget_account_id=SINGLE_CASE_LIVE_LEDGER_ACCOUNT_ID,
            snapshot_resolver=lambda: node_two.fixture.snapshot,
            provider_binding_resolver=(
                lambda: node_two.bootstrap.provider_binding_sha256
            ),
        )

    def tearDown(self) -> None:
        self.node_four.tearDown()

    def test_preflight_selects_gaps_and_has_zero_side_effects(self) -> None:
        budget_before = self.node_four.node_three.node_two.budget_manager.snapshot(
            SINGLE_CASE_LIVE_LEDGER_ACCOUNT_ID
        )
        audit_before = self.node_four.node_three.node_two.fixture.ledger.all()

        preview = self._prepare()

        self.assertEqual(preview.passed_check_count, 30)
        self.assertEqual(preview.node_order, 5)
        self.assertEqual(preview.node_key, "questions_round_1")
        self.assertEqual(preview.tool, "generate_clarification_questions")
        self.assertEqual(preview.question_budget, 3)
        self.assertEqual(preview.candidate_gap_count, 4)
        self.assertEqual(preview.selected_gap_count, 3)
        self.assertEqual(preview.deferred_gap_count, 1)
        self.assertEqual(preview.below_threshold_gap_count, 0)
        self.assertEqual(
            [item.normalized_skill for item in preview.selected_gaps],
            ["Agent", "Context Engineering", "Python"],
        )
        self.assertEqual(preview.deferred_requirement_ids, ["req-agent_application-3"])
        self.assertTrue(preview.deterministic_gap_selection_used)
        self.assertTrue(preview.model_may_only_draft_language)
        self.assertTrue(preview.deterministic_finalization_required)
        self.assertFalse(preview.evidence_fragments_sent_to_model)
        self.assertFalse(preview.execution_endpoint_available)
        self.assertFalse(preview.network_called)
        self.assertFalse(preview.model_called)
        self.assertFalse(preview.budget_reservation_created)
        self.assertFalse(preview.request_audit_written)
        self.assertEqual(preview.actual_cost_yuan, 0)

        payload = json.loads(preview.materialized_payload)
        self.assertEqual(
            sorted(payload["context"]),
            ["gaps", "question_history_index"],
        )
        gaps = json.loads(payload["context"]["gaps"])
        self.assertEqual(len(gaps["selected_gaps"]), 3)
        self.assertNotIn("evidence_id", payload["context"]["gaps"])
        self.assertNotIn("source_quote", preview.materialized_payload)
        self.assertNotIn("weighted_points", preview.materialized_payload)

        budget_after = self.node_four.node_three.node_two.budget_manager.snapshot(
            SINGLE_CASE_LIVE_LEDGER_ACCOUNT_ID
        )
        self.assertEqual(budget_after, budget_before)
        self.assertEqual(
            self.node_four.node_three.node_two.fixture.ledger.all(),
            audit_before,
        )
        recovered = self.node_four.node_three.node_two.runtime.executor.recover(
            run_id=preview.run_id,
            case_id=preview.case_id,
        )
        self.assertEqual(recovered.next_node_keys, ["questions_round_1"])

    def test_preflight_repeated_materialization_is_stable_except_token(self) -> None:
        first = self._prepare()
        second = self._prepare()

        self.assertNotEqual(first.confirmation_token, second.confirmation_token)
        self.assertNotEqual(
            first.confirmation_plan_sha256,
            second.confirmation_plan_sha256,
        )
        self.assertEqual(first.payload_sha256, second.payload_sha256)
        self.assertEqual(
            first.deterministic_selection_sha256,
            second.deterministic_selection_sha256,
        )
        self.assertEqual(first.materialized_payload, second.materialized_payload)

    def _prepare(self):  # type: ignore[no-untyped-def]
        return self.service.prepare(
            source_result=self.score_result,
            match_source_result=self.match_result,
            runtime=self.node_four.node_three.node_two.runtime,
        )


if __name__ == "__main__":
    unittest.main()

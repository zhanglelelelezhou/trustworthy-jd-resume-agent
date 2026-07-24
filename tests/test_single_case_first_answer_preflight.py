from __future__ import annotations

import unittest

from agent_service.errors import AgentServiceError
from agent_service.single_case_execution_bootstrap import (
    SINGLE_CASE_LIVE_LEDGER_ACCOUNT_ID,
)
from agent_service.single_case_first_answer_preflight import (
    SingleCaseFirstAnswerPreflightService,
)
from tests import test_single_case_questions_node_execution as node_five_module


class SingleCaseFirstAnswerPreflightTests(unittest.TestCase):
    def setUp(self) -> None:
        self.node_five = (
            node_five_module.SingleCaseQuestionsNodeExecutionTests(
                methodName=(
                    "test_one_call_finalizes_and_commits_only_node_five"
                )
            )
        )
        self.node_five.setUp()
        preview = self.node_five._prepare()
        self.source_result = self.node_five.service.run(
            self.node_five._request(preview)
        )
        node_two = self.node_five.node_four.node_three.node_two
        self.service = SingleCaseFirstAnswerPreflightService(
            consent_registry=node_two.consent_registry,
            budget_manager=node_two.budget_manager,
            budget_account_id=SINGLE_CASE_LIVE_LEDGER_ACCOUNT_ID,
            snapshot_resolver=lambda: node_two.fixture.snapshot,
            provider_binding_resolver=(
                lambda: node_two.bootstrap.provider_binding_sha256
            ),
        )

    def tearDown(self) -> None:
        self.node_five.tearDown()

    def test_preflight_binds_first_question_and_has_no_side_effects(self) -> None:
        call_count = len(self.node_five.provider_calls)
        before = self.node_five.node_four.node_three.node_two.budget_manager.snapshot(
            SINGLE_CASE_LIVE_LEDGER_ACCOUNT_ID
        )
        result = self._prepare()
        after = self.node_five.node_four.node_three.node_two.budget_manager.snapshot(
            SINGLE_CASE_LIVE_LEDGER_ACCOUNT_ID
        )

        self.assertEqual(result.passed_check_count, 32)
        self.assertEqual(result.node_key, "validate_round_1_answer_1")
        self.assertEqual(result.first_question_selection_rank, 1)
        self.assertEqual(result.first_question_skill, "Agent")
        self.assertTrue(result.synthetic_answer_not_user_claim)
        self.assertEqual(len(result.answer_statements), 2)
        self.assertEqual(
            result.synthetic_answer_text[
                result.answer_statements[0].start :
                result.answer_statements[0].end
            ],
            result.answer_statements[0].text,
        )
        self.assertIn('"answer_statements"', result.materialized_answer)
        self.assertEqual(result.materialized_conflicts, "[]")
        self.assertFalse(result.answer_event_persisted)
        self.assertFalse(result.answer_submission_endpoint_available)
        self.assertFalse(result.node_execution_endpoint_available)
        self.assertEqual(len(self.node_five.provider_calls), call_count)
        self.assertEqual(before, after)
        snapshot = self.node_five.runtime.executor.recover(
            run_id=result.run_id,
            case_id=result.case_id,
        )
        self.assertEqual(
            snapshot.next_node_keys,
            ["validate_round_1_answer_1"],
        )

    def test_tampered_question_hash_is_rejected(self) -> None:
        tampered = self.source_result.model_copy(
            update={"question_set_sha256": "f" * 64}
        )
        with self.assertRaises(AgentServiceError):
            self.service.prepare(
                source_result=tampered,
                score_source_result=self.node_five.score_result,
                match_source_result=self.node_five.match_result,
                runtime=self.node_five.runtime,
            )

    def _prepare(self):  # type: ignore[no-untyped-def]
        return self.service.prepare(
            source_result=self.source_result,
            score_source_result=self.node_five.score_result,
            match_source_result=self.node_five.match_result,
            runtime=self.node_five.runtime,
        )


if __name__ == "__main__":
    unittest.main()

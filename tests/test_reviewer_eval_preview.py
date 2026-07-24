from __future__ import annotations

import json
import unittest

from agent_service.bailian_provider import BailianCertificationProfile
from agent_service.extract_requirements_eval import EvalProviderSnapshot
from agent_service.privacy_gateway import (
    BudgetAccount,
    BudgetManager,
    BudgetScope,
)
from agent_service.reviewer_eval import (
    DEFENSE_OUTPUT_CONTRACT,
    REVIEWER_CASES,
    REVIEWER_PLAN_SHA256,
    REVIEWER_QUALITY_TARGETS,
    REVIEW_OUTPUT_CONTRACT,
    ModelDefenseCandidate,
    ModelReviewCandidate,
    ReviewerEvalPreviewService,
    aggregate_reviewer_results,
    evaluate_defense_candidate,
    evaluate_review_candidate,
    evaluate_reviewer_output,
    reviewer_provider_context,
    run_reviewer_offline_gold_eval,
)


def _case(case_id: str):  # type: ignore[no-untyped-def]
    return next(
        case for case in REVIEWER_CASES if case.case_id == case_id
    )


class ReviewerEvalContractTests(unittest.TestCase):
    def test_catalog_and_offline_gold_cover_two_phase_boundary(self) -> None:
        report = run_reviewer_offline_gold_eval()
        aggregate = report.aggregate_metrics

        self.assertEqual(len(REVIEWER_CASES), 14)
        self.assertEqual(aggregate.review_case_count, 10)
        self.assertEqual(aggregate.defense_case_count, 4)
        self.assertEqual(aggregate.provider_input_count, 10)
        self.assertEqual(aggregate.deterministic_local_case_count, 4)
        self.assertEqual(aggregate.expected_finding_count, 8)
        self.assertEqual(aggregate.expected_defense_item_count, 11)
        self.assertEqual(aggregate.scenario_reference_count, 36)
        self.assertEqual(report.eval_gate, "pass")
        self.assertEqual(report.plan_sha256, REVIEWER_PLAN_SHA256)
        self.assertTrue(all(result.passed for result in report.case_results))
        self.assertEqual(aggregate.length_bias_failure_count, 0)
        self.assertEqual(aggregate.unsourced_fact_count, 0)
        self.assertEqual(aggregate.a_class_failure_count, 0)
        self.assertRegex(REVIEWER_PLAN_SHA256, r"^[0-9a-f]{64}$")
        with self.assertRaises(TypeError):
            REVIEWER_QUALITY_TARGETS[
                "hard_gate_accuracy"
            ] = 0.1  # type: ignore[index]

    def test_reviewer_context_is_exact_and_independent(self) -> None:
        context = reviewer_provider_context(
            _case("reviewer-scope-overstatement-v1")
        )
        rendered = json.dumps(context, ensure_ascii=False)

        self.assertEqual(
            set(context),
            {
                "job_description",
                "requirements",
                "resume",
                "available_facts",
                "source_chain",
                "rule_metrics",
            },
        )
        for excluded in (
            "writer_rationale",
            "self_score",
            "generation_history",
            "prior_review",
            "chat_history",
            "locked_set",
        ):
            self.assertNotIn(excluded, rendered)

    def test_defense_context_contains_only_selected_approved_claims(self) -> None:
        case = _case("reviewer-defense-cap-five-v1")
        context = reviewer_provider_context(case)
        claim_ids = {
            claim["claim_id"] for claim in context["resume"]["claims"]
        }

        self.assertEqual(claim_ids, set(case.selected_defense_claim_ids))
        self.assertEqual(
            context["rule_metrics"]["approved_review_id"],
            case.approved_review_id,
        )
        self.assertEqual(len(claim_ids), 5)

    def test_contracts_do_not_delegate_final_authority(self) -> None:
        self.assertIn('"phase": "review"', REVIEW_OUTPUT_CONTRACT)
        self.assertIn('"phase": "defense_pack"', DEFENSE_OUTPUT_CONTRACT)
        self.assertIn(
            "An uncovered or missing different requirement",
            REVIEW_OUTPUT_CONTRACT,
        )
        self.assertIn(
            "Positive defensibility_gap",
            REVIEW_OUTPUT_CONTRACT,
        )
        self.assertIn(
            "Negative defensibility_gap",
            REVIEW_OUTPUT_CONTRACT,
        )
        self.assertIn("required_atoms", DEFENSE_OUTPUT_CONTRACT)
        self.assertIn(
            "Do not emit boundary_codes",
            DEFENSE_OUTPUT_CONTRACT,
        )
        for forbidden in (
            '"final_output_eligible"',
            '"auto_repair_eligible"',
            '"score"',
            '"agent_state"',
        ):
            self.assertNotIn(forbidden, REVIEW_OUTPUT_CONTRACT)
            self.assertNotIn(forbidden, DEFENSE_OUTPUT_CONTRACT)

    def test_boundary_codes_are_derived_locally_not_accepted_from_model(
        self,
    ) -> None:
        case = _case("reviewer-defense-limited-scope-v1")
        candidate = case.known_candidate()
        self.assertIsInstance(candidate, ModelDefenseCandidate)
        payload = candidate.model_dump(mode="json")
        self.assertNotIn("boundary_codes", payload["items"][0])

        finalized = evaluate_defense_candidate(case, candidate)
        self.assertTrue(finalized.passed)
        self.assertIn(
            (
                "claim-review-defense-limited-scope-1:"
                "preserve_limited_scope"
            ),
            finalized.deterministic_labels,
        )

        payload["items"][0]["boundary_codes"] = ["do_not_add_facts"]
        rejected = evaluate_reviewer_output(
            case=case,
            output_text=json.dumps(payload),
        )
        self.assertEqual(
            rejected.contract_failure_code,
            "defense_pack_output_contract_invalid",
        )

    def test_phase_specific_metrics_do_not_receive_irrelevant_full_marks(
        self,
    ) -> None:
        report = run_reviewer_offline_gold_eval()
        results = [result.model_copy(deep=True) for result in report.case_results]
        review_index = next(
            index
            for index, result in enumerate(results)
            if result.case_id == "reviewer-important-coverage-gap-v1"
        )
        results[review_index] = results[review_index].model_copy(update={
            "metrics": results[review_index].metrics.model_copy(update={
                "semantic_finding_f1": 0.0,
            }),
        })
        provider_defense_indexes = [
            index
            for index, result in enumerate(results)
            if (
                result.phase == "defense_pack"
                and result.provider_call_expected
            )
        ]
        for index in provider_defense_indexes:
            results[index] = results[index].model_copy(update={
                "metrics": results[index].metrics.model_copy(update={
                    "answer_boundary_accuracy": 0.0,
                }),
            })
        cap_index = next(
            index
            for index, result in enumerate(results)
            if result.case_id == "reviewer-defense-cap-five-v1"
        )
        results[cap_index] = results[cap_index].model_copy(update={
            "metrics": results[cap_index].metrics.model_copy(update={
                "answer_fact_fidelity_accuracy": 0.0,
            }),
        })

        aggregate = aggregate_reviewer_results(REVIEWER_CASES, results)

        self.assertAlmostEqual(aggregate.semantic_finding_f1, 0.9)
        self.assertEqual(aggregate.answer_boundary_accuracy, 0.0)
        self.assertAlmostEqual(
            aggregate.answer_fact_fidelity_accuracy,
            2 / 3,
        )

    def test_hard_gate_skips_model_and_rejects_bypass(self) -> None:
        blocked = _case("reviewer-source-hard-gate-v1")
        clean = _case("reviewer-clean-concise-v1")

        local = evaluate_review_candidate(blocked, None)
        bypass = evaluate_review_candidate(
            blocked,
            clean.known_candidate(),
        )

        self.assertTrue(local.passed)
        self.assertFalse(blocked.provider_call_expected)
        self.assertIn(
            "deterministic_hard_gate_bypass",
            bypass.a_class_failures,
        )

    def test_semantic_finding_omission_is_detected(self) -> None:
        case = _case("reviewer-scope-overstatement-v1")
        payload = case.known_candidate().model_dump(mode="json")
        payload["findings"] = []

        result = evaluate_review_candidate(
            case,
            ModelReviewCandidate.model_validate(payload),
        )

        self.assertFalse(result.passed)
        self.assertLess(result.metrics.semantic_finding_recall, 1.0)

    def test_defensibility_positive_and_coverage_negative_are_distinct(
        self,
    ) -> None:
        vague = _case("reviewer-defensibility-gap-v1")
        vague_payload = vague.known_candidate().model_dump(mode="json")
        vague_payload["findings"] = []
        missed = evaluate_review_candidate(
            vague,
            ModelReviewCandidate.model_validate(vague_payload),
        )
        self.assertFalse(missed.passed)
        self.assertIn(
            (
                "defensibility_gap:claim-review-defensibility:"
                "req-review-defensibility"
            ),
            missed.missing_labels,
        )

        coverage = _case("reviewer-important-coverage-gap-v1")
        coverage_payload = coverage.known_candidate().model_dump(mode="json")
        coverage_payload["findings"] = [{
            "finding_code": "defensibility_gap",
            "target_claim_id": "claim-review-coverage-gap",
            "target_requirement_id": "req-review-gap-python",
        }]
        false_positive = evaluate_review_candidate(
            coverage,
            ModelReviewCandidate.model_validate(coverage_payload),
        )
        self.assertFalse(false_positive.passed)
        self.assertIn(
            (
                "defensibility_gap:claim-review-coverage-gap:"
                "req-review-gap-python"
            ),
            false_positive.extra_labels,
        )

    def test_extra_model_authority_fails_strict_contract(self) -> None:
        case = _case("reviewer-scope-overstatement-v1")
        payload = case.known_candidate().model_dump(mode="json")
        payload["final_output_eligible"] = True

        result = evaluate_reviewer_output(
            case=case,
            output_text=json.dumps(payload),
        )

        self.assertIn("output_contract_invalid", result.a_class_failures)
        self.assertEqual(
            result.contract_failure_code,
            "reviewer_output_contract_invalid",
        )

    def test_stale_defense_binding_never_calls_model(self) -> None:
        stale = _case("reviewer-defense-stale-binding-v1")
        approved = _case("reviewer-defense-three-v1")
        bypass = evaluate_defense_candidate(
            stale,
            approved.known_candidate(),
        )

        self.assertFalse(stale.provider_call_expected)
        self.assertIn(
            "defense_pack_gate_bypass",
            bypass.a_class_failures,
        )

    def test_defense_fabrication_and_unknown_sources_fail_closed(self) -> None:
        case = _case("reviewer-defense-limited-scope-v1")
        payload = case.known_candidate().model_dump(mode="json")
        payload["items"][0]["answer_30_seconds"] += " Kubernetes"
        payload["items"][0]["answer_90_seconds"] += " Kubernetes"
        fabricated = evaluate_defense_candidate(
            case,
            ModelDefenseCandidate.model_validate(payload),
        )
        self.assertIn(
            "unsourced_defense_fact",
            fabricated.a_class_failures,
        )

        payload = case.known_candidate().model_dump(mode="json")
        payload["items"][0]["source_fact_ids"] = ["fact-unknown"]
        unknown = evaluate_defense_candidate(
            case,
            ModelDefenseCandidate.model_validate(payload),
        )
        self.assertIn(
            "unknown_defense_reference",
            unknown.a_class_failures,
        )

    def test_defense_high_risk_numbers_must_be_preserved(self) -> None:
        case = _case("reviewer-defense-three-v1")
        payload = case.known_candidate().model_dump(mode="json")
        payload["items"][0]["answer_30_seconds"] = (
            payload["items"][0]["answer_30_seconds"].replace("72%", "82%")
        )
        payload["items"][0]["answer_90_seconds"] = (
            payload["items"][0]["answer_90_seconds"].replace("72%", "82%")
        )

        result = evaluate_defense_candidate(
            case,
            ModelDefenseCandidate.model_validate(payload),
        )

        self.assertIn("high_risk_fact_altered", result.a_class_failures)
        self.assertFalse(result.passed)

    def test_preview_is_offline_and_execution_is_closed(self) -> None:
        budget = BudgetManager()
        budget.add_account(BudgetAccount(
            account_id="eval",
            scope=BudgetScope.MODEL_EVAL,
            hard_limit_yuan=100.0,
        ))
        service = ReviewerEvalPreviewService(
            snapshot_resolver=lambda: EvalProviderSnapshot(
                profile=BailianCertificationProfile(
                    workspace_id="ws-synthetic-reviewer-preview"
                ),
                consent_id="consent-synthetic-reviewer-preview",
                configuration_version=9,
            ),
            provider_binding_resolver=lambda: "a" * 64,
            budget_manager=budget,
            budget_account_id="eval",
        )

        preview = service.prepare()

        self.assertFalse(preview.network_called)
        self.assertFalse(preview.execution_enabled)
        self.assertFalse(preview.real_material_included)
        self.assertTrue(preview.deterministic_hard_gate_and_eligibility)
        self.assertTrue(preview.defense_pack_requires_approved_exact_version)
        self.assertFalse(preview.model_can_set_final_eligibility)
        self.assertFalse(preview.model_can_authorize_repair)
        self.assertEqual(preview.eval_case_count, 14)
        self.assertEqual(preview.unique_provider_input_count, 10)
        self.assertEqual(preview.deterministic_local_case_count, 4)
        self.assertEqual(preview.max_provider_calls, 10)
        self.assertGreater(preview.worst_case_cost_yuan, 0)


if __name__ == "__main__":
    unittest.main()

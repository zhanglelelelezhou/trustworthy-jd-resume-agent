from __future__ import annotations

import unittest
from dataclasses import FrozenInstanceError
from datetime import datetime, timezone

from agent_service.application import AgentCoordinator
from agent_service.domain import (
    CoverageScoreComponent,
    ResumeRuleMetrics,
    ReviewReport,
)
from agent_service.errors import AgentServiceError, GateViolation
from agent_service.gates import validate_resume_coverage_score_proposal
from agent_service.scoring import (
    DEFAULT_SCORE_POLICY_VERSION,
    calculate_resume_coverage_score,
    get_match_score_policy,
)
from tests.test_review_flow import confirm_reviewed, lock_and_generate, run_to_plan


def complete_metrics(**changes: object) -> ResumeRuleMetrics:
    values: dict[str, object] = {
        "draft_id": "draft-coverage-gold",
        "unique_claim_count": 2,
        "traceable_claim_ratio": 1.0,
        "high_risk_confirmation_ratio": 1.0,
        "core_requirement_coverage": 1.0,
        "high_weight_requirement_coverage": 1.0,
        "weighted_visibility": 1.0,
        "articulation_clear_ratio": 1.0,
        "evidence_density_per_100_chars": 1.0,
        "repeated_whitespace_count": 0,
        "duplicate_claim_count": 0,
    }
    values.update(changes)
    return ResumeRuleMetrics.model_validate(values)


def score_for(metrics: ResumeRuleMetrics):
    return calculate_resume_coverage_score(
        rule_metrics=metrics,
        draft_version=3,
        requirement_version=2,
        review_id="review-coverage-gold",
        policy_version=DEFAULT_SCORE_POLICY_VERSION,
    )


def report_for(metrics: ResumeRuleMetrics) -> ReviewReport:
    return ReviewReport(
        review_id="review-coverage-gold",
        review_attempt=1,
        draft_id=metrics.draft_id,
        draft_version=3,
        reviewer_policy_version="reviewer-policy-v1",
        reviewer_context_fingerprint="reviewer-context-gold",
        rule_metrics=metrics,
        findings=[],
        hard_gate_passed=True,
        final_output_eligible=True,
        created_at=datetime.now(timezone.utc),
    )


class ResumeCoverageScoreEvalTests(unittest.TestCase):
    def test_complete_gold_collapses_to_certain_100(self) -> None:
        result = score_for(complete_metrics())

        self.assertEqual(result.value, 100.0)
        self.assertEqual(result.evaluation_coverage, 1.0)
        self.assertEqual(result.uncertainty_lower, 100.0)
        self.assertEqual(result.uncertainty_upper, 100.0)
        self.assertTrue(result.single_value_allowed)
        self.assertEqual(result.warnings, [])
        self.assertEqual(
            {item.component for item in result.contributions},
            set(CoverageScoreComponent),
        )

    def test_four_components_follow_versioned_40_20_20_20_formula(self) -> None:
        result = score_for(complete_metrics(
            core_requirement_coverage=0.75,
            weighted_visibility=0.5,
            traceable_claim_ratio=0.8,
        ))
        points = {
            item.component: item.weighted_points
            for item in result.contributions
        }

        self.assertEqual(result.value, 76.0)
        self.assertEqual(points[CoverageScoreComponent.CORE_COVERAGE], 30.0)
        self.assertEqual(points[CoverageScoreComponent.WEIGHTED_VISIBILITY], 10.0)
        self.assertEqual(points[CoverageScoreComponent.SPECIFICITY_DENSITY], 20.0)
        self.assertEqual(
            points[CoverageScoreComponent.TRUTHFULNESS_TRACEABILITY],
            16.0,
        )

    def test_density_is_capped_and_duplicates_are_discounted(self) -> None:
        result = score_for(complete_metrics(
            unique_claim_count=1,
            duplicate_claim_count=1,
            evidence_density_per_100_chars=50.0,
        ))
        specificity = next(
            item for item in result.contributions
            if item.component == CoverageScoreComponent.SPECIFICITY_DENSITY
        )

        self.assertEqual(specificity.raw_value, 0.5)
        self.assertEqual(specificity.weighted_points, 10.0)
        self.assertEqual(result.value, 90.0)

    def test_confirmation_gap_cannot_be_hidden_by_traceability(self) -> None:
        result = score_for(complete_metrics(
            traceable_claim_ratio=1.0,
            high_risk_confirmation_ratio=0.25,
        ))
        truthfulness = next(
            item for item in result.contributions
            if item.component == CoverageScoreComponent.TRUTHFULNESS_TRACEABILITY
        )

        self.assertEqual(truthfulness.raw_value, 0.25)
        self.assertEqual(truthfulness.weighted_points, 5.0)

    def test_same_bound_inputs_reproduce_same_score_and_identifier(self) -> None:
        metrics = complete_metrics()

        first = score_for(metrics)
        second = score_for(metrics)

        self.assertEqual(first, second)
        self.assertEqual(first.metrics_sha256, second.metrics_sha256)
        self.assertEqual(first.coverage_score_id, second.coverage_score_id)

    def test_policy_parameters_are_immutable_and_sum_to_one(self) -> None:
        policy = get_match_score_policy(DEFAULT_SCORE_POLICY_VERSION)

        self.assertAlmostEqual(sum(policy.coverage_weights.values()), 1.0)
        self.assertEqual(policy.visibility_position_discounts, (1.0, 0.7, 0.4))
        with self.assertRaises(TypeError):
            policy.coverage_weights[CoverageScoreComponent.CORE_COVERAGE] = 0.5  # type: ignore[index]
        with self.assertRaises(FrozenInstanceError):
            policy.specificity_density_target_per_100_chars = 2.0  # type: ignore[misc]

    def test_exact_gate_rejects_score_or_binding_tampering(self) -> None:
        metrics = complete_metrics()
        report = report_for(metrics)
        result = score_for(metrics)

        validate_resume_coverage_score_proposal(
            result,
            report=report,
            requirement_version=2,
            expected_policy_version=DEFAULT_SCORE_POLICY_VERSION,
        )
        with self.assertRaises(GateViolation):
            validate_resume_coverage_score_proposal(
                result.model_copy(update={"value": 99.0}),
                report=report,
                requirement_version=2,
                expected_policy_version=DEFAULT_SCORE_POLICY_VERSION,
            )
        with self.assertRaises(GateViolation):
            validate_resume_coverage_score_proposal(
                result.model_copy(update={"review_id": "stale-review"}),
                report=report,
                requirement_version=2,
                expected_policy_version=DEFAULT_SCORE_POLICY_VERSION,
            )

    def test_full_flow_binds_coverage_score_to_review_and_approval(self) -> None:
        coordinator = AgentCoordinator()
        generated = lock_and_generate(coordinator, run_to_plan(coordinator))

        reviewed = coordinator.review_resume(generated.session_id)

        self.assertIsNotNone(reviewed.coverage_score)
        assert reviewed.coverage_score is not None
        report = reviewed.review_reports[-1]
        draft = AgentCoordinator._current_resume_draft(reviewed)
        self.assertEqual(reviewed.coverage_score.draft_id, draft.draft_id)
        self.assertEqual(reviewed.coverage_score.review_id, report.review_id)
        self.assertEqual(
            reviewed.trace[-2].tool,
            "calculate_match_score.optimized_coverage",
        )

        finalized = confirm_reviewed(coordinator, reviewed)

        assert finalized.approved_resume_version is not None
        assert finalized.final_output is not None
        self.assertEqual(
            finalized.approved_resume_version.coverage_score_id,
            reviewed.coverage_score.coverage_score_id,
        )
        self.assertEqual(
            finalized.final_output.coverage_score_id,
            reviewed.coverage_score.coverage_score_id,
        )

    def test_final_confirmation_fails_closed_without_bound_coverage_score(self) -> None:
        coordinator = AgentCoordinator()
        generated = lock_and_generate(coordinator, run_to_plan(coordinator))
        reviewed = coordinator.review_resume(generated.session_id)
        coordinator.repository.update_atomic(
            reviewed.session_id,
            lambda session: setattr(session, "coverage_score", None),
        )

        with self.assertRaises(AgentServiceError) as caught:
            confirm_reviewed(coordinator, reviewed)

        self.assertEqual(caught.exception.code, "final_confirmation_gate_failed")


if __name__ == "__main__":
    unittest.main()

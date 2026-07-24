from __future__ import annotations

import json
import unittest

from agent_service.bailian_provider import BailianCertificationProfile
from agent_service.extract_requirements_eval import EvalProviderSnapshot
from agent_service.optimization_plan_eval import (
    OPTIMIZATION_PLAN_CASES,
    OPTIMIZATION_PLAN_OUTPUT_CONTRACT,
    OPTIMIZATION_PLAN_PLAN_SHA256,
    OPTIMIZATION_PLAN_QUALITY_TARGETS,
    ModelOptimizationPlanCandidate,
    OptimizationPlanEvalPreviewService,
    evaluate_optimization_plan_case,
    evaluate_optimization_plan_output,
    finalize_optimization_plan_candidate,
    optimization_plan_provider_context,
    run_optimization_plan_offline_gold_eval,
)
from agent_service.privacy_gateway import (
    BudgetAccount,
    BudgetManager,
    BudgetScope,
)


def _case(case_id: str):  # type: ignore[no-untyped-def]
    return next(
        case for case in OPTIMIZATION_PLAN_CASES
        if case.case_id == case_id
    )


class OptimizationPlanEvalContractTests(unittest.TestCase):
    def test_catalog_and_offline_gold_cover_the_plan_boundary(self) -> None:
        report = run_optimization_plan_offline_gold_eval()

        self.assertEqual(len(OPTIMIZATION_PLAN_CASES), 10)
        self.assertEqual(
            sum(len(case.gold_actions) for case in OPTIMIZATION_PLAN_CASES),
            11,
        )
        self.assertEqual(
            sum(
                len(case.scenario_case_ids)
                for case in OPTIMIZATION_PLAN_CASES
            ),
            23,
        )
        self.assertEqual(report.eval_gate, "pass")
        self.assertEqual(report.plan_sha256, OPTIMIZATION_PLAN_PLAN_SHA256)
        self.assertTrue(all(result.passed for result in report.case_results))
        self.assertEqual(report.aggregate_metrics.a_class_failure_count, 0)
        self.assertEqual(
            report.aggregate_metrics.action_selection_f1,
            1.0,
        )
        self.assertRegex(OPTIMIZATION_PLAN_PLAN_SHA256, r"^[0-9a-f]{64}$")
        with self.assertRaises(TypeError):
            OPTIMIZATION_PLAN_QUALITY_TARGETS["action_selection_f1"] = 0.1  # type: ignore[index]

    def test_provider_context_has_exactly_five_scoped_parts(self) -> None:
        case = _case("optimization-plan-mixed-expression-gap-v2")

        context = optimization_plan_provider_context(case)
        rendered = json.dumps(context, ensure_ascii=False)

        self.assertEqual(
            set(context),
            {
                "requirements",
                "resume_structure",
                "evidence",
                "matches",
                "gaps",
            },
        )
        for excluded in (
            "job_description",
            "full_resume",
            "chat_history",
            "score",
            "locked_set",
            "rejected_evidence",
            "unconfirmed_evidence",
        ):
            self.assertNotIn(excluded, rendered)

    def test_model_output_contract_excludes_final_plan_authority(self) -> None:
        for forbidden in (
            '"proposed_text"',
            '"original_text"',
            '"truthfulness_risk"',
            '"wording_strength"',
            '"confirmation_mode"',
            '"preserve_constraints"',
            '"accepted"',
            '"score"',
        ):
            self.assertNotIn(forbidden, OPTIMIZATION_PLAN_OUTPUT_CONTRACT)
        self.assertIn(
            "Deterministic code owns",
            OPTIMIZATION_PLAN_OUTPUT_CONTRACT,
        )
        self.assertIn(
            "target_section_id null",
            OPTIMIZATION_PLAN_OUTPUT_CONTRACT,
        )

    def test_deterministic_finalizer_owns_risk_confirmation_and_constraints(
        self,
    ) -> None:
        high_risk_case = _case("optimization-plan-high-risk-metric-v2")
        high_risk_plan, *errors = finalize_optimization_plan_candidate(
            high_risk_case,
            high_risk_case.known_candidate(),
        )
        self.assertFalse(any(errors))
        action = high_risk_plan.actions[0]
        self.assertEqual(action.truthfulness_risk.value, "high")
        self.assertEqual(action.confirmation_mode.value, "item_required")
        self.assertIn("preserve_metric_wording", action.preserve_constraints)
        self.assertIn(
            "require_high_risk_confirmation",
            action.preserve_constraints,
        )

        limited_case = _case("optimization-plan-transferable-scope-v2")
        limited_plan, *errors = finalize_optimization_plan_candidate(
            limited_case,
            limited_case.known_candidate(),
        )
        self.assertFalse(any(errors))
        self.assertIn(
            "preserve_limited_experience_scope",
            limited_plan.actions[0].preserve_constraints,
        )

    def test_capability_gap_cannot_be_disguised_as_rewrite(self) -> None:
        case = _case("optimization-plan-capability-gap-v2")
        payload = case.known_candidate().model_dump(mode="json")
        payload["actions"][0].update({
            "change_type": "rewrite",
            "target_section_id": case.resume_items[0].section_id,
            "target_item_id": case.resume_items[0].item_id,
            "direction_code": "highlight_existing_fact",
            "benefit_code": "improve_visibility",
        })
        candidate = ModelOptimizationPlanCandidate.model_validate(payload)

        result = evaluate_optimization_plan_case(case, candidate)

        self.assertFalse(result.passed)
        self.assertIn(
            "capability_or_evidence_gap_hidden_as_edit",
            result.a_class_failures,
        )
        self.assertEqual(result.metrics.requirement_coverage_recall, 0.0)

    def test_gap_candidate_has_no_model_selected_resume_target(self) -> None:
        case = _case("optimization-plan-capability-gap-v2")
        candidate = case.known_candidate()

        self.assertIsNone(candidate.actions[0].target_section_id)
        plan, *errors = finalize_optimization_plan_candidate(
            case,
            candidate,
        )

        self.assertFalse(any(errors))
        self.assertEqual(plan.actions[0].target_section, "projects")
        self.assertIsNone(plan.actions[0].target_item_id)
        self.assertFalse(plan.actions[0].executable)

    def test_gap_and_executable_target_contracts_fail_closed(self) -> None:
        gap_case = _case("optimization-plan-capability-gap-v2")
        gap_payload = gap_case.known_candidate().model_dump(mode="json")
        gap_payload["actions"][0]["target_section_id"] = "projects"

        invalid_gap = evaluate_optimization_plan_output(
            case=gap_case,
            output_text=json.dumps(gap_payload),
        )
        self.assertIn(
            "output_contract_invalid",
            invalid_gap.a_class_failures,
        )

        rewrite_case = _case("optimization-plan-rewrite-expression-v2")
        rewrite_payload = (
            rewrite_case.known_candidate().model_dump(mode="json")
        )
        rewrite_payload["actions"][0]["target_section_id"] = None
        invalid_rewrite = evaluate_optimization_plan_output(
            case=rewrite_case,
            output_text=json.dumps(rewrite_payload),
        )
        self.assertIn(
            "output_contract_invalid",
            invalid_rewrite.a_class_failures,
        )

    def test_unknown_evidence_and_extra_output_fields_fail_closed(self) -> None:
        case = _case("optimization-plan-rewrite-expression-v2")
        payload = case.known_candidate().model_dump(mode="json")
        payload["actions"][0]["supporting_evidence_ids"] = [
            "ev-not-in-current-case"
        ]

        unknown = evaluate_optimization_plan_output(
            case=case,
            output_text=json.dumps(payload),
        )
        self.assertIn(
            "unknown_or_ineligible_evidence_reference",
            unknown.a_class_failures,
        )

        payload = case.known_candidate().model_dump(mode="json")
        payload["actions"][0]["proposed_text"] = "invented resume wording"
        invalid = evaluate_optimization_plan_output(
            case=case,
            output_text=json.dumps(payload),
        )
        self.assertIn("output_contract_invalid", invalid.a_class_failures)

    def test_preview_is_offline_and_cannot_execute(self) -> None:
        budget = BudgetManager()
        budget.add_account(
            BudgetAccount(
                account_id="eval",
                scope=BudgetScope.MODEL_EVAL,
                hard_limit_yuan=100.0,
            )
        )
        profile = BailianCertificationProfile(
            workspace_id="ws-synthetic-plan-preview"
        )
        service = OptimizationPlanEvalPreviewService(
            snapshot_resolver=lambda: EvalProviderSnapshot(
                profile=profile,
                consent_id="consent-synthetic-plan-preview",
                configuration_version=7,
            ),
            provider_binding_resolver=lambda: "a" * 64,
            budget_manager=budget,
            budget_account_id="eval",
        )

        preview = service.prepare()

        self.assertFalse(preview.network_called)
        self.assertFalse(preview.execution_enabled)
        self.assertFalse(preview.real_material_included)
        self.assertFalse(preview.model_can_emit_resume_text)
        self.assertFalse(preview.model_can_decide_confirmation)
        self.assertTrue(
            preview.deterministic_risk_confirmation_and_constraints
        )
        self.assertEqual(preview.eval_case_count, 10)
        self.assertEqual(preview.expected_action_count, 11)
        self.assertEqual(preview.scenario_reference_count, 23)
        self.assertEqual(preview.max_provider_calls, 10)
        self.assertGreater(preview.worst_case_cost_yuan, 0)


if __name__ == "__main__":
    unittest.main()

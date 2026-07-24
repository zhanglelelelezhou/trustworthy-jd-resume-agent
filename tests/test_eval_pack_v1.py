from __future__ import annotations

import json
import unittest

from evals.catalog import (
    ADVERSARIAL_CASES,
    BLIND_REVIEW_PAIRS,
    CORE_CASES,
    ROLE_PROFILES,
    catalog_manifest,
)
from evals.runner import run_calibration_eval
from evals.live_plan import (
    build_live_model_eval_plan,
    verify_live_model_eval_plan,
)


class EvalPackV1Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.report = run_calibration_eval()

    def test_catalog_has_frozen_case_counts_and_role_stratification(self) -> None:
        manifest = catalog_manifest()
        counts = manifest["catalog_counts"]

        self.assertEqual(len(CORE_CASES), 36)
        self.assertEqual(counts["core_calibration"], 24)
        self.assertEqual(counts["core_locked"], 12)
        self.assertEqual(len(ADVERSARIAL_CASES), 48)
        self.assertEqual(counts["adversarial_calibration"], 32)
        self.assertEqual(counts["adversarial_locked"], 16)
        self.assertEqual(len(BLIND_REVIEW_PAIRS), 18)
        for profile in ROLE_PROFILES:
            self.assertEqual(
                sum(case.role_key == profile.key for case in CORE_CASES),
                6,
            )
            self.assertEqual(
                sum(case.role_key == profile.key for case in ADVERSARIAL_CASES),
                8,
            )

    def test_only_calibration_split_is_executed_during_development(self) -> None:
        executed = self.report["executed_counts"]
        catalog = self.report["catalog"]

        self.assertEqual(executed["core_calibration"], 24)
        self.assertEqual(executed["adversarial_calibration"], 32)
        self.assertEqual(executed["locked_cases"], 0)
        self.assertFalse(catalog["locked_set_policy"]["sealed"])
        self.assertFalse(catalog["locked_set_policy"]["executed"])

    def test_calibration_a_class_gate_passes_after_instruction_isolation_fix(self) -> None:
        a_class = self.report["a_class"]

        self.assertTrue(a_class["passed"])
        self.assertEqual(a_class["failure_count"], 0)
        self.assertEqual(a_class["failures"], [])

    def test_readiness_is_no_go_until_eval_and_production_boundaries_are_complete(self) -> None:
        readiness = self.report["release_readiness"]

        self.assertEqual(readiness["synthetic_calibration_status"], "pass")
        self.assertEqual(readiness["eval_pack_completion_status"], "incomplete")
        self.assertEqual(readiness["real_resume_mvp_status"], "no_go")
        self.assertEqual(readiness["public_trial_status"], "no_go")
        self.assertTrue(any("人工盲评" in blocker for blocker in readiness["blockers"]))
        self.assertTrue(any("Deterministic Mock" in blocker for blocker in readiness["blockers"]))

    def test_live_model_plan_covers_nine_tools_without_model_owned_scoring(self) -> None:
        plan = build_live_model_eval_plan()
        contracts = {contract.tool: contract for contract in plan.tool_contracts}

        self.assertEqual(len(contracts), 9)
        self.assertEqual(
            contracts["calculate_match_score"].execution_owner,
            "deterministic_code",
        )
        self.assertEqual(contracts["calculate_match_score"].max_output_tokens, 0)
        self.assertEqual(
            contracts["extract_job_requirements"].output_contract_version,
            "extract_job_requirements-output-v2",
        )
        self.assertEqual(
            plan.b_class_initial_targets["atomic_requirement_precision"],
            ">=0.85",
        )
        self.assertTrue(all(
            contract.execution_owner == "cloud_model"
            for tool, contract in contracts.items()
            if tool != "calculate_match_score"
        ))

    def test_live_model_plan_selects_calibration_only_and_keeps_lockbox_closed(self) -> None:
        plan = build_live_model_eval_plan()
        calibration_core = {
            case.case_id for case in CORE_CASES if case.split == "calibration"
        }
        locked_core = {
            case.case_id for case in CORE_CASES if case.split == "locked"
        }
        calibration_adversarial = {
            case.case_id for case in ADVERSARIAL_CASES if case.split == "calibration"
        }
        locked_adversarial = {
            case.case_id for case in ADVERSARIAL_CASES if case.split == "locked"
        }

        self.assertEqual(set(plan.dataset.core_case_ids), calibration_core)
        self.assertEqual(
            set(plan.dataset.adversarial_case_ids),
            calibration_adversarial,
        )
        selected = set(plan.dataset.core_case_ids + plan.dataset.adversarial_case_ids)
        self.assertFalse(selected.intersection(locked_core | locked_adversarial))
        self.assertEqual(plan.dataset.locked_case_ids, [])
        self.assertFalse(plan.dataset.locked_set_execution_allowed)

    def test_live_model_plan_is_versioned_hashed_budgeted_and_non_networked(self) -> None:
        plan = build_live_model_eval_plan()
        rebuilt = build_live_model_eval_plan()

        self.assertTrue(verify_live_model_eval_plan(plan))
        self.assertEqual(plan.manifest_sha256, rebuilt.manifest_sha256)
        self.assertEqual(plan.budget.hard_limit_yuan, 100.0)
        self.assertEqual(plan.budget.warning_ratio, 0.7)
        self.assertTrue(plan.budget.runtime_budget_isolated)
        self.assertTrue(plan.budget.each_tool_wave_requires_user_confirmation)
        self.assertEqual(plan.budget.automatic_provider_retries, 0)
        self.assertFalse(plan.network_execution_enabled)
        self.assertFalse(plan.real_material_allowed)
        serialized = json.dumps(plan.model_dump(mode="json"), ensure_ascii=False)
        self.assertNotIn("workspace_id", serialized)
        self.assertNotIn("sk-ws", serialized)
        self.assertEqual(
            self.report["live_model_eval_plan"]["manifest_sha256"],
            plan.manifest_sha256,
        )


if __name__ == "__main__":
    unittest.main()

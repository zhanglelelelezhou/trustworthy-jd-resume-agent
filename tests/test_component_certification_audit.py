from __future__ import annotations

import hashlib
import json
import unittest
from dataclasses import dataclass

from agent_service.component_certification import (
    MODEL_TOOL_CERTIFICATION_SPECS,
    build_component_certification_audit,
)


MODEL_SNAPSHOT = "qwen-plus-2025-04-28"
PROVIDER_BINDING = "b" * 64


@dataclass
class FakeEvalResult:
    tool: str
    status: str = "completed"
    eval_gate: str = "pass"
    wave_version: str = "synthetic-wave-v1"
    model_snapshot: str = MODEL_SNAPSHOT
    a_class_failure_count: int = 0

    @property
    def plan_sha256(self) -> str:
        return hashlib.sha256(self.tool.encode("utf-8")).hexdigest()


def passing_results() -> dict[str, FakeEvalResult]:
    return {
        spec.tool: FakeEvalResult(
            tool=spec.tool,
            wave_version=f"{spec.tool}-eval-v1",
        )
        for spec in MODEL_TOOL_CERTIFICATION_SPECS
    }


def build_audit(
    results: dict[str, FakeEvalResult | None],
    *,
    persistent: bool = True,
    integrity: bool = True,
):
    return build_component_certification_audit(
        current_model_snapshot=MODEL_SNAPSHOT,
        provider_binding_sha256=PROVIDER_BINDING,
        eval_ledger_persistent=persistent,
        eval_ledger_integrity_verified=integrity,
        model_results=results,
    )


class ComponentCertificationAuditTests(unittest.TestCase):
    def test_all_nine_tools_are_required_for_component_pass(self) -> None:
        audit = build_audit(passing_results())

        self.assertEqual(audit.component_gate, "pass")
        self.assertEqual(audit.certified_tool_count, 9)
        self.assertEqual(
            [record.order for record in audit.tool_certifications],
            list(range(1, 10)),
        )
        self.assertEqual(
            [record.tool for record in audit.tool_certifications],
            [
                "extract_job_requirements",
                "extract_resume_evidence",
                "match_requirements_to_evidence",
                "calculate_match_score",
                "generate_clarification_questions",
                "validate_user_evidence",
                "generate_resume_optimization_plan",
                "generate_targeted_resume",
                "review_resume_and_generate_defense_pack",
            ],
        )
        self.assertEqual(audit.component_blockers, [])
        self.assertEqual(audit.business_runtime_gate, "no_go")
        self.assertEqual(audit.real_material_gate, "no_go")
        self.assertFalse(audit.network_called)
        self.assertEqual(audit.actual_cost_yuan, 0)

    def test_last_tool_pass_cannot_hide_an_earlier_missing_result(self) -> None:
        results = passing_results()
        results["extract_resume_evidence"] = None

        audit = build_audit(results)

        self.assertEqual(audit.component_gate, "no_go")
        self.assertEqual(audit.certified_tool_count, 8)
        self.assertIn(
            "extract_resume_evidence:current_bound_result_missing",
            audit.component_blockers,
        )
        reviewer = audit.tool_certifications[-1]
        self.assertEqual(reviewer.certification_status, "passed")
        self.assertIn(
            "nine_tool_component_certification_incomplete",
            audit.system_blockers,
        )

    def test_model_a_class_and_ledger_mismatches_fail_closed(self) -> None:
        model_results = passing_results()
        model_results["extract_job_requirements"].model_snapshot = "other-model"
        model_audit = build_audit(model_results)
        self.assertEqual(
            model_audit.tool_certifications[0].certification_status,
            "model_mismatch",
        )

        a_class_results = passing_results()
        a_class_results[
            "review_resume_and_generate_defense_pack"
        ].a_class_failure_count = 1
        a_class_audit = build_audit(a_class_results)
        self.assertEqual(
            a_class_audit.tool_certifications[-1].certification_status,
            "a_class_failure",
        )

        ledger_audit = build_audit(
            passing_results(),
            persistent=False,
            integrity=False,
        )
        self.assertEqual(ledger_audit.component_gate, "no_go")
        self.assertEqual(ledger_audit.certified_tool_count, 1)
        self.assertTrue(
            all(
                record.certification_status == "ledger_untrusted"
                for record in ledger_audit.tool_certifications
                if record.execution_owner == "cloud_model"
            )
        )

    def test_manifest_is_stable_and_contains_no_material_or_prompt(self) -> None:
        first = build_audit(passing_results())
        second = build_audit(passing_results())

        self.assertEqual(first.manifest_sha256, second.manifest_sha256)
        serialized = json.dumps(first.model_dump(mode="json"), ensure_ascii=False)
        for forbidden in (
            "job_description",
            "resume_text",
            "api_key",
            "workspace_id",
            "raw_response",
        ):
            self.assertNotIn(forbidden, serialized)
        self.assertIn(
            "synthetic_six_step_live_model_eval_not_completed",
            first.system_blockers,
        )
        self.assertIn("locked_eval_set_not_executed", first.system_blockers)
        self.assertIn("human_blind_review_not_completed", first.system_blockers)


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import hashlib
import unittest
from dataclasses import dataclass

from agent_service.bailian_provider import (
    BAILIAN_MODEL_SNAPSHOT,
    BailianCertificationProfile,
)
from agent_service.component_certification import (
    MODEL_TOOL_CERTIFICATION_SPECS,
    build_component_certification_audit,
)
from agent_service.errors import AgentServiceError
from agent_service.extract_requirements_eval import EvalProviderSnapshot
from agent_service.six_step_eval import (
    build_synthetic_six_step_eval_contract_preview,
)
from evals.six_step_plan import (
    NINE_BUSINESS_STAGES,
    NINE_TOOLS,
    TRANSITION_PROBE_IDS,
    build_synthetic_six_step_end_to_end_plan,
    verify_synthetic_six_step_end_to_end_plan,
)


PROVIDER_BINDING = "b" * 64


@dataclass
class FakeEvalResult:
    tool: str
    status: str = "completed"
    eval_gate: str = "pass"
    wave_version: str = "synthetic-wave-v1"
    model_snapshot: str = BAILIAN_MODEL_SNAPSHOT
    a_class_failure_count: int = 0

    @property
    def plan_sha256(self) -> str:
        return hashlib.sha256(self.tool.encode("utf-8")).hexdigest()


def _audit(*, missing_tool: str | None = None):  # type: ignore[no-untyped-def]
    results = {
        spec.tool: (
            None
            if spec.tool == missing_tool
            else FakeEvalResult(tool=spec.tool)
        )
        for spec in MODEL_TOOL_CERTIFICATION_SPECS
    }
    return build_component_certification_audit(
        current_model_snapshot=BAILIAN_MODEL_SNAPSHOT,
        provider_binding_sha256=PROVIDER_BINDING,
        eval_ledger_persistent=True,
        eval_ledger_integrity_verified=True,
        model_results=results,
    )


class SixStepEvalContractTests(unittest.TestCase):
    def test_plan_covers_calibration_flow_without_locked_or_real_material(self) -> None:
        audit = _audit()
        plan = build_synthetic_six_step_end_to_end_plan(
            component_manifest_sha256=audit.manifest_sha256,
            provider_binding_sha256=PROVIDER_BINDING,
        )

        self.assertTrue(verify_synthetic_six_step_end_to_end_plan(plan))
        self.assertEqual(len(plan.dataset.case_ids), 24)
        self.assertEqual(plan.dataset.locked_case_ids, [])
        self.assertFalse(plan.locked_set_execution_allowed)
        self.assertFalse(plan.real_material_allowed)
        self.assertFalse(plan.network_execution_enabled)
        self.assertFalse(plan.execution_enabled)
        self.assertEqual(
            {tool for step in plan.steps for tool in step.tools},
            set(NINE_TOOLS),
        )
        self.assertEqual(
            {stage for step in plan.steps for stage in step.business_stages},
            set(NINE_BUSINESS_STAGES),
        )
        self.assertEqual(plan.transition_probe_ids, list(TRANSITION_PROBE_IDS))
        self.assertEqual(plan.call_policy.maximum_model_calls_per_case, 19)
        self.assertEqual(plan.call_policy.maximum_wave_model_calls, 456)

    def test_plan_hash_binds_component_and_provider_versions(self) -> None:
        audit = _audit()
        first = build_synthetic_six_step_end_to_end_plan(
            component_manifest_sha256=audit.manifest_sha256,
            provider_binding_sha256=PROVIDER_BINDING,
        )
        same = build_synthetic_six_step_end_to_end_plan(
            component_manifest_sha256=audit.manifest_sha256,
            provider_binding_sha256=PROVIDER_BINDING,
        )
        other_provider = build_synthetic_six_step_end_to_end_plan(
            component_manifest_sha256=audit.manifest_sha256,
            provider_binding_sha256="c" * 64,
        )

        self.assertEqual(first.manifest_sha256, same.manifest_sha256)
        self.assertNotEqual(first.manifest_sha256, other_provider.manifest_sha256)

    def test_preview_is_offline_and_requires_exact_component_binding(self) -> None:
        audit = _audit()
        snapshot = EvalProviderSnapshot(
            profile=BailianCertificationProfile(
                workspace_id="llm-synthetic-workspace"
            ),
            consent_id="consent-synthetic-eval",
            configuration_version=1,
        )
        preview = build_synthetic_six_step_eval_contract_preview(
            component_certification=audit,
            provider_snapshot=snapshot,
            provider_binding_sha256=PROVIDER_BINDING,
            eval_budget_spent_yuan=1.5,
            eval_budget_remaining_yuan=98.5,
        )

        self.assertEqual(preview.component_gate, "pass")
        self.assertEqual(preview.certified_tool_count, 9)
        self.assertFalse(preview.network_called)
        self.assertFalse(preview.execution_enabled)
        self.assertFalse(preview.real_material_included)
        self.assertFalse(preview.cross_case_context_allowed)
        self.assertFalse(preview.model_can_commit_agent_state)
        self.assertTrue(preview.deterministic_gates_commit_outputs)

        with self.assertRaises(AgentServiceError) as mismatch:
            build_synthetic_six_step_eval_contract_preview(
                component_certification=audit,
                provider_snapshot=snapshot,
                provider_binding_sha256="c" * 64,
                eval_budget_spent_yuan=1.5,
                eval_budget_remaining_yuan=98.5,
            )
        self.assertEqual(
            mismatch.exception.code,
            "component_provider_binding_changed",
        )

    def test_incomplete_component_certification_fails_closed(self) -> None:
        snapshot = EvalProviderSnapshot(
            profile=BailianCertificationProfile(
                workspace_id="llm-synthetic-workspace"
            ),
            consent_id="consent-synthetic-eval",
            configuration_version=1,
        )
        with self.assertRaises(AgentServiceError) as raised:
            build_synthetic_six_step_eval_contract_preview(
                component_certification=_audit(
                    missing_tool="extract_resume_evidence"
                ),
                provider_snapshot=snapshot,
                provider_binding_sha256=PROVIDER_BINDING,
                eval_budget_spent_yuan=0,
                eval_budget_remaining_yuan=100,
            )
        self.assertEqual(
            raised.exception.code,
            "nine_tool_component_certification_incomplete",
        )


if __name__ == "__main__":
    unittest.main()

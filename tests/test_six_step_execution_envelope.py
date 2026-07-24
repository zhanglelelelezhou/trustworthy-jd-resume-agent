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
from agent_service.clarification_questions_eval import (
    CLARIFICATION_QUESTIONS_MAX_OUTPUT_TOKENS,
)
from agent_service.errors import AgentServiceError
from agent_service.extract_requirements_eval import EvalProviderSnapshot
from agent_service.match_requirements_eval import (
    MATCH_REQUIREMENTS_MAX_OUTPUT_TOKENS,
)
from agent_service.optimization_plan_eval import (
    OPTIMIZATION_PLAN_MAX_OUTPUT_TOKENS,
)
from agent_service.privacy_gateway import BudgetAccount, BudgetScope
from agent_service.resume_evidence_eval import (
    RESUME_EVIDENCE_MAX_OUTPUT_TOKENS,
)
from agent_service.recovery_drill import (
    run_synthetic_six_step_recovery_drill,
)
from agent_service.reviewer_eval import REVIEWER_MAX_OUTPUT_TOKENS
from agent_service.six_step_execution import (
    build_synthetic_six_step_execution_envelope_preview,
)
from agent_service.single_case_executor import (
    run_synthetic_single_case_executor_drill,
)
from agent_service.execution_control import (
    run_synthetic_node_execution_control_drill,
)
from agent_service.targeted_resume_eval import (
    TARGETED_RESUME_MAX_OUTPUT_TOKENS,
)
from agent_service.user_evidence_eval import (
    USER_EVIDENCE_MAX_OUTPUT_TOKENS,
)
from evals.six_step_execution import (
    MODEL_OUTPUT_LIMITS,
    build_synthetic_six_step_execution_envelope,
    verify_synthetic_six_step_execution_envelope,
)
from evals.six_step_plan import build_synthetic_six_step_end_to_end_plan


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
            None if spec.tool == missing_tool else FakeEvalResult(spec.tool)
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


def _snapshot() -> EvalProviderSnapshot:
    return EvalProviderSnapshot(
        profile=BailianCertificationProfile(
            workspace_id="llm-synthetic-workspace"
        ),
        consent_id="consent-synthetic-eval",
        configuration_version=1,
    )


def _budget(limit: float = 100.0) -> BudgetAccount:
    return BudgetAccount(
        account_id="synthetic-six-step",
        scope=BudgetScope.MODEL_EVAL,
        hard_limit_yuan=limit,
    )


class SixStepExecutionEnvelopeTests(unittest.TestCase):
    def _plan(self):  # type: ignore[no-untyped-def]
        audit = _audit()
        return build_synthetic_six_step_end_to_end_plan(
            component_manifest_sha256=audit.manifest_sha256,
            provider_binding_sha256=PROVIDER_BINDING,
        )

    def test_envelope_freezes_shard_graph_limits_and_cost_ceiling(self) -> None:
        envelope = build_synthetic_six_step_execution_envelope(
            plan=self._plan(),
            selected_role_key="agent_application",
            price_version="bailian-qwen-plus-price-2026-07-16",
            input_price_yuan_per_1k_tokens=0.002,
            output_price_yuan_per_1k_tokens=0.008,
            gateway_request_overhead_tokens=128,
        )

        self.assertTrue(verify_synthetic_six_step_execution_envelope(envelope))
        self.assertEqual(len(envelope.graph_nodes), 22)
        self.assertEqual(envelope.model_node_count_per_case, 19)
        self.assertEqual(envelope.deterministic_node_count_per_case, 3)
        self.assertEqual(envelope.maximum_budgeted_input_tokens_per_case, 172_032)
        self.assertEqual(envelope.maximum_output_tokens_per_case, 45_056)
        self.assertEqual(envelope.selected_shard.role_key, "agent_application")
        self.assertEqual(len(envelope.selected_shard.case_ids), 4)
        self.assertEqual(envelope.maximum_model_calls_selected_shard, 76)
        self.assertEqual(envelope.selected_shard_worst_case_cost_yuan, 2.818048)
        self.assertEqual(envelope.full_calibration_worst_case_cost_yuan, 16.908288)
        self.assertFalse(envelope.budget_reservation_created)
        self.assertFalse(envelope.network_execution_enabled)
        self.assertFalse(envelope.execution_enabled)

        graph = {node.node_key: node for node in envelope.graph_nodes}
        self.assertEqual(graph["match_after_round_1"].dependency_mode, "all_executed")
        self.assertEqual(graph["match_after_round_2"].dependency_mode, "all_executed")
        self.assertEqual(graph["optimization_plan"].dependency_mode, "any")
        self.assertEqual(graph["defense_pack"].dependency_mode, "any")
        self.assertTrue(
            envelope.recovery_contract.encrypted_state_artifact_required_for_resume
        )
        self.assertFalse(envelope.confirmation_contract.one_time_token_issued)

    def test_hash_changes_when_provider_price_changes(self) -> None:
        common = {
            "plan": self._plan(),
            "selected_role_key": "agent_application",
            "price_version": "price-v1",
            "output_price_yuan_per_1k_tokens": 0.008,
            "gateway_request_overhead_tokens": 128,
        }
        first = build_synthetic_six_step_execution_envelope(
            **common,
            input_price_yuan_per_1k_tokens=0.002,
        )
        changed = build_synthetic_six_step_execution_envelope(
            **common,
            input_price_yuan_per_1k_tokens=0.003,
        )
        self.assertNotEqual(first.manifest_sha256, changed.manifest_sha256)

    def test_output_limits_match_current_certified_tool_contracts(self) -> None:
        certified_limits = {
            "extract_job_requirements": 2_048,
            "extract_resume_evidence": RESUME_EVIDENCE_MAX_OUTPUT_TOKENS,
            "match_requirements_to_evidence": MATCH_REQUIREMENTS_MAX_OUTPUT_TOKENS,
            "generate_clarification_questions": CLARIFICATION_QUESTIONS_MAX_OUTPUT_TOKENS,
            "validate_user_evidence": USER_EVIDENCE_MAX_OUTPUT_TOKENS,
            "generate_resume_optimization_plan": OPTIMIZATION_PLAN_MAX_OUTPUT_TOKENS,
            "generate_targeted_resume": TARGETED_RESUME_MAX_OUTPUT_TOKENS,
            "review_resume_and_generate_defense_pack": REVIEWER_MAX_OUTPUT_TOKENS,
        }
        self.assertEqual(certified_limits, MODEL_OUTPUT_LIMITS)

    def test_preview_is_offline_read_only_and_budget_sufficient(self) -> None:
        preview = build_synthetic_six_step_execution_envelope_preview(
            component_certification=_audit(),
            provider_snapshot=_snapshot(),
            provider_binding_sha256=PROVIDER_BINDING,
            budget=_budget(),
            eval_ledger_persistent=True,
            eval_ledger_integrity_verified=True,
        )
        self.assertTrue(preview.selected_shard_fits_remaining_budget)
        self.assertTrue(preview.eval_ledger_persistent)
        self.assertFalse(preview.preview_created_budget_reservation)
        self.assertFalse(preview.network_called)
        self.assertFalse(preview.execution_enabled)
        self.assertEqual(preview.eval_budget_preexisting_reserved_yuan, 0)

    def test_preview_fails_closed_for_ledger_budget_component_and_binding(self) -> None:
        common = {
            "component_certification": _audit(),
            "provider_snapshot": _snapshot(),
            "provider_binding_sha256": PROVIDER_BINDING,
            "budget": _budget(),
            "eval_ledger_persistent": True,
            "eval_ledger_integrity_verified": True,
        }
        cases = [
            ({"eval_ledger_persistent": False}, "eval_ledger_not_recoverable"),
            ({"budget": _budget(1.0)}, "model_budget_exceeded"),
            ({"component_certification": _audit(missing_tool="extract_resume_evidence")}, "nine_tool_component_certification_incomplete"),
            ({"provider_binding_sha256": "c" * 64}, "component_provider_binding_changed"),
        ]
        for updates, expected_code in cases:
            with self.subTest(expected_code=expected_code):
                arguments = {**common, **updates}
                with self.assertRaises(AgentServiceError) as raised:
                    build_synthetic_six_step_execution_envelope_preview(**arguments)
                self.assertEqual(raised.exception.code, expected_code)

    def test_local_recovery_drill_uses_isolated_encrypted_state_only(self) -> None:
        preview = build_synthetic_six_step_execution_envelope_preview(
            component_certification=_audit(),
            provider_snapshot=_snapshot(),
            provider_binding_sha256=PROVIDER_BINDING,
            budget=_budget(),
            eval_ledger_persistent=True,
            eval_ledger_integrity_verified=True,
        )
        result = run_synthetic_six_step_recovery_drill(preview)

        self.assertEqual(result.passed_check_count, 10)
        self.assertTrue(result.encrypted_round_trip_verified)
        self.assertTrue(result.plaintext_absent_from_artifact_and_ledger_storage)
        self.assertTrue(result.ledger_contains_hash_receipt_only)
        self.assertTrue(result.completed_node_recall_blocked)
        self.assertTrue(result.next_node_allowed)
        self.assertTrue(result.isolated_resources_deleted)
        self.assertFalse(result.production_eval_ledger_changed)
        self.assertFalse(result.network_called)
        self.assertFalse(result.model_called)
        self.assertEqual(result.actual_cost_yuan, 0)

    def test_single_case_executor_advances_pauses_and_recovers_offline(self) -> None:
        preview = build_synthetic_six_step_execution_envelope_preview(
            component_certification=_audit(),
            provider_snapshot=_snapshot(),
            provider_binding_sha256=PROVIDER_BINDING,
            budget=_budget(),
            eval_ledger_persistent=True,
            eval_ledger_integrity_verified=True,
        )
        result = run_synthetic_single_case_executor_drill(preview)

        self.assertEqual(result.passed_check_count, 17)
        self.assertEqual(result.completed_node_count, 12)
        self.assertEqual(result.skipped_node_count, 10)
        self.assertTrue(result.one_node_per_command_verified)
        self.assertTrue(result.process_restart_recovery_verified)
        self.assertTrue(result.recovery_performed_no_node_call)
        self.assertTrue(result.failure_preserved_last_checkpoint)
        self.assertTrue(result.failure_triggered_no_automatic_retry)
        self.assertTrue(result.completed_nodes_not_recalled)
        self.assertTrue(result.skipped_nodes_not_invoked)
        self.assertFalse(result.network_called)
        self.assertFalse(result.model_called)
        self.assertEqual(result.actual_cost_yuan, 0)

    def test_node_execution_control_blocks_replay_concurrency_and_unknown_retry(
        self,
    ) -> None:
        preview = build_synthetic_six_step_execution_envelope_preview(
            component_certification=_audit(),
            provider_snapshot=_snapshot(),
            provider_binding_sha256=PROVIDER_BINDING,
            budget=_budget(),
            eval_ledger_persistent=True,
            eval_ledger_integrity_verified=True,
        )
        result = run_synthetic_node_execution_control_drill(preview)

        self.assertEqual(result.passed_check_count, 22)
        self.assertEqual(result.successful_intent_claim_count, 1)
        self.assertEqual(result.rejected_duplicate_claim_count, 1)
        self.assertEqual(result.automatic_retry_count, 0)
        self.assertTrue(result.execution_token_single_use_verified)
        self.assertTrue(result.intent_recorded_before_dispatch)
        self.assertTrue(result.uncertain_result_blocked_retry)
        self.assertTrue(result.provider_no_send_evidence_verified)
        self.assertTrue(result.evidence_backed_retry_used_fresh_token_and_intent)
        self.assertFalse(result.network_called)
        self.assertFalse(result.model_called)
        self.assertEqual(result.actual_cost_yuan, 0)


if __name__ == "__main__":
    unittest.main()

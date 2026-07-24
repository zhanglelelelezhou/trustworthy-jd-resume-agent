from __future__ import annotations

import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from agent_service.bailian_provider import BAILIAN_PROVIDER_ID
from agent_service.credential_store import CredentialVault, InMemoryCredentialStore
from agent_service.errors import AgentServiceError
from agent_service.extract_requirements_eval import (
    extract_requirements_case_for_scenario,
)
from agent_service.eval_ledger import EvalLedgerSettings, SqliteEvalLedger
from agent_service.eval_state_artifact import (
    EncryptedEvalStateArtifactStore,
    EvalStateArtifactBinding,
    EvalStateArtifactSettings,
    SyntheticEvalNodeState,
    SyntheticStateObject,
)
from agent_service.privacy_gateway import PrivacyDataClass, ProviderConsentRecord
from agent_service.single_case_execution_bootstrap import (
    SINGLE_CASE_LIVE_LEDGER_ACCOUNT_ID,
    SINGLE_CASE_LIVE_LEDGER_TOOL,
    SINGLE_CASE_LIVE_WAVE_VERSION,
    build_single_case_execution_bootstrap_preview,
)
from agent_service.single_case_executor import SyntheticSingleCaseExecutor
from agent_service.single_case_six_step_preflight import (
    SELECTED_CASE_ID,
    build_single_case_six_step_live_preflight,
)
from agent_service.single_node_canary import build_single_node_canary_preview
from agent_service.single_node_canary_execution import (
    SINGLE_NODE_CANARY_EXECUTION_RUN_ID,
    SingleNodeCanaryRunResult,
)
from agent_service.six_step_execution import (
    build_synthetic_six_step_execution_envelope_preview,
)
from tests.test_six_step_execution_envelope import (
    PROVIDER_BINDING,
    _audit,
    _budget,
    _snapshot,
)


class SingleCaseExecutionBootstrapTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory()
        root = Path(self.tempdir.name)
        self.vault = CredentialVault(InMemoryCredentialStore())
        self.ledger = SqliteEvalLedger(
            settings=EvalLedgerSettings(database_path=root / "eval.sqlite3"),
            budget_account_id=SINGLE_CASE_LIVE_LEDGER_ACCOUNT_ID,
        )
        self.artifacts = EncryptedEvalStateArtifactStore(
            settings=EvalStateArtifactSettings(
                database_path=root / "artifacts.sqlite3"
            ),
            vault=self.vault,
        )
        self.snapshot = _snapshot()
        self.budget = _budget()
        self.execution = build_synthetic_six_step_execution_envelope_preview(
            component_certification=_audit(),
            provider_snapshot=self.snapshot,
            provider_binding_sha256=PROVIDER_BINDING,
            budget=self.budget,
            eval_ledger_persistent=True,
            eval_ledger_integrity_verified=True,
        )
        self.consent = ProviderConsentRecord(
            consent_id=self.snapshot.consent_id,
            provider_id=BAILIAN_PROVIDER_ID,
            endpoint=self.snapshot.profile.endpoint,
            purposes=["model_eval_runner"],
            allowed_data_classes=[
                PrivacyDataClass.JOB_SENSITIVE,
                PrivacyDataClass.DERIVED_METADATA,
            ],
            retention_rule="synthetic-only-test",
            privacy_policy_version=self.snapshot.profile.privacy_policy_version,
            granted_at=datetime(2026, 7, 21, tzinfo=timezone.utc),
        )
        first = build_single_node_canary_preview(
            execution_preview=self.execution,
            provider_snapshot=self.snapshot,
            consent=self.consent,
            budget=self.budget,
        )
        self.source_tool_case_id = first.synthetic_case_id
        requirement_case = extract_requirements_case_for_scenario(
            SELECTED_CASE_ID
        )
        accepted_requirements_output = json.dumps(
            {
                "requirements": [
                    {
                        "normalized_skill": skill,
                        "source_quote": skill,
                        "importance": 5,
                        "is_mandatory": True,
                        "requirement_type": "core",
                        "reason": f"岗位明确要求 {skill}。",
                        "expected_evidence": [f"一种可核验的 {skill} 使用证据。"],
                    }
                    for skill in requirement_case.gold_skills
                ],
                "warnings": [],
            },
            ensure_ascii=False,
            separators=(",", ":"),
        )
        self.receipt = self.artifacts.save_checkpoint(
            binding=EvalStateArtifactBinding(
                artifact_id="12345678-1234-5678-1234-567812345678",
                run_id=SINGLE_NODE_CANARY_EXECUTION_RUN_ID,
                shard_id=self.execution.envelope.selected_shard.shard_id,
                case_id=self.source_tool_case_id,
                node_key="extract_requirements",
                node_order=1,
                plan_sha256=self.execution.envelope.plan_sha256,
                execution_envelope_sha256=self.execution.envelope.manifest_sha256,
                component_manifest_sha256=(
                    self.execution.envelope.component_manifest_sha256
                ),
                provider_binding_sha256=PROVIDER_BINDING,
            ),
            state=SyntheticEvalNodeState(
                case_id=self.source_tool_case_id,
                completed_node_keys=["extract_requirements"],
                next_node_keys=["extract_evidence"],
                state_objects=[
                    SyntheticStateObject(
                        object_id="canary-output:test",
                        object_type="staged_single_node_provider_output",
                        synthetic_value=accepted_requirements_output,
                    )
                ],
                cumulative_input_tokens=403,
                cumulative_output_tokens=362,
                cumulative_actual_cost_yuan=0.003702,
            ),
        )
        self.canary = SingleNodeCanaryRunResult(
            status="completed",
            eval_gate="pass",
            completed_at=datetime.now(timezone.utc),
            intent_id="a" * 64,
            transaction_id="b" * 64,
            execution_plan_sha256="c" * 64,
            payload_sha256=first.payload_sha256,
            provider_request_id="provider-request-1",
            model_snapshot=self.snapshot.profile.model_snapshot,
            synthetic_case_id=self.source_tool_case_id,
            input_tokens=403,
            output_tokens=362,
            actual_cost_yuan=0.003702,
            worst_case_reservation_yuan=first.worst_case_reservation_yuan,
            reservation_status="committed",
            provider_dispatch_attempted=True,
            provider_result_durably_staged=True,
            encrypted_result_artifact_id=self.receipt.binding.artifact_id,
        )
        self.preflight = build_single_case_six_step_live_preflight(
            execution_preview=self.execution,
            provider_snapshot=self.snapshot,
            consent=self.consent,
            budget=self.budget,
            single_node_canary_result=self.canary,
        )

    def tearDown(self) -> None:
        self.tempdir.cleanup()

    def test_authenticates_handoff_and_exact_next_request_without_side_effects(
        self,
    ) -> None:
        preview = self._build()

        self.assertEqual(preview.passed_check_count, 21)
        self.assertEqual(preview.case_id, SELECTED_CASE_ID)
        self.assertEqual(preview.source_tool_case_id, self.source_tool_case_id)
        self.assertEqual(preview.completed_node_keys, ["extract_requirements"])
        self.assertEqual(preview.next_node_key, "extract_evidence")
        self.assertEqual(preview.next_node_order, 2)
        self.assertEqual(preview.next_tool, "extract_resume_evidence")
        self.assertEqual(preview.next_request.node_key, "extract_evidence")
        self.assertEqual(preview.cumulative_input_tokens, 403)
        self.assertEqual(preview.cumulative_output_tokens, 362)
        self.assertEqual(preview.cumulative_actual_cost_yuan, 0.003702)
        self.assertTrue(preview.source_artifact_authenticated)
        self.assertTrue(preview.source_checkpoint_ready_for_controlled_rebinding)
        self.assertTrue(preview.direct_cross_case_adoption_forbidden)
        self.assertFalse(preview.checkpoint_import_performed)
        self.assertFalse(preview.execution_token_issued)
        self.assertFalse(preview.execution_endpoint_available)
        self.assertFalse(preview.network_called)
        self.assertFalse(preview.model_called)
        self.assertEqual(preview.actual_cost_yuan, 0)

    def test_executor_adopts_authenticated_canary_checkpoint_idempotently(
        self,
    ) -> None:
        executor = SyntheticSingleCaseExecutor(
            execution_preview=self.execution,
            artifact_store=self.artifacts,
            ledger=self.ledger,
            ledger_account_id=SINGLE_CASE_LIVE_LEDGER_ACCOUNT_ID,
            ledger_wave_version=SINGLE_CASE_LIVE_WAVE_VERSION,
            ledger_tool=SINGLE_CASE_LIVE_LEDGER_TOOL,
        )

        with self.assertRaises(AgentServiceError) as direct:
            executor.adopt_authenticated_checkpoint(artifact_receipt=self.receipt)
        self.assertEqual(
            direct.exception.code,
            "single_case_executor_case_outside_shard",
        )

        source_state = self.artifacts.load_checkpoint(self.receipt)
        rebound_receipt = self.artifacts.save_checkpoint(
            binding=self.receipt.binding.model_copy(
                update={
                    "artifact_id": "87654321-4321-6789-4321-678987654321",
                    "case_id": SELECTED_CASE_ID,
                }
            ),
            state=source_state.model_copy(update={"case_id": SELECTED_CASE_ID}),
        )
        first = executor.adopt_authenticated_checkpoint(
            artifact_receipt=rebound_receipt
        )
        repeated = executor.adopt_authenticated_checkpoint(
            artifact_receipt=rebound_receipt
        )

        self.assertEqual(first, repeated)
        self.assertEqual(first.completed_node_keys, ["extract_requirements"])
        self.assertEqual(first.next_node_keys, ["extract_evidence"])
        self.assertEqual(first.execution_status, "paused")
        self.assertEqual(first.checkpoint.artifact_id, rebound_receipt.binding.artifact_id)
        projected = self.ledger.load_case_checkpoints(
            account_id=SINGLE_CASE_LIVE_LEDGER_ACCOUNT_ID,
            provider_binding_sha256=PROVIDER_BINDING,
            wave_version=SINGLE_CASE_LIVE_WAVE_VERSION,
            plan_sha256=self.execution.envelope.plan_sha256,
            tool=SINGLE_CASE_LIVE_LEDGER_TOOL,
        )
        self.assertEqual(list(projected), [SELECTED_CASE_ID])

    def test_fails_closed_on_usage_or_preflight_binding_change(self) -> None:
        changed_usage = self.canary.model_copy(update={"input_tokens": 404})
        with self.assertRaises(AgentServiceError) as usage:
            self._build(canary=changed_usage)
        self.assertEqual(
            usage.exception.code,
            "single_case_bootstrap_usage_projection_mismatch",
        )

        changed_preflight = self.preflight.model_copy(
            update={"single_node_canary_transaction_id": "d" * 64}
        )
        with self.assertRaises(AgentServiceError) as binding:
            build_single_case_execution_bootstrap_preview(
                execution_preview=self.execution,
                preflight=changed_preflight,
                single_node_canary_result=self.canary,
                artifact_store=self.artifacts,
            )
        self.assertEqual(
            binding.exception.code,
            "single_case_bootstrap_preflight_binding_changed",
        )

    def _build(self, *, canary=None):  # type: ignore[no-untyped-def]
        return build_single_case_execution_bootstrap_preview(
            execution_preview=self.execution,
            preflight=self.preflight,
            single_node_canary_result=canary or self.canary,
            artifact_store=self.artifacts,
        )


if __name__ == "__main__":
    unittest.main()

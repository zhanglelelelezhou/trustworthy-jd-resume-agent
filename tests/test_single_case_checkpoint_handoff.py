from __future__ import annotations

import unittest

from agent_service.errors import AgentServiceError
from agent_service.single_case_checkpoint_handoff import (
    SINGLE_CASE_LIVE_EXECUTION_CONTROL_TOOL,
    CommitSingleCaseCheckpointHandoffRequest,
    SingleCaseCheckpointHandoffService,
)
from agent_service.single_case_execution_bootstrap import (
    SINGLE_CASE_LIVE_LEDGER_ACCOUNT_ID,
    SINGLE_CASE_LIVE_LEDGER_TOOL,
    SINGLE_CASE_LIVE_WAVE_VERSION,
)
from agent_service.single_case_six_step_preflight import SELECTED_CASE_ID
from agent_service.single_case_executor import (
    SingleCaseExecutorCheckpoint,
    SyntheticSingleCaseExecutor,
)
from tests.test_single_case_execution_bootstrap import (
    SingleCaseExecutionBootstrapTests,
)


class SingleCaseCheckpointHandoffTests(unittest.TestCase):
    def setUp(self) -> None:
        self.fixture = SingleCaseExecutionBootstrapTests(
            methodName=(
                "test_authenticates_handoff_and_exact_next_request_without_side_effects"
            )
        )
        self.fixture.setUp()
        self.bootstrap = self.fixture._build()
        self.service = SingleCaseCheckpointHandoffService(
            execution_preview=self.fixture.execution,
            artifact_store=self.fixture.artifacts,
            ledger=self.fixture.ledger,
        )

    def tearDown(self) -> None:
        self.fixture.tearDown()

    def test_rebinds_encrypts_imports_and_issues_only_a_next_node_token(
        self,
    ) -> None:
        source_receipt_before = self.fixture.artifacts.load_receipt(
            self.bootstrap.source_artifact_id
        )
        result = self.service.commit(
            request=self._request(),
            bootstrap=self.bootstrap,
            source_result=self.fixture.canary,
        )

        self.assertEqual(result.passed_check_count, 20)
        self.assertEqual(result.source_tool_case_id, self.fixture.source_tool_case_id)
        self.assertEqual(result.target_case_id, SELECTED_CASE_ID)
        self.assertNotEqual(result.source_artifact_id, result.target_artifact_id)
        self.assertEqual(result.completed_node_keys, ["extract_requirements"])
        self.assertEqual(result.next_node_key, "extract_evidence")
        self.assertEqual(result.next_tool, "extract_resume_evidence")
        self.assertTrue(result.checkpoint_rebound_and_encrypted)
        self.assertTrue(result.checkpoint_imported)
        self.assertTrue(result.checkpoint_import_idempotent)
        self.assertTrue(result.execution_token_issued)
        self.assertFalse(result.execution_intent_recorded)
        self.assertFalse(result.next_node_executed)
        self.assertFalse(result.network_called)
        self.assertFalse(result.model_called)
        self.assertEqual(result.actual_cost_yuan, 0)

        source_receipt_after = self.fixture.artifacts.load_receipt(
            self.bootstrap.source_artifact_id
        )
        self.assertEqual(source_receipt_before, source_receipt_after)
        target_receipt = self.fixture.artifacts.load_receipt(
            result.target_artifact_id
        )
        target_state = self.fixture.artifacts.load_checkpoint(target_receipt)
        source_state = self.fixture.artifacts.load_checkpoint(source_receipt_before)
        self.assertEqual(target_state.case_id, SELECTED_CASE_ID)
        self.assertEqual(
            target_state.state_objects[0],
            source_state.state_objects[0],
        )
        self.assertEqual(
            target_state.state_objects[1].object_type,
            "control_checkpoint_rebinding_provenance",
        )

        binding = result.execution_confirmation.binding
        self.assertEqual(binding.run_id, result.target_run_id)
        self.assertEqual(binding.case_id, SELECTED_CASE_ID)
        self.assertEqual(binding.node_key, "extract_evidence")
        self.assertEqual(binding.node_order, 2)
        self.assertEqual(binding.node_tool, "extract_resume_evidence")
        self.assertEqual(binding.checkpoint_artifact_id, result.target_artifact_id)
        self.assertEqual(result.execution_confirmation.token_ttl_seconds, 600)
        self.assertFalse(result.execution_confirmation.raw_token_persisted)

        checkpoints = self.fixture.ledger.load_case_checkpoints(
            account_id=SINGLE_CASE_LIVE_LEDGER_ACCOUNT_ID,
            provider_binding_sha256=(
                self.fixture.execution.envelope.provider_binding_sha256
            ),
            wave_version=SINGLE_CASE_LIVE_WAVE_VERSION,
            plan_sha256=self.fixture.execution.envelope.plan_sha256,
            tool=SINGLE_CASE_LIVE_LEDGER_TOOL,
        )
        self.assertEqual(list(checkpoints), [SELECTED_CASE_ID])
        journal = self.fixture.ledger.load_node_execution_journal(
            account_id=SINGLE_CASE_LIVE_LEDGER_ACCOUNT_ID,
            provider_binding_sha256=(
                self.fixture.execution.envelope.provider_binding_sha256
            ),
            wave_version=SINGLE_CASE_LIVE_WAVE_VERSION,
            plan_sha256=self.fixture.execution.envelope.plan_sha256,
            tool=SINGLE_CASE_LIVE_EXECUTION_CONTROL_TOOL,
            case_id=SELECTED_CASE_ID,
            run_id=result.target_run_id,
        )
        self.assertEqual(journal, [])

    def test_repeated_commit_keeps_one_checkpoint_and_mints_fresh_token(
        self,
    ) -> None:
        first = self.service.commit(
            request=self._request(),
            bootstrap=self.bootstrap,
            source_result=self.fixture.canary,
        )
        second = self.service.commit(
            request=self._request(),
            bootstrap=self.bootstrap,
            source_result=self.fixture.canary,
        )

        self.assertEqual(first.target_artifact_id, second.target_artifact_id)
        self.assertEqual(first.target_receipt_sha256, second.target_receipt_sha256)
        self.assertEqual(first.handoff_manifest_sha256, second.handoff_manifest_sha256)
        self.assertEqual(
            first.execution_confirmation.binding_sha256,
            second.execution_confirmation.binding_sha256,
        )
        self.assertNotEqual(
            first.execution_confirmation.execution_token,
            second.execution_confirmation.execution_token,
        )
        checkpoints = self.fixture.ledger.load_case_checkpoints(
            account_id=SINGLE_CASE_LIVE_LEDGER_ACCOUNT_ID,
            provider_binding_sha256=(
                self.fixture.execution.envelope.provider_binding_sha256
            ),
            wave_version=SINGLE_CASE_LIVE_WAVE_VERSION,
            plan_sha256=self.fixture.execution.envelope.plan_sha256,
            tool=SINGLE_CASE_LIVE_LEDGER_TOOL,
        )
        self.assertEqual(len(checkpoints), 1)

    def test_issued_token_claims_intent_only_in_formal_control_namespace(
        self,
    ) -> None:
        result = self.service.commit(
            request=self._request(),
            bootstrap=self.bootstrap,
            source_result=self.fixture.canary,
        )
        snapshot = self.service.executor.recover(
            run_id=result.target_run_id,
            case_id=SELECTED_CASE_ID,
        )
        intent = self.service.execution_control.authorize(
            execution_token=result.execution_confirmation.execution_token,
            snapshot=snapshot,
        )

        self.assertEqual(intent.binding.node_key, "extract_evidence")
        formal_journal = self.fixture.ledger.load_node_execution_journal(
            account_id=SINGLE_CASE_LIVE_LEDGER_ACCOUNT_ID,
            provider_binding_sha256=(
                self.fixture.execution.envelope.provider_binding_sha256
            ),
            wave_version=SINGLE_CASE_LIVE_WAVE_VERSION,
            plan_sha256=self.fixture.execution.envelope.plan_sha256,
            tool=SINGLE_CASE_LIVE_EXECUTION_CONTROL_TOOL,
            case_id=SELECTED_CASE_ID,
            run_id=result.target_run_id,
        )
        self.assertEqual(len(formal_journal), 1)

    def test_stale_confirmation_fails_before_target_artifact_creation(self) -> None:
        request = self._request().model_copy(
            update={"bootstrap_manifest_sha256": "f" * 64}
        )
        with self.assertRaises(AgentServiceError) as raised:
            self.service.commit(
                request=request,
                bootstrap=self.bootstrap,
                source_result=self.fixture.canary,
            )
        self.assertEqual(
            raised.exception.code,
            "single_case_handoff_confirmation_stale",
        )
        checkpoints = self.fixture.ledger.load_case_checkpoints(
            account_id=SINGLE_CASE_LIVE_LEDGER_ACCOUNT_ID,
            provider_binding_sha256=(
                self.fixture.execution.envelope.provider_binding_sha256
            ),
            wave_version=SINGLE_CASE_LIVE_WAVE_VERSION,
            plan_sha256=self.fixture.execution.envelope.plan_sha256,
            tool=SINGLE_CASE_LIVE_LEDGER_TOOL,
        )
        self.assertEqual(checkpoints, {})

    def test_v2_namespace_preserves_an_existing_v1_root_checkpoint(self) -> None:
        source_receipt = self.fixture.artifacts.load_receipt(
            self.bootstrap.source_artifact_id
        )
        source_state = self.fixture.artifacts.load_checkpoint(source_receipt)
        old_receipt = self.fixture.artifacts.save_checkpoint(
            binding=source_receipt.binding.model_copy(
                update={
                    "artifact_id": "11111111-2222-4333-8444-555555555555",
                    "run_id": (
                        "m4-5l-six-step-"
                        + self.bootstrap.source_transaction_id[:24]
                    ),
                    "case_id": SELECTED_CASE_ID,
                }
            ),
            state=source_state.model_copy(update={"case_id": SELECTED_CASE_ID}),
        )
        old_executor = SyntheticSingleCaseExecutor(
            execution_preview=self.fixture.execution,
            artifact_store=self.fixture.artifacts,
            ledger=self.fixture.ledger,
            ledger_account_id=SINGLE_CASE_LIVE_LEDGER_ACCOUNT_ID,
            ledger_wave_version="single-case-six-step-live-v1",
            ledger_tool=SINGLE_CASE_LIVE_LEDGER_TOOL,
        )
        old_executor.adopt_authenticated_checkpoint(
            artifact_receipt=old_receipt
        )

        result = self.service.commit(
            request=self._request(),
            bootstrap=self.bootstrap,
            source_result=self.fixture.canary,
        )

        old_projection = self.fixture.ledger.load_case_checkpoints(
            account_id=SINGLE_CASE_LIVE_LEDGER_ACCOUNT_ID,
            provider_binding_sha256=(
                self.fixture.execution.envelope.provider_binding_sha256
            ),
            wave_version="single-case-six-step-live-v1",
            plan_sha256=self.fixture.execution.envelope.plan_sha256,
            tool=SINGLE_CASE_LIVE_LEDGER_TOOL,
        )
        new_projection = self.fixture.ledger.load_case_checkpoints(
            account_id=SINGLE_CASE_LIVE_LEDGER_ACCOUNT_ID,
            provider_binding_sha256=(
                self.fixture.execution.envelope.provider_binding_sha256
            ),
            wave_version=SINGLE_CASE_LIVE_WAVE_VERSION,
            plan_sha256=self.fixture.execution.envelope.plan_sha256,
            tool=SINGLE_CASE_LIVE_LEDGER_TOOL,
        )
        old_checkpoint = SingleCaseExecutorCheckpoint.model_validate_json(
            old_projection[SELECTED_CASE_ID]
        )
        new_checkpoint = SingleCaseExecutorCheckpoint.model_validate_json(
            new_projection[SELECTED_CASE_ID]
        )
        self.assertEqual(old_checkpoint.artifact_id, old_receipt.binding.artifact_id)
        self.assertEqual(new_checkpoint.artifact_id, result.target_artifact_id)
        self.assertNotEqual(
            old_checkpoint.artifact_id,
            new_checkpoint.artifact_id,
        )

    def _request(self) -> CommitSingleCaseCheckpointHandoffRequest:
        return CommitSingleCaseCheckpointHandoffRequest(
            bootstrap_manifest_sha256=self.bootstrap.bootstrap_manifest_sha256,
            source_artifact_id=self.bootstrap.source_artifact_id,
            source_tool_case_id=self.bootstrap.source_tool_case_id,
            target_case_id=self.bootstrap.case_id,
            confirm_controlled_cross_case_rebinding=True,
            confirm_preserve_source_artifact=True,
            confirm_import_encrypted_checkpoint=True,
            confirm_issue_next_node_token_without_execution=True,
        )


if __name__ == "__main__":
    unittest.main()

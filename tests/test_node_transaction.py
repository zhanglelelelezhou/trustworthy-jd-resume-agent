from __future__ import annotations

import tempfile
import unittest
import uuid
from pathlib import Path

from agent_service.credential_store import CredentialVault, InMemoryCredentialStore
from agent_service.eval_ledger import EvalLedgerSettings, SqliteEvalLedger
from agent_service.eval_state_artifact import (
    EncryptedEvalStateArtifactStore,
    EvalStateArtifactSettings,
)
from agent_service.execution_control import NodeExecutionControl
from agent_service.node_transaction import (
    NODE_TRANSACTION_ACCOUNT_ID,
    LocalNodeProviderFixture,
    NodeExecutionTransactionCoordinator,
    SyntheticTransactionCrash,
    run_synthetic_node_transaction_drill,
)
from agent_service.single_case_executor import SyntheticSingleCaseExecutor
from agent_service.six_step_execution import (
    build_synthetic_six_step_execution_envelope_preview,
)
from tests.test_six_step_execution_envelope import (
    PROVIDER_BINDING,
    _audit,
    _budget,
    _snapshot,
)


class NodeTransactionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        root = Path(self.temporary.name)
        self.preview = build_synthetic_six_step_execution_envelope_preview(
            component_certification=_audit(),
            provider_snapshot=_snapshot(),
            provider_binding_sha256=PROVIDER_BINDING,
            budget=_budget(),
            eval_ledger_persistent=True,
            eval_ledger_integrity_verified=True,
        )
        self.store = EncryptedEvalStateArtifactStore(
            settings=EvalStateArtifactSettings(database_path=root / "state.sqlite3"),
            vault=CredentialVault(InMemoryCredentialStore()),
        )
        self.ledger = SqliteEvalLedger(
            settings=EvalLedgerSettings(database_path=root / "ledger.sqlite3"),
            budget_account_id=NODE_TRANSACTION_ACCOUNT_ID,
        )
        self.provider = LocalNodeProviderFixture()
        self.run_id = f"node-transaction-test-{uuid.uuid4()}"
        self.case_id = self.preview.envelope.selected_shard.case_ids[0]
        executor, control, self.coordinator = self._components()
        self.snapshot = executor.advance_one(
            run_id=self.run_id,
            case_id=self.case_id,
        )
        token = control.prepare_token(snapshot=self.snapshot)
        self.intent = control.authorize(
            execution_token=token.execution_token,
            snapshot=self.snapshot,
        )

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def _components(self):  # type: ignore[no-untyped-def]
        executor = SyntheticSingleCaseExecutor(
            execution_preview=self.preview,
            artifact_store=self.store,
            ledger=self.ledger,
        )
        control = NodeExecutionControl(
            execution_preview=self.preview,
            ledger=self.ledger,
            artifact_store=self.store,
        )
        coordinator = NodeExecutionTransactionCoordinator(
            execution_preview=self.preview,
            control=control,
            executor=executor,
            ledger=self.ledger,
            provider=self.provider,
        )
        return executor, control, coordinator

    def test_persisted_response_recovers_without_recall_or_double_charge(self) -> None:
        with self.assertRaises(SyntheticTransactionCrash):
            self.coordinator.execute(
                intent=self.intent,
                crash_after_provider_success_persisted=True,
            )
        self.assertEqual(self.provider.invocations[self.case_id], 1)

        executor, _control, restarted = self._components()
        projection = restarted.recover(intent=self.intent)
        spent = self.ledger.total_spent_yuan(NODE_TRANSACTION_ACCOUNT_ID)
        repeated = restarted.recover(intent=self.intent)

        self.assertEqual(projection.status, "committed")
        self.assertEqual(repeated, projection)
        self.assertEqual(self.provider.invocations[self.case_id], 1)
        self.assertEqual(
            self.ledger.total_spent_yuan(NODE_TRANSACTION_ACCOUNT_ID),
            spent,
        )
        self.assertEqual(
            executor.recover(run_id=self.run_id, case_id=self.case_id).next_node_keys,
            ["match_initial"],
        )

    def test_crash_after_dispatch_becomes_uncertain_and_keeps_checkpoint(self) -> None:
        with self.assertRaises(SyntheticTransactionCrash):
            self.coordinator.execute(
                intent=self.intent,
                crash_after_provider_invoke_before_persist=True,
            )
        executor, control, restarted = self._components()
        projection = restarted.recover(intent=self.intent)

        self.assertEqual(projection.status, "uncertain")
        self.assertTrue(projection.reservation_active)
        self.assertEqual(projection.automatic_retry_count, 0)
        self.assertEqual(self.provider.invocations[self.case_id], 1)
        self.assertEqual(
            executor.recover(run_id=self.run_id, case_id=self.case_id).checkpoint,
            self.snapshot.checkpoint,
        )
        self.assertEqual(
            control.recover_projection(
                run_id=self.run_id,
                case_id=self.case_id,
                intent_id=self.intent.intent_id,
            ).status,
            "uncertain",
        )

    def test_full_offline_transaction_drill(self) -> None:
        result = run_synthetic_node_transaction_drill(self.preview)

        self.assertEqual(result.passed_check_count, 34)
        self.assertEqual(result.success_final_status, "committed")
        self.assertEqual(result.unknown_result_status, "uncertain")
        self.assertFalse(result.network_called)
        self.assertFalse(result.model_called)
        self.assertEqual(result.external_actual_cost_yuan, 0)


if __name__ == "__main__":
    unittest.main()

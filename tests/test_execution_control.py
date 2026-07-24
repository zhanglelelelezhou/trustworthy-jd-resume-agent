from __future__ import annotations

import tempfile
import unittest
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

from agent_service.credential_store import CredentialVault, InMemoryCredentialStore
from agent_service.errors import AgentServiceError
from agent_service.eval_ledger import EvalLedgerSettings, SqliteEvalLedger
from agent_service.eval_state_artifact import (
    EncryptedEvalStateArtifactStore,
    EvalStateArtifactSettings,
)
from agent_service.execution_control import NodeExecutionControl
from agent_service.single_case_executor import (
    SINGLE_CASE_EXECUTOR_ACCOUNT_ID,
    SyntheticSingleCaseExecutor,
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


class NodeExecutionControlTests(unittest.TestCase):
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
        self.artifact_store = EncryptedEvalStateArtifactStore(
            settings=EvalStateArtifactSettings(
                database_path=root / "state.sqlite3"
            ),
            vault=CredentialVault(InMemoryCredentialStore()),
        )
        self.ledger = SqliteEvalLedger(
            settings=EvalLedgerSettings(database_path=root / "ledger.sqlite3"),
            budget_account_id=SINGLE_CASE_EXECUTOR_ACCOUNT_ID,
        )
        executor = SyntheticSingleCaseExecutor(
            execution_preview=self.preview,
            artifact_store=self.artifact_store,
            ledger=self.ledger,
        )
        run_id = f"execution-control-test-{uuid.uuid4()}"
        case_id = self.preview.envelope.selected_shard.case_ids[0]
        self.snapshot = None
        for _ in range(4):
            self.snapshot = executor.advance_one(run_id=run_id, case_id=case_id)
        assert self.snapshot is not None

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def test_expired_token_is_consumed_without_creating_intent(self) -> None:
        now = [datetime(2026, 7, 21, tzinfo=timezone.utc)]
        control = NodeExecutionControl(
            execution_preview=self.preview,
            ledger=self.ledger,
            artifact_store=self.artifact_store,
            clock=lambda: now[0],
        )
        token = control.prepare_token(snapshot=self.snapshot)
        now[0] += timedelta(seconds=601)

        with self.assertRaises(AgentServiceError) as raised:
            control.authorize(
                execution_token=token.execution_token,
                snapshot=self.snapshot,
            )
        self.assertEqual(raised.exception.code, "node_execution_token_expired")
        self.assertEqual(
            self.ledger.load_node_execution_journal(
                account_id="m4-5f-isolated-execution-control",
                provider_binding_sha256=self.preview.envelope.provider_binding_sha256,
                wave_version="node-execution-control-drill-v1",
                plan_sha256=self.preview.envelope.plan_sha256,
                tool="synthetic_node_execution_control",
                case_id=self.snapshot.case_id,
                run_id=self.snapshot.run_id,
            ),
            [],
        )

    def test_forged_checkpoint_projection_cannot_consume_authority(self) -> None:
        control = NodeExecutionControl(
            execution_preview=self.preview,
            ledger=self.ledger,
            artifact_store=self.artifact_store,
        )
        token = control.prepare_token(snapshot=self.snapshot)
        forged_checkpoint = self.snapshot.checkpoint.model_copy(
            update={"state_sha256": "f" * 64}
        )
        forged = self.snapshot.model_copy(
            update={"checkpoint": forged_checkpoint}
        )

        with self.assertRaises(AgentServiceError) as raised:
            control.authorize(
                execution_token=token.execution_token,
                snapshot=forged,
            )
        self.assertEqual(
            raised.exception.code,
            "node_execution_checkpoint_authentication_failed",
        )


if __name__ == "__main__":
    unittest.main()

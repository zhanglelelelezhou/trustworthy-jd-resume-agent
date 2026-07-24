from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

from agent_service.domain import BusinessStage
from agent_service.errors import PersistenceError
from agent_service.eval_ledger import (
    EvalLedgerSettings,
    SqliteEvalLedger,
    load_first_complete_wave_projection,
    provider_binding_sha256,
)
from agent_service.privacy_gateway import (
    OutboundAuditEvent,
    OutboundAuditStatus,
    PrivacyDataClass,
)


ACCOUNT_ID = "test-model-eval"
BINDING = provider_binding_sha256(
    provider_id="test-provider",
    endpoint="https://example.invalid/v1",
    model_snapshot="test-model-v1",
    adapter_version="adapter-v1",
    privacy_policy_version="privacy-v1",
    price_version="price-v1",
)


def _audit_event(
    *,
    event_id: str,
    call_id: str,
    status: OutboundAuditStatus,
    cost: float,
) -> OutboundAuditEvent:
    return OutboundAuditEvent(
        event_id=event_id,
        call_id=call_id,
        created_at=datetime.now(timezone.utc),
        status=status,
        session_id="eval-session",
        tool="extract_job_requirements",
        stage=BusinessStage.MATERIALS,
        source_refs=["synthetic-eval:case-1"],
        data_classes=[PrivacyDataClass.JOB_SENSITIVE],
        provider_id="test-provider",
        model_snapshot="test-model-v1",
        adapter_version="adapter-v1",
        consent_id="consent-1",
        privacy_policy_version="privacy-v1",
        payload_sha256="a" * 64,
        input_tokens=10,
        output_tokens=10,
        estimated_or_actual_cost_yuan=cost,
    )


class SqliteEvalLedgerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.database_path = Path(self.temp_dir.name) / "eval-ledger.sqlite3"
        self.settings = EvalLedgerSettings(database_path=self.database_path)
        self.ledger = SqliteEvalLedger(
            settings=self.settings,
            budget_account_id=ACCOUNT_ID,
        )

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_projection_and_budget_survive_new_ledger_instance(self) -> None:
        case_payload = json.dumps(
            {
                "case_id": "case-1",
                "predicted_skills": ["Python"],
                "actual_cost_yuan": 0.001234,
            }
        )
        run_payload = json.dumps(
            {
                "run_id": "run-1",
                "eval_gate": "pass",
                "case_results": [],
            }
        )
        self.ledger.record_case_checkpoint(
            account_id=ACCOUNT_ID,
            provider_binding_sha256=BINDING,
            wave_version="wave-v1",
            plan_sha256="b" * 64,
            tool="extract_job_requirements",
            case_id="case-1",
            attempt_id="attempt-1",
            result_json=case_payload,
        )
        self.ledger.record_wave_result(
            account_id=ACCOUNT_ID,
            provider_binding_sha256=BINDING,
            wave_version="wave-v1",
            plan_sha256="b" * 64,
            tool="extract_job_requirements",
            run_id="run-1",
            result_json=run_payload,
        )
        self.ledger.record(
            _audit_event(
                event_id="audit-approved",
                call_id="call-1",
                status=OutboundAuditStatus.APPROVED,
                cost=0.1,
            )
        )
        self.ledger.record(
            _audit_event(
                event_id="audit-succeeded",
                call_id="call-1",
                status=OutboundAuditStatus.SUCCEEDED,
                cost=0.001234,
            )
        )
        self.ledger.record_budget_adjustment(
            account_id=ACCOUNT_ID,
            adjustment_id="legacy-cost",
            actual_cost_yuan=0.002,
            provenance="user-confirmed-test",
        )

        restored = SqliteEvalLedger(
            settings=self.settings,
            budget_account_id=ACCOUNT_ID,
        )

        self.assertEqual(
            restored.load_case_checkpoints(
                account_id=ACCOUNT_ID,
                provider_binding_sha256=BINDING,
                wave_version="wave-v1",
                plan_sha256="b" * 64,
                tool="extract_job_requirements",
            ),
            {"case-1": json.dumps(json.loads(case_payload), separators=(",", ":"), sort_keys=True)},
        )
        self.assertEqual(
            json.loads(restored.load_last_wave_result(
                account_id=ACCOUNT_ID,
                provider_binding_sha256=BINDING,
                wave_version="wave-v1",
                plan_sha256="b" * 64,
                tool="extract_job_requirements",
            ) or "{}")["run_id"],
            "run-1",
        )
        self.assertEqual(restored.total_spent_yuan(ACCOUNT_ID), 0.003234)
        self.assertTrue(restored.verify_integrity())

    def test_node_execution_intent_claim_is_atomic_and_journal_persists(self) -> None:
        common = {
            "account_id": ACCOUNT_ID,
            "provider_binding_sha256": BINDING,
            "wave_version": "node-control-v1",
            "plan_sha256": "b" * 64,
            "tool": "synthetic_node_execution_control",
            "case_id": "case-1",
            "run_id": "run-1",
        }
        intent_json = json.dumps(
            {
                "event_kind": "intent",
                "intent_id": "c" * 64,
                "raw_token_included": False,
            }
        )
        self.assertTrue(
            self.ledger.claim_node_execution_intent(
                **common,
                intent_id="c" * 64,
                intent_json=intent_json,
            )
        )
        self.assertFalse(
            self.ledger.claim_node_execution_intent(
                **common,
                intent_id="c" * 64,
                intent_json=json.dumps(
                    {
                        "event_kind": "intent",
                        "intent_id": "c" * 64,
                        "token_sha256": "d" * 64,
                    }
                ),
            )
        )
        self.ledger.record_node_execution_transition(
            **common,
            intent_id="c" * 64,
            transition_id="dispatch-uncertain",
            transition_status="dispatch_uncertain",
            transition_json=json.dumps(
                {
                    "event_kind": "transition",
                    "intent_id": "c" * 64,
                    "transition_status": "dispatch_uncertain",
                }
            ),
        )

        reopened = SqliteEvalLedger(
            settings=self.settings,
            budget_account_id=ACCOUNT_ID,
        )
        journal = reopened.load_node_execution_journal(**common)
        self.assertEqual(len(journal), 2)
        self.assertTrue(reopened.verify_integrity())

    def test_sensitive_eval_payload_is_rejected(self) -> None:
        with self.assertRaises(PersistenceError) as raised:
            self.ledger.record_case_checkpoint(
                account_id=ACCOUNT_ID,
                provider_binding_sha256=BINDING,
                wave_version="wave-v1",
                plan_sha256="b" * 64,
                tool="extract_job_requirements",
                case_id="case-1",
                attempt_id="attempt-sensitive",
                result_json=json.dumps(
                    {
                        "case_id": "case-1",
                        "source_quote": "synthetic raw material",
                    }
                ),
            )

        self.assertEqual(
            raised.exception.code,
            "eval_ledger_sensitive_payload_blocked",
        )
        self.assertFalse(self.database_path.exists())

    def test_hash_chain_tampering_fails_closed(self) -> None:
        self.ledger.record_budget_adjustment(
            account_id=ACCOUNT_ID,
            adjustment_id="cost-1",
            actual_cost_yuan=0.01,
            provenance="test",
        )
        with closing(sqlite3.connect(self.database_path)) as connection:
            connection.execute(
                "UPDATE ledger_events SET payload_json = ? WHERE sequence = 1",
                ('{"actual_cost_yuan":99}',),
            )
            connection.commit()

        with self.assertRaises(PersistenceError) as raised:
            self.ledger.total_spent_yuan(ACCOUNT_ID)

        self.assertEqual(
            raised.exception.code,
            "eval_ledger_integrity_failed",
        )

    def test_case_invalidation_is_append_only_and_removes_projection(self) -> None:
        self.ledger.record_case_checkpoint(
            account_id=ACCOUNT_ID,
            provider_binding_sha256=BINDING,
            wave_version="wave-v1",
            plan_sha256="b" * 64,
            tool="extract_job_requirements",
            case_id="case-1",
            attempt_id="attempt-1",
            result_json='{"case_id":"case-1"}',
        )
        self.ledger.invalidate_case_checkpoint(
            account_id=ACCOUNT_ID,
            provider_binding_sha256=BINDING,
            wave_version="wave-v1",
            plan_sha256="b" * 64,
            tool="extract_job_requirements",
            case_id="case-1",
            attempt_id="attempt-1",
            reason_code="state_changed",
        )

        self.assertEqual(
            self.ledger.load_case_checkpoints(
                account_id=ACCOUNT_ID,
                provider_binding_sha256=BINDING,
                wave_version="wave-v1",
                plan_sha256="b" * 64,
                tool="extract_job_requirements",
            ),
            {},
        )
        with closing(sqlite3.connect(self.database_path)) as connection:
            count = connection.execute(
                "SELECT COUNT(*) FROM ledger_events"
            ).fetchone()[0]
        self.assertEqual(count, 2)

    def test_compatible_projection_prefers_one_complete_plan_without_mixing(self) -> None:
        current_plan = "c" * 64
        legacy_plan = "d" * 64
        self.ledger.record_case_checkpoint(
            account_id=ACCOUNT_ID,
            provider_binding_sha256=BINDING,
            wave_version="wave-v1",
            plan_sha256=current_plan,
            tool="extract_job_requirements",
            case_id="current-partial",
            attempt_id="attempt-current",
            result_json='{"case_id":"current-partial"}',
        )
        self.ledger.record_case_checkpoint(
            account_id=ACCOUNT_ID,
            provider_binding_sha256=BINDING,
            wave_version="wave-v1",
            plan_sha256=legacy_plan,
            tool="extract_job_requirements",
            case_id="legacy-complete",
            attempt_id="attempt-legacy",
            result_json='{"case_id":"legacy-complete"}',
        )
        self.ledger.record_wave_result(
            account_id=ACCOUNT_ID,
            provider_binding_sha256=BINDING,
            wave_version="wave-v1",
            plan_sha256=legacy_plan,
            tool="extract_job_requirements",
            run_id="run-legacy",
            result_json='{"run_id":"run-legacy"}',
        )

        projection = load_first_complete_wave_projection(
            self.ledger,
            account_id=ACCOUNT_ID,
            provider_binding_sha256=BINDING,
            wave_version="wave-v1",
            tool="extract_job_requirements",
            compatible_plan_sha256s=(current_plan, legacy_plan),
        )

        self.assertEqual(projection.plan_sha256, legacy_plan)
        self.assertEqual(
            set(projection.case_checkpoints),
            {"legacy-complete"},
        )
        self.assertEqual(
            json.loads(projection.last_wave_result or "{}")["run_id"],
            "run-legacy",
        )


if __name__ == "__main__":
    unittest.main()

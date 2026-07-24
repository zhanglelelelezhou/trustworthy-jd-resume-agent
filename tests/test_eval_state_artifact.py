from __future__ import annotations

import sqlite3
import tempfile
import unittest
from pathlib import Path

from agent_service.credential_store import CredentialVault, InMemoryCredentialStore
from agent_service.errors import PersistenceError
from agent_service.eval_state_artifact import (
    EncryptedEvalStateArtifactStore,
    EvalStateArtifactBinding,
    EvalStateArtifactSettings,
    SyntheticEvalNodeState,
    SyntheticStateObject,
)


SECRET_MARKER = "SYNTHETIC_PRIVATE_STATE_MARKER_M4_5D"


class EvalStateArtifactStoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.database_path = Path(self.temporary.name) / "eval-state.sqlite3"
        self.credentials = InMemoryCredentialStore()
        self.vault = CredentialVault(self.credentials)
        self.store = EncryptedEvalStateArtifactStore(
            settings=EvalStateArtifactSettings(
                database_path=self.database_path,
            ),
            vault=self.vault,
        )
        self.binding = EvalStateArtifactBinding(
            artifact_id="a5b3c6d7-e8f9-4a10-b111-c121d131e141",
            run_id="m4-5d-recovery-drill",
            shard_id="six-step-calibration-agent_application-v1",
            case_id="synthetic-agent-application-case-v1",
            node_key="extract_requirements",
            node_order=1,
            plan_sha256="1" * 64,
            execution_envelope_sha256="2" * 64,
            component_manifest_sha256="3" * 64,
            provider_binding_sha256="4" * 64,
        )
        self.state = SyntheticEvalNodeState(
            case_id=self.binding.case_id,
            completed_node_keys=["extract_requirements"],
            next_node_keys=["extract_evidence"],
            state_objects=[
                SyntheticStateObject(
                    object_id="requirements-v1",
                    object_type="accepted_requirement_set",
                    synthetic_value=SECRET_MARKER,
                )
            ],
        )

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def test_round_trip_encrypts_plaintext_and_binds_receipt(self) -> None:
        receipt = self.store.save_checkpoint(
            binding=self.binding,
            state=self.state,
        )
        recovered = self.store.load_checkpoint(receipt)
        loaded_receipt = self.store.load_receipt(receipt.binding.artifact_id)

        self.assertEqual(recovered, self.state)
        self.assertEqual(loaded_receipt, receipt)
        self.assertNotIn(SECRET_MARKER, receipt.model_dump_json())
        self.assertNotIn(SECRET_MARKER.encode("utf-8"), self.database_path.read_bytes())
        self.assertEqual(receipt.encryption_algorithm, "AES-256-GCM")
        self.assertEqual(receipt.key_derivation, "HKDF-SHA256")

    def test_cross_binding_is_rejected_before_state_is_returned(self) -> None:
        receipt = self.store.save_checkpoint(
            binding=self.binding,
            state=self.state,
        )
        changed_binding = receipt.binding.model_copy(
            update={"provider_binding_sha256": "5" * 64}
        )
        changed_receipt = receipt.model_copy(update={"binding": changed_binding})

        with self.assertRaises(PersistenceError) as raised:
            self.store.load_checkpoint(changed_receipt)
        self.assertEqual(raised.exception.code, "eval_state_binding_mismatch")

    def test_ciphertext_tamper_missing_key_and_missing_artifact_fail_closed(self) -> None:
        receipt = self.store.save_checkpoint(
            binding=self.binding,
            state=self.state,
        )
        connection = sqlite3.connect(self.database_path)
        try:
            row = connection.execute(
                "SELECT encrypted_envelope FROM eval_state_artifacts "
                "WHERE artifact_id = ?",
                (self.binding.artifact_id,),
            ).fetchone()
            assert row is not None
            tampered = bytearray(row[0])
            tampered[-2] ^= 1
            connection.execute(
                "UPDATE eval_state_artifacts SET encrypted_envelope = ? "
                "WHERE artifact_id = ?",
                (bytes(tampered), self.binding.artifact_id),
            )
            connection.commit()
        finally:
            connection.close()
        with self.assertRaises(PersistenceError) as tamper_error:
            self.store.load_checkpoint(receipt)
        self.assertEqual(
            tamper_error.exception.code,
            "eval_state_artifact_hash_mismatch",
        )

        second_binding = self.binding.model_copy(
            update={
                "artifact_id": "b5b3c6d7-e8f9-4a10-b111-c121d131e141",
                "run_id": "m4-5d-recovery-drill-2",
            }
        )
        second_receipt = self.store.save_checkpoint(
            binding=second_binding,
            state=self.state,
        )
        self.credentials.delete(CredentialVault.MASTER_TARGET)
        with self.assertRaises(PersistenceError) as key_error:
            self.store.load_checkpoint(second_receipt)
        self.assertEqual(key_error.exception.code, "master_key_missing")

        self.vault.get_or_create_master_key()
        self.assertTrue(self.store.delete_artifact(second_binding.artifact_id))
        with self.assertRaises(PersistenceError) as missing_error:
            self.store.load_checkpoint(second_receipt)
        self.assertEqual(
            missing_error.exception.code,
            "eval_state_artifact_missing",
        )

    def test_only_completed_matching_synthetic_node_can_be_saved(self) -> None:
        wrong_case = self.state.model_copy(update={"case_id": "another-case"})
        with self.assertRaises(PersistenceError) as case_error:
            self.store.save_checkpoint(binding=self.binding, state=wrong_case)
        self.assertEqual(
            case_error.exception.code,
            "eval_state_case_binding_mismatch",
        )

        incomplete = self.state.model_copy(
            update={"completed_node_keys": ["extract_evidence"]}
        )
        with self.assertRaises(PersistenceError) as node_error:
            self.store.save_checkpoint(binding=self.binding, state=incomplete)
        self.assertEqual(
            node_error.exception.code,
            "eval_state_node_not_completed",
        )


if __name__ == "__main__":
    unittest.main()

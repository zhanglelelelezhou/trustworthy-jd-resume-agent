from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from agent_service.application import AgentCoordinator
from agent_service.credential_store import (
    CredentialVault,
    InMemoryCredentialStore,
    UnavailableCredentialStore,
)
from agent_service.domain import SubmitMaterialsRequest
from agent_service.errors import PersistenceError
from agent_service.persistence import (
    DeleteSavedProjectRequest,
    EncryptedProjectStore,
    OpenSavedProjectRequest,
    PersistenceSettings,
    SaveProjectRequest,
)


SENSITIVE_JOB = "合成机密岗位标记：要求使用 Python、FastAPI 和 SQLite 完成课程项目。"
SENSITIVE_RESUME = "合成机密简历标记：使用 Python 完成课程数据程序，并编写本地测试验证结果。"


def synthetic_session():  # type: ignore[no-untyped-def]
    coordinator = AgentCoordinator()
    created = coordinator.create_session()
    return coordinator.submit_materials(
        created.session_id,
        SubmitMaterialsRequest(
            job_description=SENSITIVE_JOB,
            resume_text=SENSITIVE_RESUME,
            synthetic_acknowledged=True,
        ),
    )


class EncryptedPersistenceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.database_path = Path(self.temp_dir.name) / "projects.sqlite3"
        self.credentials = InMemoryCredentialStore()
        self.vault = CredentialVault(self.credentials)
        self.store = EncryptedProjectStore(
            settings=PersistenceSettings(database_path=self.database_path),
            vault=self.vault,
        )

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def save(self, session, **updates):  # type: ignore[no-untyped-def]
        request = {
            "expected_state_version": session.state_version,
            "recovery_limit_acknowledged": True,
            **updates,
        }
        return self.store.save_session(session, SaveProjectRequest(**request))

    def test_explicit_save_encrypts_sensitive_snapshot_and_event(self) -> None:
        session = synthetic_session()
        summary = self.save(session)

        database_bytes = self.database_path.read_bytes()
        self.assertNotIn(SENSITIVE_JOB.encode("utf-8"), database_bytes)
        self.assertNotIn(SENSITIVE_RESUME.encode("utf-8"), database_bytes)
        self.assertNotIn(session.model_dump_json().encode("utf-8"), database_bytes)
        with closing(sqlite3.connect(self.database_path)) as connection:
            project = connection.execute(
                "SELECT projection_envelope FROM projects WHERE project_id = ?",
                (summary.project_id,),
            ).fetchone()
            events = connection.execute(
                "SELECT payload_envelope FROM project_events WHERE project_id = ?",
                (summary.project_id,),
            ).fetchall()
        self.assertIsNotNone(project)
        self.assertEqual(len(events), 1)
        self.assertIn(b"AES-256-GCM", project[0])
        self.assertIn(b"AES-256-GCM", events[0][0])

    def test_open_round_trip_and_second_save_keep_append_only_event(self) -> None:
        first_session = synthetic_session()
        first = self.save(first_session)
        second_session = first_session.model_copy(
            update={"state_version": first_session.state_version + 1},
            deep=True,
        )
        second = self.save(
            second_session,
            project_id=first.project_id,
            expected_save_version=first.save_version,
        )

        opened_summary, opened = self.store.open_project(
            first.project_id,
            OpenSavedProjectRequest(expected_save_version=second.save_version),
        )

        self.assertEqual(second.save_version, 2)
        self.assertEqual(opened_summary, second)
        self.assertEqual(opened, second_session)
        with closing(sqlite3.connect(self.database_path)) as connection:
            sequences = connection.execute(
                "SELECT sequence FROM project_events WHERE project_id = ? ORDER BY sequence",
                (first.project_id,),
            ).fetchall()
        self.assertEqual(sequences, [(1,), (2,)])

    def test_ciphertext_tampering_is_not_recovered_as_plaintext(self) -> None:
        session = synthetic_session()
        summary = self.save(session)
        with closing(sqlite3.connect(self.database_path)) as connection:
            envelope = connection.execute(
                "SELECT projection_envelope FROM projects WHERE project_id = ?",
                (summary.project_id,),
            ).fetchone()[0]
            parsed = json.loads(envelope)
            parsed["ciphertext"] = ("A" if parsed["ciphertext"][0] != "A" else "B") + parsed["ciphertext"][1:]
            connection.execute(
                "UPDATE projects SET projection_envelope = ? WHERE project_id = ?",
                (json.dumps(parsed, separators=(",", ":")).encode("utf-8"), summary.project_id),
            )
            connection.commit()

        with self.assertRaises(PersistenceError) as raised:
            self.store.open_project(
                summary.project_id,
                OpenSavedProjectRequest(expected_save_version=summary.save_version),
            )

        self.assertEqual(raised.exception.code, "project_payload_authentication_failed")

    def test_ciphertext_cannot_be_replayed_across_projects(self) -> None:
        first = self.save(synthetic_session())
        second = self.save(synthetic_session())
        with closing(sqlite3.connect(self.database_path)) as connection:
            second_envelope = connection.execute(
                "SELECT projection_envelope FROM projects WHERE project_id = ?",
                (second.project_id,),
            ).fetchone()[0]
            connection.execute(
                "UPDATE projects SET projection_envelope = ? WHERE project_id = ?",
                (second_envelope, first.project_id),
            )
            connection.commit()

        with self.assertRaises(PersistenceError) as raised:
            self.store.open_project(
                first.project_id,
                OpenSavedProjectRequest(expected_save_version=first.save_version),
            )

        self.assertEqual(raised.exception.code, "project_payload_authentication_failed")

    def test_missing_append_only_event_blocks_project_open(self) -> None:
        session = synthetic_session()
        summary = self.save(session)
        with closing(sqlite3.connect(self.database_path)) as connection:
            connection.execute(
                "DELETE FROM project_events WHERE project_id = ?",
                (summary.project_id,),
            )
            connection.commit()

        with self.assertRaises(PersistenceError) as raised:
            self.store.open_project(
                summary.project_id,
                OpenSavedProjectRequest(expected_save_version=summary.save_version),
            )

        self.assertEqual(raised.exception.code, "project_event_chain_invalid")

    def test_stale_state_and_stale_saved_version_do_not_overwrite(self) -> None:
        session = synthetic_session()
        first = self.save(session)

        with self.assertRaises(PersistenceError) as state_error:
            self.store.save_session(
                session,
                SaveProjectRequest(
                    expected_state_version=session.state_version + 1,
                    recovery_limit_acknowledged=True,
                ),
            )
        with self.assertRaises(PersistenceError) as version_error:
            self.save(
                session,
                project_id=first.project_id,
                expected_save_version=first.save_version + 1,
            )

        self.assertEqual(state_error.exception.code, "stale_state")
        self.assertEqual(version_error.exception.code, "stale_saved_project")
        self.assertEqual(self.store.list_projects()[0].save_version, 1)

    def test_delete_requires_confirmation_then_destroys_key_and_records(self) -> None:
        session = synthetic_session()
        summary = self.save(session)

        with self.assertRaises(PersistenceError) as raised:
            self.store.delete_project(
                summary.project_id,
                DeleteSavedProjectRequest(
                    expected_save_version=summary.save_version,
                    confirm_delete=False,
                ),
            )
        self.assertEqual(raised.exception.code, "delete_confirmation_required")
        self.assertTrue(self.vault.has_project_key(summary.project_id))

        result = self.store.delete_project(
            summary.project_id,
            DeleteSavedProjectRequest(
                expected_save_version=summary.save_version,
                confirm_delete=True,
            ),
        )

        self.assertTrue(result.key_destroyed)
        self.assertFalse(self.vault.has_project_key(summary.project_id))
        self.assertEqual(self.store.list_projects(), [])
        with closing(sqlite3.connect(self.database_path)) as connection:
            self.assertEqual(connection.execute("SELECT COUNT(*) FROM projects").fetchone()[0], 0)
            self.assertEqual(connection.execute("SELECT COUNT(*) FROM project_events").fetchone()[0], 0)

    def test_missing_credential_store_disables_save_without_database(self) -> None:
        unavailable = EncryptedProjectStore(
            settings=PersistenceSettings(database_path=self.database_path),
            vault=CredentialVault(UnavailableCredentialStore()),
        )

        session = synthetic_session()
        with self.assertRaises(PersistenceError) as raised:
            unavailable.save_session(
                session,
                SaveProjectRequest(
                    expected_state_version=session.state_version,
                    recovery_limit_acknowledged=True,
                ),
            )

        self.assertEqual(raised.exception.code, "credential_store_unavailable")
        self.assertFalse(self.database_path.exists())


if __name__ == "__main__":
    unittest.main()

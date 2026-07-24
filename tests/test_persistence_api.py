from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from agent_service.api import create_app
from agent_service.credential_store import CredentialVault, InMemoryCredentialStore
from agent_service.persistence import EncryptedProjectStore, PersistenceSettings


ALLOWED_ORIGIN = "http://127.0.0.1:5173"
LOCAL_HOST = "127.0.0.1:8000"
SYNTHETIC_JOB = "合成持久化岗位：要求使用 Python、FastAPI 和 SQLite 完成课程项目。"
SYNTHETIC_RESUME = "合成持久化简历：使用 Python 完成课程数据工具，并编写测试核对合成输出。"


class PersistenceApiTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.database_path = Path(self.temp_dir.name) / "projects.sqlite3"
        self.credentials = InMemoryCredentialStore()
        self.project_store = self.new_project_store()
        self.client = self.new_client(self.project_store)
        self.headers = self.bootstrap_headers(self.client)
        created = self.client.post("/api/sessions", headers=self.headers, json={})
        self.session_id = created.json()["session"]["session_id"]
        materials = self.client.post(
            f"/api/sessions/{self.session_id}/materials",
            headers=self.headers,
            json={
                "job_description": SYNTHETIC_JOB,
                "resume_text": SYNTHETIC_RESUME,
                "synthetic_acknowledged": True,
            },
        )
        self.session = materials.json()["session"]

    def tearDown(self) -> None:
        self.client.close()
        self.temp_dir.cleanup()

    def new_project_store(self) -> EncryptedProjectStore:
        return EncryptedProjectStore(
            settings=PersistenceSettings(database_path=self.database_path),
            vault=CredentialVault(self.credentials),
        )

    @staticmethod
    def new_client(project_store: EncryptedProjectStore) -> TestClient:
        return TestClient(
            create_app(project_store=project_store),
            base_url="http://127.0.0.1:8000",
            client=("127.0.0.1", 51000),
        )

    @staticmethod
    def bootstrap_headers(client: TestClient) -> dict[str, str]:
        bootstrap = client.post(
            "/api/bootstrap",
            headers={"host": LOCAL_HOST, "origin": ALLOWED_ORIGIN},
            json={},
        ).json()
        return {
            "host": LOCAL_HOST,
            "origin": ALLOWED_ORIGIN,
            "x-agent-session": bootstrap["session_token"],
            "x-csrf-token": bootstrap["csrf_token"],
        }

    def save(self):  # type: ignore[no-untyped-def]
        return self.client.post(
            f"/api/sessions/{self.session_id}/save",
            headers=self.headers,
            json={
                "expected_state_version": self.session["state_version"],
                "recovery_limit_acknowledged": True,
            },
        )

    def test_save_requires_auth_csrf_and_recovery_acknowledgement(self) -> None:
        path = f"/api/sessions/{self.session_id}/save"
        no_auth = self.client.post(
            path,
            headers={"host": LOCAL_HOST, "origin": ALLOWED_ORIGIN},
            json={
                "expected_state_version": self.session["state_version"],
                "recovery_limit_acknowledged": True,
            },
        )
        no_ack = self.client.post(
            path,
            headers=self.headers,
            json={
                "expected_state_version": self.session["state_version"],
                "recovery_limit_acknowledged": False,
            },
        )
        saved = self.save()

        self.assertEqual(no_auth.status_code, 401)
        self.assertEqual(no_ack.status_code, 422)
        self.assertEqual(no_ack.json()["error"]["code"], "local_recovery_acknowledgement_required")
        self.assertEqual(saved.status_code, 200, saved.text)
        self.assertEqual(saved.json()["project"]["save_version"], 1)

    def test_list_exposes_only_metadata_and_database_contains_no_plaintext(self) -> None:
        saved = self.save().json()["project"]
        listed = self.client.get(
            "/api/saved-projects",
            headers={key: value for key, value in self.headers.items() if key != "x-csrf-token"},
        )

        self.assertEqual(listed.status_code, 200)
        self.assertEqual(listed.json()["projects"], [saved])
        response_text = listed.text
        self.assertNotIn(SYNTHETIC_JOB, response_text)
        self.assertNotIn(SYNTHETIC_RESUME, response_text)
        database_bytes = self.database_path.read_bytes()
        self.assertNotIn(SYNTHETIC_JOB.encode("utf-8"), database_bytes)
        self.assertNotIn(SYNTHETIC_RESUME.encode("utf-8"), database_bytes)

    def test_saved_project_opens_after_service_restart(self) -> None:
        saved = self.save().json()["project"]
        restarted_store = self.new_project_store()
        with self.new_client(restarted_store) as restarted:
            headers = self.bootstrap_headers(restarted)
            opened = restarted.post(
                f"/api/saved-projects/{saved['project_id']}/open",
                headers=headers,
                json={"expected_save_version": saved["save_version"]},
            )

        self.assertEqual(opened.status_code, 200, opened.text)
        body = opened.json()
        self.assertEqual(body["project"], saved)
        self.assertEqual(body["session"]["session_id"], self.session_id)
        self.assertEqual(body["session"]["materials"]["job_description"], SYNTHETIC_JOB)
        self.assertEqual(body["session"]["state_version"], self.session["state_version"] + 1)
        self.assertIn("本地加密项目恢复", body["session"]["trace"][-1]["message"])

    def test_open_does_not_overwrite_an_already_loaded_session(self) -> None:
        saved = self.save().json()["project"]
        before = self.client.get(
            f"/api/sessions/{self.session_id}",
            headers={key: value for key, value in self.headers.items() if key != "x-csrf-token"},
        ).json()["session"]
        opened = self.client.post(
            f"/api/saved-projects/{saved['project_id']}/open",
            headers=self.headers,
            json={"expected_save_version": saved["save_version"]},
        )
        after = self.client.get(
            f"/api/sessions/{self.session_id}",
            headers={key: value for key, value in self.headers.items() if key != "x-csrf-token"},
        ).json()["session"]

        self.assertEqual(opened.status_code, 409)
        self.assertEqual(opened.json()["error"]["code"], "session_already_loaded")
        self.assertEqual(after, before)

    def test_delete_requires_current_version_and_explicit_confirmation(self) -> None:
        saved = self.save().json()["project"]
        path = f"/api/saved-projects/{saved['project_id']}/delete"
        stale = self.client.post(
            path,
            headers=self.headers,
            json={"expected_save_version": saved["save_version"] + 1, "confirm_delete": True},
        )
        unconfirmed = self.client.post(
            path,
            headers=self.headers,
            json={"expected_save_version": saved["save_version"], "confirm_delete": False},
        )
        deleted = self.client.post(
            path,
            headers=self.headers,
            json={"expected_save_version": saved["save_version"], "confirm_delete": True},
        )
        missing_session = self.client.get(
            f"/api/sessions/{self.session_id}",
            headers={key: value for key, value in self.headers.items() if key != "x-csrf-token"},
        )

        self.assertEqual(stale.status_code, 409)
        self.assertEqual(unconfirmed.status_code, 422)
        self.assertEqual(deleted.status_code, 200, deleted.text)
        self.assertTrue(deleted.json()["key_destroyed"])
        self.assertTrue(deleted.json()["database_records_deleted"])
        self.assertEqual(missing_session.status_code, 404)
        self.assertEqual(self.project_store.list_projects(), [])


if __name__ == "__main__":
    unittest.main()

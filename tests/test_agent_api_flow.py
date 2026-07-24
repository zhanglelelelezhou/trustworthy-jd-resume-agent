from __future__ import annotations

import unittest

from fastapi.testclient import TestClient

from agent_service.api import create_app


ORIGIN = "http://127.0.0.1:5173"
HOST = "127.0.0.1:8000"
JOB = (
    "合成岗位：要求熟练使用 Python 和 FastAPI 开发 REST API；"
    "掌握 SQL；有单元测试经验优先。"
)
RESUME = (
    "合成候选人：使用 Python 与 FastAPI 开发课程管理 REST API，"
    "使用 SQLite 完成数据存储，并编写 unittest 单元测试。"
)


class AgentApiFlowTests(unittest.TestCase):
    def setUp(self) -> None:
        self.client = TestClient(
            create_app(),
            base_url="http://127.0.0.1:8000",
            client=("127.0.0.1", 52000),
        )
        boundary = {"host": HOST, "origin": ORIGIN}
        tokens = self.client.post("/api/bootstrap", headers=boundary, json={}).json()
        self.read_headers = {
            **boundary,
            "x-agent-session": tokens["session_token"],
        }
        self.write_headers = {
            **self.read_headers,
            "x-csrf-token": tokens["csrf_token"],
        }
        created = self.client.post(
            "/api/sessions",
            headers=self.write_headers,
            json={},
        )
        self.session = created.json()["session"]
        self.session_id = self.session["session_id"]

    def test_steps_one_to_three_reach_initial_match(self) -> None:
        requirements_response = self.client.post(
            f"/api/sessions/{self.session_id}/materials",
            headers=self.write_headers,
            json={
                "job_description": JOB,
                "resume_text": RESUME,
                "synthetic_acknowledged": True,
            },
        )
        self.assertEqual(requirements_response.status_code, 200)
        requirements_session = requirements_response.json()["session"]
        self.assertEqual(requirements_session["stage"], "requirements")
        self.assertEqual(requirements_session["run_status"], "waiting_user")
        requirements = requirements_session["requirements"]

        initial_match_response = self.client.post(
            f"/api/sessions/{self.session_id}/requirements/confirm",
            headers=self.write_headers,
            json={
                "requirement_version": requirements["version"],
                "accepted_requirement_ids": [
                    item["requirement_id"] for item in requirements["requirements"]
                ],
            },
        )

        self.assertEqual(initial_match_response.status_code, 200)
        result = initial_match_response.json()["session"]
        self.assertEqual(result["stage"], "initial_match")
        self.assertEqual(result["run_status"], "waiting_user")
        self.assertIsNotNone(result["evidence"])
        self.assertIsNotNone(result["matches"])
        self.assertIsNotNone(result["initial_score"])

    def test_confirm_before_materials_is_rejected_without_state_change(self) -> None:
        rejected = self.client.post(
            f"/api/sessions/{self.session_id}/requirements/confirm",
            headers=self.write_headers,
            json={
                "requirement_version": 1,
                "accepted_requirement_ids": ["req-not-created"],
            },
        )
        current = self.client.get(
            f"/api/sessions/{self.session_id}",
            headers=self.read_headers,
        ).json()["session"]

        self.assertEqual(rejected.status_code, 409)
        self.assertEqual(rejected.json()["error"]["code"], "requirements_missing")
        self.assertEqual(current["state_version"], self.session["state_version"])
        self.assertEqual(current["stage"], "materials")

    def test_real_material_acknowledgement_cannot_be_bypassed(self) -> None:
        rejected = self.client.post(
            f"/api/sessions/{self.session_id}/materials",
            headers=self.write_headers,
            json={
                "job_description": JOB,
                "resume_text": RESUME,
                "synthetic_acknowledged": False,
            },
        )

        self.assertEqual(rejected.status_code, 422)
        self.assertEqual(rejected.json()["error"]["code"], "synthetic_only")

    def test_whitespace_materials_are_contract_errors_not_server_errors(self) -> None:
        rejected = self.client.post(
            f"/api/sessions/{self.session_id}/materials",
            headers=self.write_headers,
            json={
                "job_description": " " * 30,
                "resume_text": " " * 30,
                "synthetic_acknowledged": True,
            },
        )

        self.assertEqual(rejected.status_code, 422)
        self.assertEqual(rejected.json()["error"]["code"], "request_invalid")


if __name__ == "__main__":
    unittest.main()

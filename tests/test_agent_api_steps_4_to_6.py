from __future__ import annotations

import unittest

from fastapi.testclient import TestClient

from agent_service.api import create_app


ORIGIN = "http://127.0.0.1:5173"
HOST = "127.0.0.1:8000"
JOB = "合成岗位：要求熟练使用 Python、FastAPI、Docker 和 Git；有单元测试经验优先。"
RESUME = "合成候选人：使用 Python 编写课程数据处理程序，并核对了合成数据输出。"


class AgentApiStepsFourToSixTests(unittest.TestCase):
    def setUp(self) -> None:
        self.client = TestClient(
            create_app(),
            base_url="http://127.0.0.1:8000",
            client=("127.0.0.1", 53000),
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
        created = self.post("/api/sessions")
        self.session_id = created["session_id"]

    def post(self, path: str, body: dict[str, object] | None = None) -> dict[str, object]:
        response = self.client.post(path, headers=self.write_headers, json=body or {})
        self.assertEqual(response.status_code, 200 if path != "/api/sessions" else 201)
        return response.json()["session"]

    def run_to_initial_match(self) -> dict[str, object]:
        requirements_ready = self.post(
            f"/api/sessions/{self.session_id}/materials",
            {
                "job_description": JOB,
                "resume_text": RESUME,
                "synthetic_acknowledged": True,
            },
        )
        requirements = requirements_ready["requirements"]
        assert isinstance(requirements, dict)
        requirement_items = requirements["requirements"]
        assert isinstance(requirement_items, list)
        return self.post(
            f"/api/sessions/{self.session_id}/requirements/confirm",
            {
                "requirement_version": requirements["version"],
                "accepted_requirement_ids": [
                    item["requirement_id"] for item in requirement_items
                ],
            },
        )

    @staticmethod
    def answer_body(question: dict[str, object]) -> dict[str, object]:
        return {
            "question_id": question["question_id"],
            "experience_level": "did",
            "raw_text": "我在合成课程项目中完成了对应任务、个人实现和本地测试。",
            "details": {
                "task": "完成合成课程项目任务",
                "actions": "编写实现并检查输入输出",
                "tools_or_methods": "使用对应技术和单元测试",
                "challenge": "定位合成输入与预期结果的差异",
                "result": "完成任务并通过本地测试",
                "decisions": "由我选择实现顺序和检查方法",
                "collaboration_boundaries": "由我完成实现，课程提供合成需求",
            },
        }

    def test_api_completes_steps_four_to_six_without_bypassing_confirmations(self) -> None:
        initial = self.run_to_initial_match()
        self.assertEqual(initial["stage"], "initial_match")

        current = self.post(
            f"/api/sessions/{self.session_id}/clarification/start"
        )
        for _ in range(2):
            clarification = current["clarification"]
            assert isinstance(clarification, dict)
            if clarification["completed"]:
                break
            question_sets = clarification["question_sets"]
            summaries = clarification["round_summaries"]
            assert isinstance(question_sets, list)
            assert isinstance(summaries, list)
            summarized_rounds = {summary["round_number"] for summary in summaries}
            active = next(
                item for item in question_sets
                if item["round_number"] not in summarized_rounds
            )
            current = self.post(
                f"/api/sessions/{self.session_id}/clarification/rounds",
                {
                    "question_set_version": active["version"],
                    "answers": [
                        self.answer_body(question) for question in active["questions"]
                    ],
                },
            )

        clarification = current["clarification"]
        assert isinstance(clarification, dict)
        self.assertTrue(clarification["completed"])
        self.assertIsNotNone(current["clarified_score"])

        planned = self.post(
            f"/api/sessions/{self.session_id}/optimization-plan/generate"
        )
        plan = planned["optimization_plan"]
        assert isinstance(plan, dict)
        actions = plan["actions"]
        assert isinstance(actions, list)
        self.assertGreater(len(actions), 0)

        decided = self.post(
            f"/api/sessions/{self.session_id}/optimization-plan/decisions",
            {
                "plan_version": plan["version"],
                "decisions": [
                    {"change_id": action["change_id"], "kind": "accepted"}
                    for action in actions
                ],
            },
        )
        ledger = decided["optimization_decisions"]
        assert isinstance(ledger, dict)
        self.assertFalse(ledger["locked"])

        locked = self.post(
            f"/api/sessions/{self.session_id}/optimization-plan/lock",
            {"plan_version": plan["version"]},
        )
        ledger = locked["optimization_decisions"]
        assert isinstance(ledger, dict)
        self.assertTrue(ledger["locked"])

        generated = self.post(
            f"/api/sessions/{self.session_id}/resume/generate"
        )

        self.assertEqual(generated["stage"], "resume_generation")
        self.assertEqual(generated["run_status"], "ready")
        self.assertEqual(len(generated["resume_drafts"]), 1)

        reviewed = self.post(
            f"/api/sessions/{self.session_id}/review/run"
        )
        self.assertEqual(reviewed["stage"], "review")
        self.assertEqual(reviewed["run_status"], "waiting_user")
        self.assertIsNone(reviewed["approved_resume_version"])
        self.assertIsNone(reviewed["final_output"])
        self.assertEqual(len(reviewed["defense_packs"]), 1)
        current_draft = reviewed["resume_drafts"][-1]
        current_review = reviewed["review_reports"][-1]
        current_pack = reviewed["defense_packs"][-1]
        finalized = self.post(
            f"/api/sessions/{self.session_id}/final-output/confirm",
            {
                "expected_state_version": reviewed["state_version"],
                "draft_id": current_draft["draft_id"],
                "draft_version": current_draft["version"],
                "review_id": current_review["review_id"],
                "defense_pack_id": current_pack["defense_pack_id"],
                "confirm_final_text": True,
            },
        )
        self.assertEqual(finalized["stage"], "final_output")
        self.assertEqual(finalized["run_status"], "completed")
        self.assertIsNotNone(finalized["approved_resume_version"])
        self.assertIsNotNone(finalized["final_output"])
        self.assertEqual(len(finalized["defense_packs"]), 1)

        pdf_response = self.client.post(
            f"/api/sessions/{self.session_id}/exports/pdf",
            headers=self.write_headers,
            json={
                "expected_state_version": finalized["state_version"],
                "draft_id": current_draft["draft_id"],
                "draft_version": current_draft["version"],
                "mode": "formal",
                "settings": {
                    "font_size_pt": 10.5,
                    "line_spacing": 1.45,
                    "margin_top_pt": 48,
                    "margin_right_pt": 48,
                    "margin_bottom_pt": 48,
                    "margin_left_pt": 48,
                },
            },
        )
        self.assertEqual(pdf_response.status_code, 200)
        self.assertEqual(pdf_response.headers["content-type"], "application/pdf")
        self.assertIn("agent-approved-resume", pdf_response.headers["content-disposition"])
        self.assertTrue(pdf_response.content.startswith(b"%PDF-"))

    def test_skipped_question_can_be_reopened_through_authenticated_api(self) -> None:
        self.run_to_initial_match()
        started = self.post(
            f"/api/sessions/{self.session_id}/clarification/start"
        )
        clarification = started["clarification"]
        assert isinstance(clarification, dict)
        question_set = clarification["question_sets"][0]
        questions = question_set["questions"]
        self.assertGreater(len(questions), 0)

        skipped = self.post(
            f"/api/sessions/{self.session_id}/clarification/rounds",
            {
                "question_set_version": question_set["version"],
                "answers": [],
                "skipped_question_ids": [
                    question["question_id"] for question in questions
                ],
            },
        )
        skipped_ledger = skipped["clarification"]
        assert isinstance(skipped_ledger, dict)
        self.assertTrue(skipped_ledger["completed"])
        self.assertEqual(skipped_ledger["answer_events"], [])
        self.assertEqual(skipped_ledger["validations"], [])

        question = questions[0]
        rejected = self.client.post(
            f"/api/sessions/{self.session_id}/clarification/questions/reopen",
            headers=self.read_headers,
            json={
                "expected_state_version": skipped["state_version"],
                "question_id": question["question_id"],
            },
        )
        after_rejection = self.client.get(
            f"/api/sessions/{self.session_id}",
            headers=self.read_headers,
        ).json()["session"]
        self.assertEqual(rejected.status_code, 403)
        self.assertEqual(rejected.json()["error"]["code"], "csrf_rejected")
        self.assertEqual(after_rejection["state_version"], skipped["state_version"])

        reopened = self.post(
            f"/api/sessions/{self.session_id}/clarification/questions/reopen",
            {
                "expected_state_version": skipped["state_version"],
                "question_id": question["question_id"],
            },
        )
        reopened_ledger = reopened["clarification"]
        assert isinstance(reopened_ledger, dict)
        self.assertFalse(reopened_ledger["completed"])
        self.assertEqual(
            reopened_ledger["disposition_events"][-1]["kind"],
            "reopened",
        )

        completed = self.post(
            (
                f"/api/sessions/{self.session_id}/clarification/questions/"
                "reopened-answer"
            ),
            {
                "expected_state_version": reopened["state_version"],
                "answer": self.answer_body(question),
            },
        )
        completed_ledger = completed["clarification"]
        assert isinstance(completed_ledger, dict)
        self.assertTrue(completed_ledger["completed"])
        self.assertEqual(
            [
                event["kind"]
                for event in completed_ledger["disposition_events"]
                if event["question_id"] == question["question_id"]
            ],
            ["skipped", "reopened", "answered"],
        )

    def test_finalization_cannot_skip_clarification_plan_and_draft(self) -> None:
        before = self.run_to_initial_match()
        response = self.client.post(
            f"/api/sessions/{self.session_id}/review/run",
            headers=self.write_headers,
            json={},
        )
        after = self.client.get(
            f"/api/sessions/{self.session_id}",
            headers=self.read_headers,
        ).json()["session"]

        self.assertEqual(response.status_code, 409)
        self.assertEqual(response.json()["error"]["code"], "invalid_transition")
        self.assertEqual(after["state_version"], before["state_version"])
        self.assertEqual(after["stage"], "initial_match")

    def test_new_state_transition_routes_require_request_level_csrf(self) -> None:
        before = self.run_to_initial_match()
        response = self.client.post(
            f"/api/sessions/{self.session_id}/clarification/start",
            headers=self.read_headers,
            json={},
        )
        after = self.client.get(
            f"/api/sessions/{self.session_id}",
            headers=self.read_headers,
        ).json()["session"]

        self.assertEqual(response.status_code, 403)
        self.assertEqual(response.json()["error"]["code"], "csrf_rejected")
        self.assertEqual(after["state_version"], before["state_version"])
        self.assertIsNone(after["clarification"])


if __name__ == "__main__":
    unittest.main()

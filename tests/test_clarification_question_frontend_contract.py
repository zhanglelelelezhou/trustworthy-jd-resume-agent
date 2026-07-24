from __future__ import annotations

import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class ClarificationQuestionFrontendContractTests(unittest.TestCase):
    def test_page_explains_budget_information_gain_and_example_boundary(self) -> None:
        page = (ROOT / "src" / "views" / "AgentM1.vue").read_text(
            encoding="utf-8"
        )

        self.assertIn("本轮问题预算", page)
        self.assertIn("预计信息增益", page)
        self.assertIn("minimum_information_gain", page)
        self.assertIn("stopping_suggestion", page)
        self.assertIn("例子只是回忆提示，不会自动成为你的证据", page)

    def test_frontend_uses_backend_policy_and_never_computes_question_priority(self) -> None:
        page = (ROOT / "src" / "views" / "AgentM1.vue").read_text(
            encoding="utf-8"
        )
        types = (ROOT / "src" / "types" / "agent.ts").read_text(
            encoding="utf-8"
        )

        self.assertIn("clarification_policy_version", page)
        self.assertIn("estimated_information_gain", types)
        self.assertIn("history_index_sha256", types)
        self.assertNotIn("function estimateInformationGain", page)
        self.assertNotIn("function rankClarification", page)

    def test_skip_and_reopen_are_explicit_user_intents(self) -> None:
        page = (ROOT / "src" / "views" / "AgentM1.vue").read_text(
            encoding="utf-8"
        )
        client = (ROOT / "src" / "services" / "agent.ts").read_text(
            encoding="utf-8"
        )
        types = (ROOT / "src" / "types" / "agent.ts").read_text(
            encoding="utf-8"
        )

        self.assertIn("暂时跳过这个可选问题", page)
        self.assertIn("不代表不会、没有经历或不满足要求", page)
        self.assertIn("重新打开并补答", page)
        self.assertIn("skipped_question_ids", client)
        self.assertIn("/clarification/questions/reopen", client)
        self.assertIn("/clarification/questions/reopened-answer", client)
        self.assertIn("disposition_events", types)


if __name__ == "__main__":
    unittest.main()

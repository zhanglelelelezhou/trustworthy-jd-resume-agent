from __future__ import annotations

import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class M25FrontendContractTests(unittest.TestCase):
    def test_client_exposes_only_bounded_state_transition_commands(self) -> None:
        client = (ROOT / "src" / "services" / "agent.ts").read_text(encoding="utf-8")

        expected_paths = {
            "/clarification/start",
            "/clarification/rounds",
            "/clarification/questions/reopen",
            "/clarification/questions/reopened-answer",
            "/optimization-plan/generate",
            "/optimization-plan/decisions",
            "/optimization-plan/lock",
            "/resume/generate",
            "/resume/edit",
            "/review/run",
            "/review/defense-pack/retry",
            "/final-output/confirm",
            "/exports/pdf",
        }
        for path in expected_paths:
            self.assertIn(path, client)
        self.assertNotIn("localStorage", client)
        self.assertNotIn("sessionStorage", client)

    def test_page_renders_six_steps_and_keeps_confirmations_explicit(self) -> None:
        page = (ROOT / "src" / "views" / "AgentM1.vue").read_text(encoding="utf-8")

        for label in (
            "提交材料",
            "确认岗位要求",
            "查看初始匹配",
            "交互式补证据",
            "确认优化方案",
            "最终输出",
        ):
            self.assertIn(label, page)
        self.assertIn("submitCurrentClarificationRound", page)
        self.assertIn("锁定完整方案版本", page)
        self.assertIn("ApprovedResumeVersion", page)
        self.assertIn("我已核对并确认当前全部文字可作为正式版本", page)
        self.assertIn("未复审", page)
        self.assertIn("文字层 A4 PDF", page)
        self.assertIn("自动返修一次", page)
        self.assertIn("面试应答包", page)
        self.assertNotIn("localStorage", page)

    def test_page_displays_backend_review_and_source_bound_output(self) -> None:
        page = (ROOT / "src" / "views" / "AgentM1.vue").read_text(encoding="utf-8")

        self.assertIn("latestReview.rule_metrics.traceable_claim_ratio", page)
        self.assertIn("finding.anchored_text", page)
        self.assertIn("currentDraft.modification_records", page)
        self.assertIn("item.source_ids", page)
        self.assertIn("session?.run_status === 'waiting_user'", page)
        self.assertIn("session?.run_status === 'blocked'", page)


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class SingleCaseQuestionsNodeFrontendContractTests(unittest.TestCase):
    def test_questions_node_preflight_and_guarded_execution_are_wired(self) -> None:
        types = (ROOT / "src" / "types" / "agent.ts").read_text(
            encoding="utf-8"
        )
        service = (ROOT / "src" / "services" / "agent.ts").read_text(
            encoding="utf-8"
        )
        view = (ROOT / "src" / "views" / "AgentM1.vue").read_text(
            encoding="utf-8"
        )
        api = (ROOT / "agent_service" / "api.py").read_text(
            encoding="utf-8"
        )

        self.assertIn("export interface SingleCaseQuestionsNodePreflight", types)
        self.assertIn("single_case_questions_node_preflight_available", types)
        self.assertIn("single-case-questions-node/preflight", service)
        self.assertIn("single-case-questions-node/preflight", api)
        self.assertIn("SingleCaseQuestionsNodeExecutionPreview", types)
        self.assertIn("SingleCaseQuestionsNodeRunResult", types)
        self.assertIn("single-case-questions-node/execute/prepare", service)
        self.assertIn("single-case-questions-node/execute/run", service)
        self.assertIn("single-case-questions-node/execute/prepare", api)
        self.assertIn("single-case-questions-node/execute/run", api)
        self.assertIn(
            "export interface SingleCaseFirstAnswerPreflight",
            types,
        )
        self.assertIn(
            "single_case_first_answer_preflight_available",
            types,
        )
        self.assertIn("single-case-first-answer/preflight", service)
        self.assertIn("single-case-first-answer/preflight", api)
        self.assertIn("第 5 节点问题生成真实执行预检", view)
        self.assertIn("模型未来只负责问题措辞", view)
        self.assertIn("证据片段、JD/简历原文、聊天历史、评分上下文", view)
        self.assertIn("执行入口仍关闭", view)
        self.assertIn("第 5 节点一次性真实执行", view)
        self.assertIn("模型只写问题措辞；本地代码负责缺口选择", view)
        self.assertIn("失败不自动重试，也不执行第 6 节点", view)
        self.assertIn("第一个回答停靠点", view)
        self.assertIn("固定合成回答（不代表你的真实经历）", view)


if __name__ == "__main__":
    unittest.main()

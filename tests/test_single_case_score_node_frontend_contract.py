from __future__ import annotations

import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class SingleCaseScoreNodeFrontendContractTests(unittest.TestCase):
    def test_score_node_contract_is_wired_end_to_end(self) -> None:
        types = (ROOT / "src" / "types" / "agent.ts").read_text(encoding="utf-8")
        service = (ROOT / "src" / "services" / "agent.ts").read_text(encoding="utf-8")
        view = (ROOT / "src" / "views" / "AgentM1.vue").read_text(encoding="utf-8")
        api = (ROOT / "agent_service" / "api.py").read_text(encoding="utf-8")

        self.assertIn("export interface SingleCaseScoreNodeExecutionPreview", types)
        self.assertIn("export interface SingleCaseScoreNodeRunResult", types)
        self.assertIn("single_case_score_node_execution_available", types)
        self.assertIn("single-case-score-node/prepare", service)
        self.assertIn("single-case-score-node/run", service)
        self.assertIn("single-case-score-node/prepare", api)
        self.assertIn("single-case-score-node/run", api)
        self.assertIn("第 4 节点确定性评分", view)
        self.assertIn("查看 {{ providerSingleCaseScoreNodePreview.score.contributions.length }} 项可追溯评分贡献", view)
        self.assertIn("不调用模型、不联网、不产生费用", view)


if __name__ == "__main__":
    unittest.main()

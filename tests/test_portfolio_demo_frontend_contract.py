from __future__ import annotations

import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class PortfolioDemoFrontendContractTests(unittest.TestCase):
    def setUp(self) -> None:
        self.page = (ROOT / "src" / "views" / "PortfolioDemo.vue").read_text(
            encoding="utf-8"
        )
        self.router = (ROOT / "src" / "router" / "index.ts").read_text(
            encoding="utf-8"
        )

    def test_demo_is_the_default_public_entry(self) -> None:
        self.assertIn("path: '/demo'", self.router)
        self.assertIn("PortfolioDemo.vue", self.router)
        self.assertIn("redirect: '/demo'", self.router)
        self.assertIn("path: '/agent'", self.router)

    def test_demo_is_static_and_does_not_load_agent_or_provider_state(self) -> None:
        self.assertIn('data-demo-safe="true"', self.page)
        self.assertIn("不连接后端、不读取凭证、不调用模型", self.page)
        self.assertNotIn("../services/agent", self.page)
        self.assertNotIn("fetch(", self.page)
        self.assertNotIn("getBailianSetupStatus", self.page)
        self.assertNotIn("workspace_id", self.page)
        self.assertNotIn("api_key", self.page)

    def test_demo_keeps_completion_boundary_visible(self) -> None:
        self.assertIn("前 5 个节点已提交", self.page)
        self.assertIn("4 次模型调用 + 1 次本地评分", self.page)
        self.assertIn("第 6–22 节点", self.page)
        self.assertIn("仍未开放", self.page)


if __name__ == "__main__":
    unittest.main()

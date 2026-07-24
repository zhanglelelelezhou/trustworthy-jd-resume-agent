from __future__ import annotations

import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class SingleNodeCanaryFrontendContractTests(unittest.TestCase):
    def test_page_exposes_read_only_canary_preflight(self) -> None:
        page = (ROOT / "src" / "views" / "AgentM1.vue").read_text(
            encoding="utf-8"
        )
        self.assertIn(
            "真实单节点金丝雀 Prompt / 隐私 / 费用预检",
            page,
        )
        self.assertIn("生成单节点金丝雀预检（不联网）", page)
        self.assertIn("实际费用必须等待 Provider usage", page)
        self.assertIn("金丝雀只读确认计划不能被执行入口消费", page)
        self.assertIn("不会把结果提交到 Agent 状态", page)

    def test_types_and_service_keep_canary_non_executable(self) -> None:
        types = (ROOT / "src" / "types" / "agent.ts").read_text(
            encoding="utf-8"
        )
        service = (ROOT / "src" / "services" / "agent.ts").read_text(
            encoding="utf-8"
        )
        self.assertIn("export interface SingleNodeCanaryPreview", types)
        self.assertIn("request_audit_written: false", types)
        self.assertIn("budget_reservation_created: false", types)
        self.assertIn("network_called: false", types)
        self.assertIn("model_called: false", types)
        self.assertIn("execution_endpoint_available: false", types)
        self.assertIn("canary_result_state_commit_enabled: false", types)
        self.assertIn(
            "/api/provider-setup/eval/synthetic-six-step/single-node-canary-preview",
            service,
        )
        self.assertIn("prepareSingleNodeCanaryPreview", service)


if __name__ == "__main__":
    unittest.main()

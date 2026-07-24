from __future__ import annotations

import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class SingleNodeCanaryExecutionFrontendContractTests(unittest.TestCase):
    def test_page_requires_a_separate_explicit_billable_confirmation(self) -> None:
        page = (ROOT / "src" / "views" / "AgentM1.vue").read_text(
            encoding="utf-8"
        )
        self.assertIn(
            "一次性真实模型单节点金丝雀执行",
            page,
        )
        self.assertIn("生成一次性金丝雀执行确认（不联网）", page)
        self.assertIn("最终确认并执行 1 次真实模型调用", page)
        self.assertIn("不自动重试", page)
        self.assertIn("不含真实材料或锁定集", page)
        self.assertIn("Agent 状态提交 0", page)
        self.assertIn("下一图节点执行 0", page)

    def test_types_and_service_bind_single_use_execution_contract(self) -> None:
        types = (ROOT / "src" / "types" / "agent.ts").read_text(
            encoding="utf-8"
        )
        service = (ROOT / "src" / "services" / "agent.ts").read_text(
            encoding="utf-8"
        )
        self.assertIn("export interface SingleNodeCanaryExecutionPreview", types)
        self.assertIn("automatic_retry_enabled: false", types)
        self.assertIn("agent_state_committed: false", types)
        self.assertIn("next_graph_node_executed: false", types)
        self.assertIn(
            "/api/provider-setup/eval/synthetic-six-step/single-node-canary/prepare",
            service,
        )
        self.assertIn(
            "/api/provider-setup/eval/synthetic-six-step/single-node-canary/run",
            service,
        )
        self.assertIn("confirm_exact_visible_payload: true", service)
        self.assertIn("confirm_single_billable_synthetic_call: true", service)
        self.assertIn("confirm_no_automatic_retry: true", service)


if __name__ == "__main__":
    unittest.main()

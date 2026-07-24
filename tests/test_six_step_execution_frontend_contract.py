from __future__ import annotations

import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class SixStepExecutionFrontendContractTests(unittest.TestCase):
    def test_page_exposes_offline_envelope_without_run_button(self) -> None:
        page = (ROOT / "src" / "views" / "AgentM1.vue").read_text(
            encoding="utf-8"
        )
        self.assertIn("六步端到端 Eval 分片、费用与恢复合同 / 离线预检", page)
        self.assertIn("生成角色分片执行信封预检", page)
        self.assertIn("持久账本只保存哈希、状态与费用", page)
        self.assertIn("本切片未签发令牌", page)
        self.assertIn("当前仍没有“执行”按钮", page)
        self.assertNotIn("executeSixStepExecutionEnvelope", page)

    def test_types_and_service_keep_preview_non_executable(self) -> None:
        types = (ROOT / "src" / "types" / "agent.ts").read_text(
            encoding="utf-8"
        )
        service = (ROOT / "src" / "services" / "agent.ts").read_text(
            encoding="utf-8"
        )
        self.assertIn("export interface SyntheticSixStepExecutionEnvelopePreview", types)
        self.assertIn("maximum_model_calls_selected_shard: 76", types)
        self.assertIn("preview_created_budget_reservation: false", types)
        self.assertIn("network_called: false", types)
        self.assertIn("execution_enabled: false", types)
        self.assertIn(
            "/api/provider-setup/eval/synthetic-six-step/execution-envelope-preview",
            service,
        )
        self.assertNotIn(
            "/api/provider-setup/eval/synthetic-six-step/run",
            service,
        )


if __name__ == "__main__":
    unittest.main()

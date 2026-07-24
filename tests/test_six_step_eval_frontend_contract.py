from __future__ import annotations

import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class SixStepEvalFrontendContractTests(unittest.TestCase):
    def test_page_exposes_contract_preview_without_execution_button(self) -> None:
        page = (ROOT / "src" / "views" / "AgentM1.vue").read_text(
            encoding="utf-8"
        )

        self.assertIn("合成六步端到端真实模型 Eval 合同 / 离线预检", page)
        self.assertIn("生成六步端到端 Eval 合同预检", page)
        self.assertIn("24 个校准案例", page)
        self.assertIn("模型不能提交 Agent 状态", page)
        self.assertIn("当前没有“执行”按钮", page)
        self.assertNotIn("@click=\"executeSixStepEval", page)

    def test_types_keep_preview_synthetic_offline_and_non_executable(self) -> None:
        types = (ROOT / "src" / "types" / "agent.ts").read_text(
            encoding="utf-8"
        )
        service = (ROOT / "src" / "services" / "agent.ts").read_text(
            encoding="utf-8"
        )

        self.assertIn("export interface SyntheticSixStepEvalContractPreview", types)
        self.assertIn("calibration_case_count: 24", types)
        self.assertIn("locked_case_count: 0", types)
        self.assertIn("real_material_included: false", types)
        self.assertIn("network_called: false", types)
        self.assertIn("execution_enabled: false", types)
        self.assertIn(
            "/api/provider-setup/eval/synthetic-six-step/contract-preview",
            service,
        )
        self.assertNotIn(
            "/api/provider-setup/eval/synthetic-six-step/run",
            service,
        )


if __name__ == "__main__":
    unittest.main()

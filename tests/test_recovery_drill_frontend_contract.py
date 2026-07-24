from __future__ import annotations

import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class RecoveryDrillFrontendContractTests(unittest.TestCase):
    def test_page_exposes_local_recovery_drill_without_model_execution(self) -> None:
        page = (ROOT / "src" / "views" / "AgentM1.vue").read_text(
            encoding="utf-8"
        )
        self.assertIn("加密合成状态制品与节点检查点 / 本地恢复演练", page)
        self.assertIn("运行本地加密恢复演练（不联网）", page)
        self.assertIn("已完成并禁止重调", page)
        self.assertIn("正式 Eval 账本和正式恢复制品库均未改变", page)
        self.assertIn("当前端到端真实模型执行仍关闭", page)

    def test_types_and_service_keep_drill_offline_and_zero_cost(self) -> None:
        types = (ROOT / "src" / "types" / "agent.ts").read_text(
            encoding="utf-8"
        )
        service = (ROOT / "src" / "services" / "agent.ts").read_text(
            encoding="utf-8"
        )
        self.assertIn("export interface SyntheticSixStepRecoveryDrillResult", types)
        self.assertIn("production_eval_ledger_changed: false", types)
        self.assertIn("budget_reservation_created: false", types)
        self.assertIn("network_called: false", types)
        self.assertIn("model_called: false", types)
        self.assertIn("actual_cost_yuan: 0", types)
        self.assertIn(
            "/api/provider-setup/eval/synthetic-six-step/recovery-drill",
            service,
        )
        self.assertNotIn(
            "/api/provider-setup/eval/synthetic-six-step/recovery-drill/run",
            service,
        )


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class NodeTransactionFrontendContractTests(unittest.TestCase):
    def test_page_exposes_offline_transaction_recovery_drill(self) -> None:
        page = (ROOT / "src" / "views" / "AgentM1.vue").read_text(
            encoding="utf-8"
        )
        self.assertIn(
            "单节点事务、预算结算与崩溃恢复演练",
            page,
        )
        self.assertIn("运行事务/预算/崩溃恢复演练（不联网）", page)
        self.assertIn("成功响应先加密暂存", page)
        self.assertIn("预留和结算都是隔离账本中的模拟金额", page)
        self.assertIn("真实端点仍然关闭", page)

    def test_types_and_service_keep_transaction_drill_offline(self) -> None:
        types = (ROOT / "src" / "types" / "agent.ts").read_text(
            encoding="utf-8"
        )
        service = (ROOT / "src" / "services" / "agent.ts").read_text(
            encoding="utf-8"
        )
        self.assertIn(
            "export interface SyntheticNodeTransactionDrillResult",
            types,
        )
        self.assertIn("unknown_result_status: 'uncertain'", types)
        self.assertIn("budget_commit_idempotent: true", types)
        self.assertIn("production_budget_changed: false", types)
        self.assertIn("external_actual_cost_yuan: 0", types)
        self.assertIn("real_model_execution_enabled: false", types)
        self.assertIn(
            "/api/provider-setup/eval/synthetic-six-step/node-transaction-drill",
            service,
        )


if __name__ == "__main__":
    unittest.main()

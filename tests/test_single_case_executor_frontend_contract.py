from __future__ import annotations

import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class SingleCaseExecutorFrontendContractTests(unittest.TestCase):
    def test_page_exposes_offline_pause_resume_executor_drill(self) -> None:
        page = (ROOT / "src" / "views" / "AgentM1.vue").read_text(
            encoding="utf-8"
        )
        self.assertIn("单案例逐节点执行器 / 暂停与继续演练", page)
        self.assertIn("运行单案例暂停/继续演练（不联网）", page)
        self.assertIn("每条命令最多提交一个节点", page)
        self.assertIn("只有显式继续后才推进", page)
        self.assertIn("真实模型端到端执行仍关闭", page)

    def test_types_and_service_keep_executor_drill_offline(self) -> None:
        types = (ROOT / "src" / "types" / "agent.ts").read_text(
            encoding="utf-8"
        )
        service = (ROOT / "src" / "services" / "agent.ts").read_text(
            encoding="utf-8"
        )
        self.assertIn(
            "export interface SyntheticSingleCaseExecutorDrillResult",
            types,
        )
        self.assertIn("automatic_retry_count: 0", types)
        self.assertIn("network_called: false", types)
        self.assertIn("model_called: false", types)
        self.assertIn("real_model_execution_enabled: false", types)
        self.assertIn(
            "/api/provider-setup/eval/synthetic-six-step/executor-drill",
            service,
        )
        self.assertNotIn(
            "/api/provider-setup/eval/synthetic-six-step/executor-drill/run",
            service,
        )


if __name__ == "__main__":
    unittest.main()

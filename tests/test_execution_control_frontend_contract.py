from __future__ import annotations

import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class ExecutionControlFrontendContractTests(unittest.TestCase):
    def test_page_exposes_offline_token_and_unknown_result_drill(self) -> None:
        page = (ROOT / "src" / "views" / "AgentM1.vue").read_text(
            encoding="utf-8"
        )
        self.assertIn(
            "一次性执行令牌与调用意图 / 未知结果裁决演练",
            page,
        )
        self.assertIn("运行令牌/并发/未知结果裁决演练（不联网）", page)
        self.assertIn("两个并发提交只能有一个取得执行权", page)
        self.assertIn("Provider 未发送证据还必须通过独立验证器", page)
        self.assertIn("真实模型端到端执行仍关闭", page)

    def test_types_and_service_keep_control_drill_offline(self) -> None:
        types = (ROOT / "src" / "types" / "agent.ts").read_text(
            encoding="utf-8"
        )
        service = (ROOT / "src" / "services" / "agent.ts").read_text(
            encoding="utf-8"
        )
        self.assertIn(
            "export interface SyntheticNodeExecutionControlDrillResult",
            types,
        )
        self.assertIn("automatic_retry_count: 0", types)
        self.assertIn("raw_execution_token_not_persisted: true", types)
        self.assertIn("provider_no_send_evidence_verified: true", types)
        self.assertIn("network_called: false", types)
        self.assertIn("model_called: false", types)
        self.assertIn("real_model_execution_enabled: false", types)
        self.assertIn(
            "/api/provider-setup/eval/synthetic-six-step/execution-control-drill",
            service,
        )


if __name__ == "__main__":
    unittest.main()

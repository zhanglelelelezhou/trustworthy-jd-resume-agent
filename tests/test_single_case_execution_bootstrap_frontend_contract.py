from __future__ import annotations

import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class SingleCaseExecutionBootstrapFrontendContractTests(unittest.TestCase):
    def test_page_exposes_read_only_checkpoint_handoff(self) -> None:
        page = (ROOT / "src" / "views" / "AgentM1.vue").read_text(
            encoding="utf-8"
        )

        self.assertIn(
            "单案例逐节点执行器检查点接力预检",
            page,
        )
        self.assertIn("生成检查点接力预检（不联网）", page)
        self.assertIn("检查点接力预检未完成", page)
        self.assertIn("providerSingleCaseExecutionBootstrapError", page)
        self.assertIn("页面不包含首节点模型原文", page)
        self.assertIn("正式检查点导入 0", page)
        self.assertIn("执行令牌 0", page)
        self.assertIn("执行入口关闭", page)
        self.assertIn("工具案例不能直接冒充六步场景", page)
        self.assertNotIn("runSingleCaseExecutionBootstrap", page)

    def test_types_and_api_keep_execution_endpoint_closed(self) -> None:
        types = (ROOT / "src" / "types" / "agent.ts").read_text(
            encoding="utf-8"
        )
        service = (ROOT / "src" / "services" / "agent.ts").read_text(
            encoding="utf-8"
        )
        api = (ROOT / "agent_service" / "api.py").read_text(
            encoding="utf-8"
        )

        self.assertIn(
            "export interface SingleCaseExecutionBootstrapPreview",
            types,
        )
        self.assertIn("checkpoint_import_performed: false", types)
        self.assertIn("direct_cross_case_adoption_forbidden: true", types)
        self.assertIn("execution_token_issued: false", types)
        self.assertIn("execution_endpoint_available: false", types)
        endpoint = "single-case-execution-bootstrap-preview"
        self.assertIn(endpoint, service)
        self.assertIn(endpoint, api)
        self.assertNotIn("single-case-execution-bootstrap/run", service)
        self.assertNotIn("single-case-execution-bootstrap/run", api)


if __name__ == "__main__":
    unittest.main()

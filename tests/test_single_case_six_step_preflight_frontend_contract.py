from __future__ import annotations

import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class SingleCaseSixStepPreflightFrontendContractTests(unittest.TestCase):
    def test_page_exposes_read_only_single_case_preflight(self) -> None:
        page = (ROOT / "src" / "views" / "AgentM1.vue").read_text(
            encoding="utf-8"
        )
        self.assertIn(
            "单个合成案例完整六步真实执行预检",
            page,
        )
        self.assertIn("生成单案例六步真实执行预检（不联网）", page)
        self.assertIn("预计 {{ providerSingleCaseSixStepPreflight.minimum_model_call_count }}–{{ providerSingleCaseSixStepPreflight.maximum_model_call_count }} 次模型调用", page)
        self.assertIn("Gold 状态仍为 Mentor 预标注、待人工确认", page)
        self.assertIn("查看 22 个节点的 Context、依赖和费用上限", page)
        self.assertIn("执行令牌 0 · 执行入口关闭", page)
        self.assertNotIn("执行单案例六步真实模型", page)

    def test_types_and_service_keep_preflight_non_executable(self) -> None:
        types = (ROOT / "src" / "types" / "agent.ts").read_text(
            encoding="utf-8"
        )
        service = (ROOT / "src" / "services" / "agent.ts").read_text(
            encoding="utf-8"
        )
        self.assertIn("export interface SingleCaseSixStepLivePreflight", types)
        self.assertIn("execution_token_issued: false", types)
        self.assertIn("execution_endpoint_available: false", types)
        self.assertIn("downstream_prompts_must_be_materialized_just_in_time: true", types)
        self.assertIn(
            "/api/provider-setup/eval/synthetic-six-step/single-case-live-preflight",
            service,
        )
        self.assertNotIn("single-case-live-run", service)


if __name__ == "__main__":
    unittest.main()

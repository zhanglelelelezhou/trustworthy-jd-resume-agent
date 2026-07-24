from __future__ import annotations

import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class SingleCaseNextNodeFrontendContractTests(unittest.TestCase):
    def test_page_keeps_read_only_preview_and_billable_run_separate(self) -> None:
        page = (ROOT / "src" / "views" / "AgentM1.vue").read_text(
            encoding="utf-8"
        )

        self.assertIn("第 2 节点一次性真实执行", page)
        self.assertIn("第一步：生成第 2 节点真实执行预检（不联网）", page)
        self.assertIn("查看将发送的完整合成简历", page)
        self.assertIn("查看当前输出合同 / Prompt", page)
        self.assertIn("确认只调用第 2 节点一次", page)
        self.assertIn("执行第 2 节点 1 次真实模型调用", page)
        self.assertIn("失败不自动重试，也不执行第 3 节点", page)

    def test_client_sends_every_visible_binding_and_all_confirmations(self) -> None:
        types = (ROOT / "src" / "types" / "agent.ts").read_text(
            encoding="utf-8"
        )
        service = (ROOT / "src" / "services" / "agent.ts").read_text(
            encoding="utf-8"
        )
        api = (ROOT / "agent_service" / "api.py").read_text(
            encoding="utf-8"
        )

        self.assertIn("export interface SingleCaseNextNodeExecutionPreview", types)
        self.assertIn("export interface SingleCaseNextNodeRunResult", types)
        self.assertIn("single-case-next-node/prepare", service)
        self.assertIn("single-case-next-node/run", service)
        self.assertIn("single-case-next-node/prepare", api)
        self.assertIn("single-case-next-node/run", api)
        self.assertIn("confirm_exact_visible_synthetic_payload: true", service)
        self.assertIn("confirm_single_billable_model_call: true", service)
        self.assertIn("confirm_semantic_eval_before_commit: true", service)
        self.assertIn("confirm_no_automatic_retry_or_next_node: true", service)


if __name__ == "__main__":
    unittest.main()

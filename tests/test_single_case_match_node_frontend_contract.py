from __future__ import annotations

import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class SingleCaseMatchNodeFrontendContractTests(unittest.TestCase):
    def test_page_separates_projection_preview_from_billable_execution(self) -> None:
        page = (ROOT / "src" / "views" / "AgentM1.vue").read_text(
            encoding="utf-8"
        )

        self.assertIn("第 3 节点受信任投影", page)
        self.assertIn("生成第 3 节点真实执行预检（不联网）", page)
        self.assertIn("查看将发送的结构化岗位要求", page)
        self.assertIn("查看将发送的结构化简历证据", page)
        self.assertIn("模型原文不出现在页面中", page)
        self.assertIn("确认只调用第 3 节点一次", page)
        self.assertIn("执行第 3 节点 1 次真实模型调用", page)
        self.assertIn("不执行确定性评分节点", page)

    def test_client_binds_projection_checkpoint_and_confirmations(self) -> None:
        types = (ROOT / "src" / "types" / "agent.ts").read_text(
            encoding="utf-8"
        )
        service = (ROOT / "src" / "services" / "agent.ts").read_text(
            encoding="utf-8"
        )
        api = (ROOT / "agent_service" / "api.py").read_text(
            encoding="utf-8"
        )

        self.assertIn("export interface SingleCaseMatchNodeExecutionPreview", types)
        self.assertIn("export interface SingleCaseMatchNodeRunResult", types)
        self.assertIn("single-case-match-node/prepare", service)
        self.assertIn("single-case-match-node/run", service)
        self.assertIn("single-case-match-node/prepare", api)
        self.assertIn("single-case-match-node/run", api)
        self.assertIn("trusted_projection_sha256", service)
        self.assertIn("upstream_requirements_object_sha256", service)
        self.assertIn("upstream_evidence_object_sha256", service)
        self.assertIn("confirm_exact_visible_structured_payload: true", service)
        self.assertIn("confirm_single_billable_model_call: true", service)
        self.assertIn("confirm_semantic_eval_before_commit: true", service)
        self.assertIn("confirm_no_automatic_retry_or_next_node: true", service)


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class SingleCaseCheckpointHandoffFrontendContractTests(unittest.TestCase):
    def test_page_requires_explicit_local_handoff_confirmation(self) -> None:
        page = (ROOT / "src" / "views" / "AgentM1.vue").read_text(
            encoding="utf-8"
        )

        self.assertIn("受控重绑定、正式检查点导入与第 2 节点确认", page)
        self.assertIn("我确认执行受控跨案例重绑定", page)
        self.assertIn("导入检查点并签发第 2 节点令牌（不调用模型）", page)
        self.assertIn("执行意图 0", page)
        self.assertIn("第 2 节点执行 0", page)
        self.assertIn("原文不持久化也不显示", page)
        self.assertNotIn(
            "execution_confirmation.execution_token }}",
            page,
        )

    def test_api_exposes_handoff_commit_as_separate_boundary(self) -> None:
        types = (ROOT / "src" / "types" / "agent.ts").read_text(
            encoding="utf-8"
        )
        service = (ROOT / "src" / "services" / "agent.ts").read_text(
            encoding="utf-8"
        )
        api = (ROOT / "agent_service" / "api.py").read_text(
            encoding="utf-8"
        )

        self.assertIn("export interface SingleCaseCheckpointHandoffResult", types)
        self.assertIn("checkpoint_rebound_and_encrypted: true", types)
        self.assertIn("execution_intent_recorded: false", types)
        self.assertIn("next_node_executed: false", types)
        endpoint = "single-case-checkpoint-handoff/commit"
        self.assertIn(endpoint, service)
        self.assertIn(endpoint, api)


if __name__ == "__main__":
    unittest.main()

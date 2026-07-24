from __future__ import annotations

import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class ComponentCertificationFrontendContractTests(unittest.TestCase):
    def test_page_distinguishes_component_pass_from_system_go(self) -> None:
        page = (ROOT / "src" / "views" / "AgentM1.vue").read_text(
            encoding="utf-8"
        )

        self.assertIn("九工具认证清单与系统级 Go/No-Go 审计", page)
        self.assertIn("已认证 {{ providerSetup.component_certification", page)
        self.assertIn("正式业务模型运行时：No-Go", page)
        self.assertIn("真实材料：No-Go", page)
        self.assertIn("合成六步端到端真实模型 Eval", page)
        self.assertIn("查看九工具逐项认证证据", page)
        self.assertNotIn("@click=\"executeComponentCertification", page)

    def test_types_keep_audit_read_only_and_fail_closed(self) -> None:
        types = (ROOT / "src" / "types" / "agent.ts").read_text(
            encoding="utf-8"
        )

        self.assertIn("export interface ComponentCertificationAudit", types)
        self.assertIn("component_gate: 'pass' | 'no_go'", types)
        self.assertIn("business_runtime_gate: 'no_go'", types)
        self.assertIn("real_material_gate: 'no_go'", types)
        self.assertIn("network_called: false", types)
        self.assertIn("actual_cost_yuan: 0", types)


if __name__ == "__main__":
    unittest.main()

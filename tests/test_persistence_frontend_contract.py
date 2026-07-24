from __future__ import annotations

import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class PersistenceFrontendContractTests(unittest.TestCase):
    def test_client_exposes_only_bounded_project_commands(self) -> None:
        client = (ROOT / "src" / "services" / "agent.ts").read_text(encoding="utf-8")

        for path in (
            "/api/saved-projects",
            "/save",
            "/open",
            "/delete",
        ):
            self.assertIn(path, client)
        self.assertIn("expected_state_version", client)
        self.assertIn("expected_save_version", client)
        self.assertIn("recovery_limit_acknowledged", client)
        self.assertIn("confirm_delete", client)
        self.assertNotIn("localStorage", client)
        self.assertNotIn("sessionStorage", client)
        self.assertNotIn("database_path", client)
        project_commands = client[
            client.index("export async function saveAgentProject") :
            client.index("export async function parseSyntheticAgentFile")
        ]
        self.assertNotIn("api_key", project_commands.casefold())
        self.assertIn("/api/provider-setup/configure", client)

    def test_page_keeps_persistence_explicit_and_explains_recovery_limit(self) -> None:
        page = (ROOT / "src" / "views" / "AgentM1.vue").read_text(encoding="utf-8")

        self.assertIn("默认仍是临时会话", page)
        self.assertIn("recoveryLimitAcknowledged", page)
        self.assertIn("只复制数据库时，项目可能无法恢复", page)
        self.assertIn("将当前会话加密保存到本机", page)
        self.assertIn("window.confirm", page)
        self.assertIn("项目密钥缺失，只能清理记录", page)
        self.assertNotIn("localStorage", page)


if __name__ == "__main__":
    unittest.main()

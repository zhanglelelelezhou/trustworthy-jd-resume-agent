from __future__ import annotations

import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class M1FrontendContractTests(unittest.TestCase):
    def test_agent_client_keeps_credentials_out_of_browser_storage(self) -> None:
        client = (ROOT / "src" / "services" / "agent.ts").read_text(encoding="utf-8")

        self.assertNotIn("localStorage", client)
        self.assertNotIn("sessionStorage", client)
        self.assertIn("let launchCredentials", client)
        self.assertIn("credentials: 'omit'", client)

    def test_agent_page_uses_synthetic_boundary_and_backend_score(self) -> None:
        page = (ROOT / "src" / "views" / "AgentM1.vue").read_text(encoding="utf-8")

        self.assertIn("请勿粘贴真实姓名", page)
        self.assertIn("syntheticAcknowledged", page)
        self.assertIn("watch(jobDescription", page)
        self.assertIn("watch(resumeText", page)
        self.assertIn("session.initial_score.value", page)
        self.assertIn("row.evidence.source_ref.locator", page)
        self.assertIn("row.contribution.weighted_points", page)
        self.assertIn("session.trace", page)
        self.assertIn("session.budget", page)
        self.assertNotIn("localStorage", page)

    def test_agent_route_is_separate_from_legacy_editor(self) -> None:
        router = (ROOT / "src" / "router" / "index.ts").read_text(encoding="utf-8")

        self.assertIn("path: '/agent'", router)
        self.assertIn("AgentM1.vue", router)


if __name__ == "__main__":
    unittest.main()

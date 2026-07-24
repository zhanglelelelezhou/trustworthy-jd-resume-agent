from __future__ import annotations

import unittest
from unittest.mock import patch

from agent_service.security import LocalSecuritySettings
from agent_service.server import main


class ServerConfigTests(unittest.TestCase):
    def test_default_server_can_only_bind_loopback(self) -> None:
        settings = LocalSecuritySettings()

        self.assertEqual(settings.bind_host, "127.0.0.1")
        self.assertNotEqual(settings.bind_host, "0.0.0.0")

    def test_server_entrypoint_uses_safe_fixed_settings(self) -> None:
        with patch("agent_service.server.uvicorn.run") as run:
            main()

        run.assert_called_once_with(
            "agent_service.api:app",
            host="127.0.0.1",
            port=8000,
            reload=False,
            access_log=False,
            server_header=False,
        )


if __name__ == "__main__":
    unittest.main()

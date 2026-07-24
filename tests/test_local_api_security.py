from __future__ import annotations

import unittest

from fastapi.testclient import TestClient

from agent_service.api import create_app


ALLOWED_ORIGIN = "http://127.0.0.1:5173"
LOCAL_HOST = "127.0.0.1:8000"


class LocalApiSecurityTests(unittest.TestCase):
    def setUp(self) -> None:
        self.client = TestClient(
            create_app(),
            base_url="http://127.0.0.1:8000",
            client=("127.0.0.1", 51000),
        )

    @staticmethod
    def boundary_headers(**extra: str) -> dict[str, str]:
        return {
            "host": LOCAL_HOST,
            "origin": ALLOWED_ORIGIN,
            **extra,
        }

    def bootstrap(self) -> dict[str, str]:
        response = self.client.post(
            "/api/bootstrap",
            headers=self.boundary_headers(),
            json={},
        )
        self.assertEqual(response.status_code, 200)
        return response.json()

    def test_allowed_local_frontend_can_bootstrap_in_memory_tokens(self) -> None:
        payload = self.bootstrap()

        self.assertEqual(payload["mode"], "synthetic_mock")
        self.assertGreaterEqual(len(payload["session_token"]), 32)
        self.assertGreaterEqual(len(payload["csrf_token"]), 32)

    def test_unknown_origin_cannot_bootstrap(self) -> None:
        response = self.client.post(
            "/api/bootstrap",
            headers={"host": LOCAL_HOST, "origin": "https://malicious.example"},
            json={},
        )

        self.assertEqual(response.status_code, 403)
        self.assertEqual(response.json()["error"]["code"], "origin_rejected")
        self.assertNotIn("session_token", response.text)

    def test_bad_host_and_non_loopback_client_are_rejected(self) -> None:
        bad_host = self.client.post(
            "/api/bootstrap",
            headers={"host": "attacker.example:8000", "origin": ALLOWED_ORIGIN},
            json={},
        )
        remote_client = TestClient(
            create_app(),
            base_url="http://127.0.0.1:8000",
            client=("192.168.1.25", 51000),
        )
        non_loopback = remote_client.post(
            "/api/bootstrap",
            headers=self.boundary_headers(),
            json={},
        )

        self.assertEqual(bad_host.status_code, 400)
        self.assertEqual(bad_host.json()["error"]["code"], "host_rejected")
        self.assertEqual(non_loopback.status_code, 403)
        self.assertEqual(non_loopback.json()["error"]["code"], "loopback_required")

    def test_session_creation_requires_launch_token_and_csrf(self) -> None:
        tokens = self.bootstrap()

        no_token = self.client.post(
            "/api/sessions",
            headers=self.boundary_headers(),
            json={},
        )
        wrong_csrf = self.client.post(
            "/api/sessions",
            headers=self.boundary_headers(
                **{
                    "x-agent-session": tokens["session_token"],
                    "x-csrf-token": "wrong-token",
                }
            ),
            json={},
        )

        self.assertEqual(no_token.status_code, 401)
        self.assertEqual(no_token.json()["error"]["code"], "unauthorized")
        self.assertEqual(wrong_csrf.status_code, 403)
        self.assertEqual(wrong_csrf.json()["error"]["code"], "csrf_rejected")

    def test_authenticated_frontend_can_create_and_read_session(self) -> None:
        tokens = self.bootstrap()
        authenticated = self.boundary_headers(
            **{
                "x-agent-session": tokens["session_token"],
                "x-csrf-token": tokens["csrf_token"],
            }
        )
        created = self.client.post("/api/sessions", headers=authenticated, json={})
        self.assertEqual(created.status_code, 201)
        session_id = created.json()["session"]["session_id"]

        unauthenticated_read = self.client.get(
            f"/api/sessions/{session_id}",
            headers=self.boundary_headers(),
        )
        authenticated_read = self.client.get(
            f"/api/sessions/{session_id}",
            headers=self.boundary_headers(
                **{"x-agent-session": tokens["session_token"]}
            ),
        )

        self.assertEqual(unauthenticated_read.status_code, 401)
        self.assertEqual(authenticated_read.status_code, 200)
        self.assertEqual(authenticated_read.json()["session"]["session_id"], session_id)

    def test_state_change_rejects_non_json_and_forwarded_headers(self) -> None:
        non_json = self.client.post(
            "/api/bootstrap",
            headers={
                **self.boundary_headers(),
                "content-type": "application/x-www-form-urlencoded",
            },
            content="value=1",
        )
        forwarded = self.client.post(
            "/api/bootstrap",
            headers={
                **self.boundary_headers(),
                "x-forwarded-host": "attacker.example",
            },
            json={},
        )

        self.assertEqual(non_json.status_code, 415)
        self.assertEqual(non_json.json()["error"]["code"], "content_type_rejected")
        self.assertEqual(forwarded.status_code, 400)
        self.assertEqual(forwarded.json()["error"]["code"], "forwarded_header_rejected")

    def test_cors_preflight_is_exact_and_api_docs_are_disabled(self) -> None:
        preflight = self.client.options(
            "/api/sessions",
            headers={
                **self.boundary_headers(),
                "access-control-request-method": "POST",
                "access-control-request-headers": "content-type,x-agent-session,x-csrf-token",
            },
        )
        docs = self.client.get("/docs", headers=self.boundary_headers())

        self.assertEqual(preflight.status_code, 204)
        self.assertEqual(preflight.headers["access-control-allow-origin"], ALLOWED_ORIGIN)
        self.assertEqual(docs.status_code, 404)


if __name__ == "__main__":
    unittest.main()

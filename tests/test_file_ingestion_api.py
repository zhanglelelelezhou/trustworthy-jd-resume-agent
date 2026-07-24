from __future__ import annotations

import base64
import unittest

from fastapi.testclient import TestClient

from agent_service.api import create_app
from agent_service.file_ingestion import FileParseLimits, SafeFileIngestionService


ALLOWED_ORIGIN = "http://127.0.0.1:5173"
LOCAL_HOST = "127.0.0.1:8000"


def encoded_name(value: str) -> str:
    return base64.urlsafe_b64encode(value.encode("utf-8")).decode("ascii").rstrip("=")


class FileIngestionApiTests(unittest.TestCase):
    def setUp(self) -> None:
        self.client = TestClient(
            create_app(),
            base_url="http://127.0.0.1:8000",
            client=("127.0.0.1", 51000),
        )
        bootstrap = self.client.post(
            "/api/bootstrap",
            headers={"host": LOCAL_HOST, "origin": ALLOWED_ORIGIN},
            json={},
        ).json()
        self.headers = {
            "host": LOCAL_HOST,
            "origin": ALLOWED_ORIGIN,
            "x-agent-session": bootstrap["session_token"],
            "x-csrf-token": bootstrap["csrf_token"],
        }
        created = self.client.post("/api/sessions", headers=self.headers, json={})
        self.session_id = created.json()["session"]["session_id"]

    def upload(self, *, name: str, content: bytes, **headers: str):  # type: ignore[no-untyped-def]
        return self.client.post(
            f"/api/sessions/{self.session_id}/files/parse",
            headers={
                **self.headers,
                "content-type": "application/octet-stream",
                "x-agent-filename-b64": encoded_name(name),
                "x-agent-synthetic-acknowledged": "true",
                **headers,
            },
            content=content,
        )

    def test_binary_upload_requires_session_csrf_origin_and_exact_content_type(self) -> None:
        path = f"/api/sessions/{self.session_id}/files/parse"
        no_auth = self.client.post(
            path,
            headers={
                "host": LOCAL_HOST,
                "origin": ALLOWED_ORIGIN,
                "content-type": "application/octet-stream",
                "x-agent-filename-b64": encoded_name("synthetic.txt"),
            },
            content=b"synthetic content",
        )
        wrong_type = self.client.post(
            path,
            headers={
                **self.headers,
                "content-type": "application/json",
                "x-agent-filename-b64": encoded_name("synthetic.txt"),
            },
            json={"data": "not accepted"},
        )

        self.assertEqual(no_auth.status_code, 401)
        self.assertEqual(wrong_type.status_code, 415)

    def test_upload_requires_explicit_synthetic_material_acknowledgement(self) -> None:
        response = self.client.post(
            f"/api/sessions/{self.session_id}/files/parse",
            headers={
                **self.headers,
                "content-type": "application/octet-stream",
                "x-agent-filename-b64": encoded_name("synthetic.txt"),
            },
            content=b"synthetic content only",
        )

        self.assertEqual(response.status_code, 409)
        self.assertEqual(response.json()["error"]["code"], "synthetic_only_boundary")

    def test_upload_returns_unconfirmed_preview_then_explicit_confirmation(self) -> None:
        uploaded = self.upload(
            name="合成简历.md",
            content="合成候选人使用 Python。\n完成 FastAPI 课程项目。".encode("utf-8"),
        )

        self.assertEqual(uploaded.status_code, 200, uploaded.text)
        preview = uploaded.json()["preview"]
        self.assertFalse(preview["confirmed"])
        before = self.client.get(
            f"/api/sessions/{self.session_id}",
            headers={key: value for key, value in self.headers.items() if key != "x-csrf-token"},
        ).json()["session"]
        self.assertEqual(before["confirmed_file_import_ids"], [])

        stale = self.client.post(
            f"/api/sessions/{self.session_id}/files/{preview['import_id']}/confirm",
            headers=self.headers,
            json={"content_sha256": "0" * 64},
        )
        confirmed = self.client.post(
            f"/api/sessions/{self.session_id}/files/{preview['import_id']}/confirm",
            headers=self.headers,
            json={"content_sha256": preview["content_sha256"]},
        )

        self.assertEqual(stale.status_code, 409)
        self.assertEqual(confirmed.status_code, 200)
        self.assertTrue(confirmed.json()["preview"]["confirmed"])
        current = self.client.get(
            f"/api/sessions/{self.session_id}",
            headers={key: value for key, value in self.headers.items() if key != "x-csrf-token"},
        ).json()["session"]
        self.assertEqual(current["confirmed_file_import_ids"], [preview["import_id"]])

    def test_security_rejection_is_projected_to_session_without_raw_file(self) -> None:
        fake_pdf = b"%PDF-1.7\nSynthetic fake PDF body\n%%EOF"
        response = self.upload(name="renamed.txt", content=fake_pdf)

        self.assertEqual(response.status_code, 422)
        self.assertEqual(response.json()["error"]["code"], "file_format_mismatch")
        current = self.client.get(
            f"/api/sessions/{self.session_id}",
            headers={key: value for key, value in self.headers.items() if key != "x-csrf-token"},
        ).json()["session"]
        self.assertEqual(len(current["security_events"]), 1)
        event_text = str(current["security_events"][0])
        self.assertNotIn("renamed.txt", event_text)
        self.assertNotIn("Synthetic fake PDF body", event_text)

    def test_preflight_allows_only_bounded_upload_header(self) -> None:
        preflight = self.client.options(
            f"/api/sessions/{self.session_id}/files/parse",
            headers={
                "host": LOCAL_HOST,
                "origin": ALLOWED_ORIGIN,
                "access-control-request-method": "POST",
                "access-control-request-headers": (
                    "content-type,x-agent-session,x-csrf-token,x-agent-filename-b64,"
                    "x-agent-synthetic-acknowledged"
                ),
            },
        )
        arbitrary_header = self.client.options(
            f"/api/sessions/{self.session_id}/files/parse",
            headers={
                "host": LOCAL_HOST,
                "origin": ALLOWED_ORIGIN,
                "access-control-request-method": "POST",
                "access-control-request-headers": "content-type,x-local-file-path",
            },
        )

        self.assertEqual(preflight.status_code, 204)
        self.assertEqual(arbitrary_header.status_code, 403)

    def test_declared_oversize_upload_is_rejected_by_http_boundary(self) -> None:
        service = SafeFileIngestionService(limits=FileParseLimits(max_file_bytes=32))
        client = TestClient(
            create_app(file_ingestion_service=service),
            base_url="http://127.0.0.1:8000",
            client=("127.0.0.1", 51000),
        )
        bootstrap = client.post(
            "/api/bootstrap",
            headers={"host": LOCAL_HOST, "origin": ALLOWED_ORIGIN},
            json={},
        ).json()
        headers = {
            "host": LOCAL_HOST,
            "origin": ALLOWED_ORIGIN,
            "x-agent-session": bootstrap["session_token"],
            "x-csrf-token": bootstrap["csrf_token"],
        }
        session_id = client.post("/api/sessions", headers=headers, json={}).json()["session"]["session_id"]

        response = client.post(
            f"/api/sessions/{session_id}/files/parse",
            headers={
                **headers,
                "content-type": "application/octet-stream",
                "x-agent-filename-b64": encoded_name("large.txt"),
                "x-agent-synthetic-acknowledged": "true",
            },
            content=b"A" * 33,
        )

        self.assertEqual(response.status_code, 413)
        self.assertEqual(response.json()["error"]["code"], "file_size_limit_exceeded")


if __name__ == "__main__":
    unittest.main()

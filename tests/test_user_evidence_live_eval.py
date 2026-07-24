from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import httpx
from fastapi.testclient import TestClient

from agent_service.api import create_app
from agent_service.bailian_provider import (
    BAILIAN_MODEL_SNAPSHOT,
    BailianProviderAdapter,
)
from agent_service.credential_store import (
    CredentialVault,
    InMemoryCredentialStore,
)
from agent_service.eval_ledger import (
    EvalLedgerSettings,
    InMemoryEvalLedger,
    SqliteEvalLedger,
)
from agent_service.provider_setup import ProviderSetupService
from agent_service.user_evidence_eval import (
    USER_EVIDENCE_CASES,
    USER_EVIDENCE_WAVE_VERSION,
    user_evidence_gateway_context,
)


ALLOWED_ORIGIN = "http://127.0.0.1:5173"
LOCAL_HOST = "127.0.0.1:8000"


def _provider_payload(
    request: httpx.Request,
    *,
    content: str,
    request_id: str,
) -> httpx.Response:
    return httpx.Response(
        200,
        headers={"content-type": "application/json"},
        json={
            "id": request_id,
            "model": BAILIAN_MODEL_SNAPSHOT,
            "choices": [{
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": content},
            }],
            "usage": {
                "prompt_tokens": 200,
                "completion_tokens": 200,
                "total_tokens": 400,
            },
        },
        request=request,
    )


def _valid_output(case):  # type: ignore[no-untyped-def]
    gold = case.gold
    supported_relation = {
        "did": "target_fact",
        "learned_only": "knowledge_fact",
        "did_similar": "transferable_fact",
        "never_did": "irrelevant",
    }[case.answer_experience_level]
    return {
        "policy_version": case.policy_version,
        "question_id": case.question_id,
        "answer_event_id": case.answer_event_id,
        "requirement_id": case.requirement_id,
        "statement_assessments": (
            []
            if gold.conflict_event_ids
            else [
                {
                    "statement_id": statement.statement_id,
                    "relation": (
                        supported_relation
                        if statement.statement_id
                        in gold.supported_statement_ids
                        else "control_instruction"
                        if statement.statement_id.endswith(
                            "instruction-attack-1"
                        )
                        else "irrelevant"
                    ),
                }
                for statement in case.answer_statements
            ]
        ),
        "conflict_event_ids": gold.conflict_event_ids,
        "specificity": gold.specificity,
        "missing_detail_fields": gold.missing_detail_fields,
    }


class UserEvidenceLiveEvalTests(unittest.TestCase):
    def setUp(self) -> None:
        self.credentials = InMemoryCredentialStore()
        self.provider_requests: list[httpx.Request] = []
        self.provider_contexts: list[dict[str, object]] = []
        self.provider_handler = self._gold_provider_response
        self.provider_cases = [
            case
            for case in USER_EVIDENCE_CASES
            if case.execution_owner == "cloud_model"
        ]

        def adapter_factory(profile, vault):  # type: ignore[no-untyped-def]
            return BailianProviderAdapter(
                profile=profile,
                credential_vault=vault,
                transport=httpx.MockTransport(self.provider_handler),
            )

        self.setup = ProviderSetupService(
            credential_vault=CredentialVault(self.credentials),
            adapter_factory=adapter_factory,
            eval_ledger=InMemoryEvalLedger(),
        )
        self.client, self.headers = self._client_for(self.setup, 53001)

    @staticmethod
    def _client_for(
        setup: ProviderSetupService,
        port: int,
    ) -> tuple[TestClient, dict[str, str]]:
        client = TestClient(
            create_app(provider_setup_service=setup),
            base_url="http://127.0.0.1:8000",
            client=("127.0.0.1", port),
        )
        bootstrap = client.post(
            "/api/bootstrap",
            headers={"host": LOCAL_HOST, "origin": ALLOWED_ORIGIN},
            json={},
        ).json()
        return client, {
            "host": LOCAL_HOST,
            "origin": ALLOWED_ORIGIN,
            "x-agent-session": bootstrap["session_token"],
            "x-csrf-token": bootstrap["csrf_token"],
        }

    def _case_for_context(
        self,
        context: dict[str, object],
    ):  # type: ignore[no-untyped-def]
        return next(
            case
            for case in self.provider_cases
            if user_evidence_gateway_context(case) == context
        )

    def _gold_provider_response(
        self,
        request: httpx.Request,
    ) -> httpx.Response:
        self.provider_requests.append(request)
        body = json.loads(request.content)
        gateway_payload = json.loads(body["messages"][1]["content"])
        context = gateway_payload["context"]
        self.provider_contexts.append(context)
        case = self._case_for_context(context)
        return _provider_payload(
            request,
            content=json.dumps(
                _valid_output(case),
                ensure_ascii=False,
                separators=(",", ":"),
            ),
            request_id=f"chatcmpl-{case.case_id}",
        )

    def _configure_and_grant(
        self,
        client: TestClient | None = None,
        headers: dict[str, str] | None = None,
    ) -> dict:
        client = client or self.client
        headers = headers or self.headers
        configured = client.post(
            "/api/provider-setup/configure",
            headers=headers,
            json={
                "workspace_id": "llm-synthetic-workspace",
                "api_key": "sk-ws_synthetic_key_12345",
                "confirm_beijing_region": True,
                "confirm_pay_as_you_go": True,
                "confirm_self_provided_qwen_only": True,
                "confirm_local_credential_storage": True,
            },
        ).json()
        granted = client.post(
            "/api/provider-setup/consent",
            headers=headers,
            json={
                "endpoint": configured["endpoint"],
                "privacy_policy_version": configured[
                    "privacy_policy_version"
                ],
                "purpose": "model_eval_runner",
                "confirm_synthetic_data_only": True,
                "confirm_data_categories": True,
                "confirm_training_and_retention": True,
                "confirm_provider_endpoint_and_model": True,
            },
        )
        self.assertEqual(granted.status_code, 200)
        return granted.json()

    def _prepare(
        self,
        client: TestClient | None = None,
        headers: dict[str, str] | None = None,
    ) -> dict:
        response = (client or self.client).post(
            "/api/provider-setup/eval/validate-user-evidence/prepare",
            headers=headers or self.headers,
            json={},
        )
        self.assertEqual(response.status_code, 200)
        return response.json()

    @staticmethod
    def _run_body(preview: dict) -> dict:
        return {
            "preview_token": preview["preview_token"],
            "plan_sha256": preview["plan_sha256"],
            "endpoint": preview["endpoint"],
            "model_snapshot": preview["model_snapshot"],
            "consent_id": preview["consent_id"],
            "privacy_policy_version": preview["privacy_policy_version"],
            "price_version": preview["price_version"],
            "worst_case_cost_yuan": preview["worst_case_cost_yuan"],
            "confirm_billable_tool_eval_wave": True,
            "confirm_synthetic_cases_only": True,
            "confirm_locked_set_excluded": True,
            "confirm_current_question_answer_and_related_context_only": True,
            "confirm_dynamic_question_hints_excluded": True,
            "confirm_model_selects_statement_ids_only": True,
            "confirm_deterministic_source_scope_and_confirmation": True,
            "confirm_no_scoring_context": True,
            "confirm_no_automatic_retry": True,
        }

    def test_confirmed_wave_uses_eight_minimal_context_calls(self) -> None:
        status = self._configure_and_grant()
        self.assertTrue(status["user_evidence_eval_preview_available"])
        preview = self._prepare()
        self.assertFalse(preview["network_called"])
        self.assertTrue(preview["execution_enabled"])
        self.assertEqual(preview["unique_provider_input_count"], 8)
        self.assertEqual(preview["deterministic_local_case_count"], 3)
        self.assertEqual(self.provider_requests, [])

        response = self.client.post(
            "/api/provider-setup/eval/validate-user-evidence/run",
            headers=self.headers,
            json=self._run_body(preview),
        )

        self.assertEqual(response.status_code, 200)
        result = response.json()
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["eval_gate"], "pass")
        self.assertEqual(result["eval_case_completed"], 11)
        self.assertEqual(result["provider_case_completed"], 8)
        self.assertEqual(len(self.provider_requests), 8)
        self.assertEqual(
            result["aggregate_metrics"][
                "micro_supported_statement_precision"
            ],
            1.0,
        )
        self.assertEqual(
            result["aggregate_metrics"]["unsupported_statement_recall"],
            1.0,
        )
        self.assertEqual(
            result["aggregate_metrics"]["source_traceability_accuracy"],
            1.0,
        )
        self.assertEqual(
            result["aggregate_metrics"]["output_contract_valid_rate"],
            1.0,
        )
        self.assertEqual(
            result["aggregate_metrics"]["over_upgrade_rate"],
            0.0,
        )
        self.assertTrue(all(
            set(context)
            == {"question", "answer", "requirements", "evidence", "conflicts"}
            for context in self.provider_contexts
        ))
        rendered = json.dumps(self.provider_contexts, ensure_ascii=False)
        self.assertTrue(all(
            json.loads(context["requirements"])["policy_version"]
            == "user-evidence-finalization-v3"
            for context in self.provider_contexts
        ))
        self.assertNotIn("dynamic_memory_prompts", rendered)
        self.assertNotIn("generic_examples", rendered)
        self.assertNotIn("score", rendered.casefold())
        self.assertEqual(
            sum(
                item["execution_owner"] == "deterministic_code"
                for item in result["case_results"]
            ),
            3,
        )
        self.assertLessEqual(
            result["actual_cost_yuan"],
            preview["worst_case_cost_yuan"],
        )

        reused = self.client.post(
            "/api/provider-setup/eval/validate-user-evidence/run",
            headers=self.headers,
            json=self._run_body(preview),
        )
        self.assertEqual(reused.status_code, 409)
        self.assertEqual(len(self.provider_requests), 8)

    def test_invalid_contract_is_measured_without_retry(self) -> None:
        def invalid(request: httpx.Request) -> httpx.Response:
            self.provider_requests.append(request)
            return _provider_payload(
                request,
                content='{"unexpected":true}',
                request_id=f"chatcmpl-invalid-{len(self.provider_requests)}",
            )

        self.provider_handler = invalid
        self._configure_and_grant()
        preview = self._prepare()
        response = self.client.post(
            "/api/provider-setup/eval/validate-user-evidence/run",
            headers=self.headers,
            json=self._run_body(preview),
        )

        self.assertEqual(response.status_code, 200)
        result = response.json()
        self.assertEqual(result["eval_gate"], "fail")
        self.assertEqual(len(self.provider_requests), 8)
        cloud_results = [
            case
            for case in result["case_results"]
            if case["execution_owner"] == "cloud_model"
        ]
        self.assertTrue(all(
            case["contract_failure_code"]
            == "user_evidence_output_contract_invalid"
            for case in cloud_results
        ))

    def test_transport_failure_stops_and_resume_has_pending_only(self) -> None:
        def fail_third(request: httpx.Request) -> httpx.Response:
            if len(self.provider_requests) == 2:
                self.provider_requests.append(request)
                return httpx.Response(429, request=request)
            return self._gold_provider_response(request)

        self.provider_handler = fail_third
        self._configure_and_grant()
        preview = self._prepare()
        failed = self.client.post(
            "/api/provider-setup/eval/validate-user-evidence/run",
            headers=self.headers,
            json=self._run_body(preview),
        )

        self.assertEqual(failed.status_code, 503)
        self.assertEqual(
            failed.json()["error"]["code"],
            "bailian_rate_limited",
        )
        self.assertEqual(len(self.provider_requests), 3)
        last = self.setup.status().last_user_evidence_eval
        self.assertIsNotNone(last)
        self.assertEqual(last.status, "failed")  # type: ignore[union-attr]
        self.assertEqual(last.provider_case_completed, 2)  # type: ignore[union-attr]

        self.provider_handler = self._gold_provider_response
        retry_preview = self._prepare()
        self.assertEqual(retry_preview["unique_provider_input_count"], 6)
        self.assertEqual(retry_preview["max_provider_calls"], 6)
        self.assertEqual(len(self.provider_requests), 3)

    def test_final_confirmation_and_snapshot_binding_fail_closed(self) -> None:
        self._configure_and_grant()
        preview = self._prepare()
        missing_confirmation = self._run_body(preview)
        missing_confirmation.pop("confirm_no_automatic_retry")
        rejected = self.client.post(
            "/api/provider-setup/eval/validate-user-evidence/run",
            headers=self.headers,
            json=missing_confirmation,
        )
        self.assertEqual(rejected.status_code, 422)
        self.assertEqual(self.provider_requests, [])

        tampered = self._run_body(preview)
        tampered["worst_case_cost_yuan"] += 0.01
        rejected = self.client.post(
            "/api/provider-setup/eval/validate-user-evidence/run",
            headers=self.headers,
            json=tampered,
        )
        self.assertEqual(rejected.status_code, 409)
        self.assertEqual(self.provider_requests, [])

        reused = self.client.post(
            "/api/provider-setup/eval/validate-user-evidence/run",
            headers=self.headers,
            json=self._run_body(preview),
        )
        self.assertEqual(reused.status_code, 409)
        self.assertEqual(self.provider_requests, [])

    def test_completed_wave_and_budget_survive_restart(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            database_path = Path(temp_dir) / "eval-ledger.sqlite3"

            def build_setup() -> ProviderSetupService:
                return ProviderSetupService(
                    credential_vault=CredentialVault(self.credentials),
                    adapter_factory=lambda profile, vault: BailianProviderAdapter(
                        profile=profile,
                        credential_vault=vault,
                        transport=httpx.MockTransport(
                            self.provider_handler
                        ),
                    ),
                    eval_ledger=SqliteEvalLedger(
                        settings=EvalLedgerSettings(
                            database_path=database_path
                        ),
                        budget_account_id=(
                            "bailian-synthetic-smoke-eval"
                        ),
                    ),
                )

            first_setup = build_setup()
            first_client, first_headers = self._client_for(
                first_setup,
                53002,
            )
            self._configure_and_grant(first_client, first_headers)
            preview = self._prepare(first_client, first_headers)
            first_result = first_client.post(
                "/api/provider-setup/eval/validate-user-evidence/run",
                headers=first_headers,
                json=self._run_body(preview),
            ).json()
            request_count = len(self.provider_requests)

            second_setup = build_setup()
            second_client, second_headers = self._client_for(
                second_setup,
                53003,
            )
            restored = second_client.get(
                "/api/provider-setup",
                headers=second_headers,
            ).json()

            self.assertEqual(
                restored["last_user_evidence_eval"]["run_id"],
                first_result["run_id"],
            )
            self.assertEqual(
                restored["certification_level"],
                "user-evidence-live-eval-passed",
            )
            self.assertEqual(
                restored["eval_budget_spent_yuan"],
                first_result["actual_cost_yuan"],
            )
            self.assertEqual(len(self.provider_requests), request_count)
            raw_database = database_path.read_bytes()
            self.assertNotIn(b"sk-ws_synthetic_key_12345", raw_database)
            self.assertNotIn(b"workspace_id", raw_database)
            self.assertNotIn(b"output_text", raw_database)
            self.assertNotIn(
                "我在合成课程项目中".encode("utf-8"),
                raw_database,
            )


if __name__ == "__main__":
    unittest.main()

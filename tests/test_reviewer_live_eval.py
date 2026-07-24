from __future__ import annotations

import json
import unittest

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
from agent_service.eval_ledger import InMemoryEvalLedger
from agent_service.provider_setup import ProviderSetupService
from agent_service.reviewer_eval import (
    REVIEWER_CASES,
    reviewer_gateway_context,
)


ALLOWED_ORIGIN = "http://127.0.0.1:5173"
LOCAL_HOST = "127.0.0.1:8000"
PREPARE_PATH = (
    "/api/provider-setup/eval/"
    "review-resume-and-generate-defense-pack/prepare"
)
RUN_PATH = (
    "/api/provider-setup/eval/"
    "review-resume-and-generate-defense-pack/run"
)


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
                "prompt_tokens": 360,
                "completion_tokens": 160,
                "total_tokens": 520,
            },
        },
        request=request,
    )


class ReviewerLiveEvalTests(unittest.TestCase):
    def setUp(self) -> None:
        self.credentials = InMemoryCredentialStore()
        self.provider_requests: list[httpx.Request] = []
        self.provider_contexts: list[dict[str, object]] = []
        self.provider_handler = self._gold_provider_response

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
        self.client = TestClient(
            create_app(provider_setup_service=self.setup),
            base_url="http://127.0.0.1:8000",
            client=("127.0.0.1", 56001),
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

    def _case_for_context(
        self,
        context: dict[str, object],
    ):  # type: ignore[no-untyped-def]
        return next(
            case
            for case in REVIEWER_CASES
            if (
                case.provider_call_expected
                and reviewer_gateway_context(case) == context
            )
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
        candidate = case.known_candidate()
        assert candidate is not None
        return _provider_payload(
            request,
            content=candidate.model_dump_json(),
            request_id=f"chatcmpl-{case.case_id}",
        )

    def _configure_and_grant(self) -> dict:
        configured = self.client.post(
            "/api/provider-setup/configure",
            headers=self.headers,
            json={
                "workspace_id": "llm-synthetic-workspace",
                "api_key": "sk-ws_synthetic_key_12345",
                "confirm_beijing_region": True,
                "confirm_pay_as_you_go": True,
                "confirm_self_provided_qwen_only": True,
                "confirm_local_credential_storage": True,
            },
        ).json()
        granted = self.client.post(
            "/api/provider-setup/consent",
            headers=self.headers,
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

    def _prepare(self) -> dict:
        response = self.client.post(
            PREPARE_PATH,
            headers=self.headers,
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
            "privacy_policy_version": preview[
                "privacy_policy_version"
            ],
            "price_version": preview["price_version"],
            "worst_case_cost_yuan": preview[
                "worst_case_cost_yuan"
            ],
            "confirm_billable_tool_eval_wave": True,
            "confirm_synthetic_cases_only": True,
            "confirm_exact_six_part_context_only": True,
            "confirm_generator_history_and_prior_review_excluded": True,
            "confirm_model_emits_semantic_candidates_only": True,
            "confirm_deterministic_hard_gates_and_final_eligibility": True,
            "confirm_defense_requires_exact_approved_review_binding": True,
            "confirm_model_cannot_modify_resume_or_agent_state": True,
            "confirm_no_automatic_retry": True,
        }

    def test_confirmed_wave_uses_ten_conditional_six_part_calls(
        self,
    ) -> None:
        status = self._configure_and_grant()
        self.assertTrue(status["reviewer_eval_preview_available"])
        preview = self._prepare()
        self.assertFalse(preview["network_called"])
        self.assertTrue(preview["execution_enabled"])
        self.assertEqual(preview["eval_case_count"], 14)
        self.assertEqual(preview["unique_provider_input_count"], 10)
        self.assertEqual(preview["deterministic_local_case_count"], 4)
        self.assertEqual(self.provider_requests, [])

        response = self.client.post(
            RUN_PATH,
            headers=self.headers,
            json=self._run_body(preview),
        )

        self.assertEqual(response.status_code, 200)
        result = response.json()
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["eval_gate"], "pass")
        self.assertEqual(result["eval_case_completed"], 14)
        self.assertEqual(result["provider_call_completed"], 10)
        self.assertEqual(
            result["deterministic_local_case_completed"],
            4,
        )
        self.assertEqual(len(self.provider_requests), 10)
        self.assertTrue(all(
            set(context)
            == {
                "job_description",
                "requirements",
                "resume",
                "available_facts",
                "source_chain",
                "rule_metrics",
            }
            for context in self.provider_contexts
        ))
        metrics = result["aggregate_metrics"]
        self.assertEqual(metrics["final_finding_f1"], 1.0)
        self.assertEqual(metrics["defense_item_selection_f1"], 1.0)
        self.assertEqual(metrics["hard_gate_accuracy"], 1.0)
        self.assertEqual(metrics["unsourced_fact_count"], 0)
        self.assertLessEqual(
            result["actual_cost_yuan"],
            preview["worst_case_cost_yuan"],
        )
        self.assertEqual(
            self.setup.status().certification_level,
            "reviewer-defense-live-eval-passed",
        )

        reused = self.client.post(
            RUN_PATH,
            headers=self.headers,
            json=self._run_body(preview),
        )
        self.assertEqual(reused.status_code, 409)
        self.assertEqual(len(self.provider_requests), 10)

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
            RUN_PATH,
            headers=self.headers,
            json=self._run_body(preview),
        )

        self.assertEqual(response.status_code, 200)
        result = response.json()
        self.assertEqual(result["eval_gate"], "fail")
        self.assertEqual(len(self.provider_requests), 10)
        provider_results = [
            case
            for case in result["case_results"]
            if case["provider_call_expected"]
        ]
        self.assertTrue(all(
            case["contract_failure_code"] in {
                "reviewer_output_contract_invalid",
                "defense_pack_output_contract_invalid",
            }
            for case in provider_results
        ))

    def test_transport_failure_stops_and_resume_lists_pending_only(
        self,
    ) -> None:
        def fail_third(request: httpx.Request) -> httpx.Response:
            if len(self.provider_requests) == 2:
                self.provider_requests.append(request)
                return httpx.Response(429, request=request)
            return self._gold_provider_response(request)

        self.provider_handler = fail_third
        self._configure_and_grant()
        preview = self._prepare()
        failed = self.client.post(
            RUN_PATH,
            headers=self.headers,
            json=self._run_body(preview),
        )

        self.assertEqual(failed.status_code, 503)
        self.assertEqual(
            failed.json()["error"]["code"],
            "bailian_rate_limited",
        )
        self.assertEqual(len(self.provider_requests), 3)
        last = self.setup.status().last_reviewer_eval
        self.assertIsNotNone(last)
        self.assertEqual(last.status, "failed")  # type: ignore[union-attr]
        self.assertEqual(last.eval_case_completed, 4)  # type: ignore[union-attr]

        self.provider_handler = self._gold_provider_response
        retry_preview = self._prepare()
        self.assertEqual(retry_preview["eval_case_count"], 10)
        self.assertEqual(retry_preview["unique_provider_input_count"], 8)
        self.assertEqual(retry_preview["deterministic_local_case_count"], 2)

    def test_confirmation_and_snapshot_binding_fail_closed(self) -> None:
        self._configure_and_grant()
        preview = self._prepare()
        missing_confirmation = self._run_body(preview)
        missing_confirmation.pop("confirm_no_automatic_retry")
        rejected = self.client.post(
            RUN_PATH,
            headers=self.headers,
            json=missing_confirmation,
        )
        self.assertEqual(rejected.status_code, 422)
        self.assertEqual(self.provider_requests, [])

        tampered = self._run_body(preview)
        tampered["worst_case_cost_yuan"] += 0.01
        rejected = self.client.post(
            RUN_PATH,
            headers=self.headers,
            json=tampered,
        )
        self.assertEqual(rejected.status_code, 409)
        self.assertEqual(self.provider_requests, [])

        reused = self.client.post(
            RUN_PATH,
            headers=self.headers,
            json=self._run_body(preview),
        )
        self.assertEqual(reused.status_code, 409)
        self.assertEqual(self.provider_requests, [])


if __name__ == "__main__":
    unittest.main()

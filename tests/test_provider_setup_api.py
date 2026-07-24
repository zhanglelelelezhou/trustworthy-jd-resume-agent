from __future__ import annotations

import json
import unittest

import httpx
from fastapi.testclient import TestClient

from agent_service.api import create_app
from agent_service.bailian_provider import BAILIAN_MODEL_SNAPSHOT, BailianProviderAdapter
from agent_service.credential_store import CredentialVault, InMemoryCredentialStore
from agent_service.eval_ledger import InMemoryEvalLedger
from agent_service.provider_setup import ProviderSetupService, SMOKE_OUTPUT_MARKER


ALLOWED_ORIGIN = "http://127.0.0.1:5173"
LOCAL_HOST = "127.0.0.1:8000"


class ProviderSetupApiTests(unittest.TestCase):
    def setUp(self) -> None:
        self.credentials = InMemoryCredentialStore()
        self.provider_requests: list[httpx.Request] = []
        self.provider_handler = self._success_provider_response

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

    def _success_provider_response(self, request: httpx.Request) -> httpx.Response:
        self.provider_requests.append(request)
        return httpx.Response(
            200,
            headers={"content-type": "application/json"},
            json={
                "id": "chatcmpl-m4-2b-synthetic-1",
                "model": BAILIAN_MODEL_SNAPSHOT,
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": json.dumps(
                                {"status": "ok", "marker": SMOKE_OUTPUT_MARKER},
                                separators=(",", ":"),
                            ),
                        },
                    }
                ],
                "usage": {
                    "prompt_tokens": 42,
                    "completion_tokens": 7,
                    "total_tokens": 49,
                },
            },
            request=request,
        )

    def _configure(self, **updates):  # type: ignore[no-untyped-def]
        body = {
            "workspace_id": "llm-synthetic-workspace",
            "api_key": "sk-ws_synthetic_key_12345",
            "confirm_beijing_region": True,
            "confirm_pay_as_you_go": True,
            "confirm_self_provided_qwen_only": True,
            "confirm_local_credential_storage": True,
        }
        body.update(updates)
        return self.client.post(
            "/api/provider-setup/configure",
            headers=self.headers,
            json=body,
        )

    def _grant_consent(self) -> dict:
        configured = self._configure().json()
        response = self.client.post(
            "/api/provider-setup/consent",
            headers=self.headers,
            json={
                "endpoint": configured["endpoint"],
                "privacy_policy_version": configured["privacy_policy_version"],
                "purpose": "model_eval_runner",
                "confirm_synthetic_data_only": True,
                "confirm_data_categories": True,
                "confirm_training_and_retention": True,
                "confirm_provider_endpoint_and_model": True,
            },
        )
        self.assertEqual(response.status_code, 200)
        return response.json()

    def _prepare_smoke(self) -> dict:
        response = self.client.post(
            "/api/provider-setup/smoke/prepare",
            headers=self.headers,
            json={},
        )
        self.assertEqual(response.status_code, 200)
        return response.json()

    @staticmethod
    def _run_smoke_body(preview: dict) -> dict:
        return {
            "preview_token": preview["preview_token"],
            "endpoint": preview["endpoint"],
            "model_snapshot": preview["model_snapshot"],
            "consent_id": preview["consent_id"],
            "privacy_policy_version": preview["privacy_policy_version"],
            "price_version": preview["price_version"],
            "confirm_single_billable_synthetic_call": True,
            "confirm_no_real_material": True,
            "confirm_cost_ceiling": True,
        }

    def test_setup_routes_require_local_session_and_csrf(self) -> None:
        unauthenticated = self.client.get(
            "/api/provider-setup",
            headers={"host": LOCAL_HOST, "origin": ALLOWED_ORIGIN},
        )
        self.assertEqual(unauthenticated.status_code, 401)

        missing_csrf = self.client.post(
            "/api/provider-setup/configure",
            headers={key: value for key, value in self.headers.items() if key != "x-csrf-token"},
            json={
                "workspace_id": "llm-synthetic-workspace",
                "api_key": "sk-ws_synthetic_key_12345",
                "confirm_beijing_region": True,
                "confirm_pay_as_you_go": True,
                "confirm_self_provided_qwen_only": True,
                "confirm_local_credential_storage": True,
            },
        )
        self.assertEqual(missing_csrf.status_code, 403)

    def test_configuration_saves_key_outside_response_and_derives_endpoint(self) -> None:
        response = self._configure()

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertTrue(payload["configuration_complete"])
        self.assertTrue(payload["api_key_configured"])
        self.assertEqual(payload["workspace_id"], "llm-synthetic-workspace")
        self.assertEqual(
            payload["endpoint"],
            "https://llm-synthetic-workspace.cn-beijing.maas.aliyuncs.com/"
            "compatible-mode/v1/chat/completions",
        )
        self.assertNotIn("sk-ws_synthetic_key_12345", response.text)
        self.assertFalse(payload["live_smoke_available"])
        self.assertFalse(payload["real_material_enabled"])

    def test_invalid_or_unconfirmed_configuration_is_not_saved(self) -> None:
        invalid = self._configure(api_key="sk-sp-coding-plan-key")
        self.assertEqual(invalid.status_code, 422)
        self.assertEqual(invalid.json()["error"]["code"], "bailian_api_key_invalid")
        self.assertFalse(self.setup.status().configuration_complete)

        invalid_workspace = self._configure(
            workspace_id="https://llm-synthetic-workspace.cn-beijing.maas.aliyuncs.com"
        )
        self.assertEqual(invalid_workspace.status_code, 422)
        self.assertEqual(
            invalid_workspace.json()["error"]["code"],
            "bailian_workspace_invalid",
        )
        self.assertFalse(self.setup.status().configuration_complete)

        unconfirmed = self._configure(confirm_pay_as_you_go=False)
        self.assertEqual(unconfirmed.status_code, 422)
        self.assertFalse(self.setup.status().configuration_complete)

    def test_officially_unspecified_printable_key_suffix_is_not_overvalidated(self) -> None:
        response = self._configure(api_key="sk-ws-v1.synthetic~key:12345")

        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json()["configuration_complete"])
        self.assertNotIn("sk-ws-v1.synthetic~key:12345", response.text)

    def test_consent_is_explicit_snapshot_bound_and_revocable(self) -> None:
        configured = self._configure().json()
        consent_body = {
            "endpoint": configured["endpoint"],
            "privacy_policy_version": configured["privacy_policy_version"],
            "purpose": "model_eval_runner",
            "confirm_synthetic_data_only": True,
            "confirm_data_categories": True,
            "confirm_training_and_retention": True,
            "confirm_provider_endpoint_and_model": True,
        }
        stale = self.client.post(
            "/api/provider-setup/consent",
            headers=self.headers,
            json={**consent_body, "privacy_policy_version": "stale-policy"},
        )
        self.assertEqual(stale.status_code, 409)
        self.assertFalse(self.setup.status().consent_granted)

        granted = self.client.post(
            "/api/provider-setup/consent",
            headers=self.headers,
            json=consent_body,
        )
        self.assertEqual(granted.status_code, 200)
        self.assertTrue(granted.json()["consent_granted"])
        self.assertTrue(granted.json()["live_smoke_available"])
        consent_id = granted.json()["consent_id"]
        self.assertIsNotNone(self.setup.consent_registry.get(consent_id))

        revoked = self.client.post(
            "/api/provider-setup/consent/revoke",
            headers=self.headers,
            json={"confirm_revoke": True},
        )
        self.assertEqual(revoked.status_code, 200)
        self.assertFalse(revoked.json()["consent_granted"])
        self.assertIsNotNone(self.setup.consent_registry.get(consent_id).revoked_at)  # type: ignore[union-attr]

    def test_targeted_resume_eval_preview_is_offline_and_execution_ready(
        self,
    ) -> None:
        granted = self._grant_consent()
        self.assertTrue(
            granted["targeted_resume_eval_preview_available"]
        )

        response = self.client.post(
            "/api/provider-setup/eval/generate-targeted-resume/prepare",
            headers=self.headers,
            json={},
        )

        self.assertEqual(response.status_code, 200)
        preview = response.json()
        self.assertFalse(preview["network_called"])
        self.assertTrue(preview["execution_enabled"])
        self.assertEqual(preview["eval_case_count"], 10)
        self.assertEqual(preview["plan_action_count"], 11)
        self.assertEqual(preview["expected_operation_count"], 8)
        self.assertTrue(preview["model_can_write_resume_text"])
        self.assertFalse(preview["model_can_change_locked_decisions"])
        self.assertEqual(self.provider_requests, [])

    def test_reviewer_eval_preview_is_offline_until_confirmed(
        self,
    ) -> None:
        granted = self._grant_consent()
        self.assertTrue(granted["reviewer_eval_preview_available"])

        response = self.client.post(
            "/api/provider-setup/eval/"
            "review-resume-and-generate-defense-pack/prepare",
            headers=self.headers,
            json={},
        )

        self.assertEqual(response.status_code, 200)
        preview = response.json()
        self.assertFalse(preview["network_called"])
        self.assertTrue(preview["execution_enabled"])
        self.assertEqual(
            preview["wave_version"],
            "reviewer-defense-live-eval-v3",
        )
        self.assertEqual(
            preview["review_prompt_version"],
            "reviewer-prompt-v3",
        )
        self.assertEqual(
            preview["defense_prompt_version"],
            "defense-pack-prompt-v2",
        )
        self.assertEqual(
            preview["eval_policy_version"],
            "reviewer-defense-eval-v2",
        )
        self.assertEqual(
            preview["finalization_policy_version"],
            "reviewer-defense-finalization-v2",
        )
        self.assertEqual(preview["eval_case_count"], 14)
        self.assertEqual(preview["review_case_count"], 10)
        self.assertEqual(preview["defense_case_count"], 4)
        self.assertEqual(preview["unique_provider_input_count"], 10)
        self.assertEqual(preview["deterministic_local_case_count"], 4)
        self.assertTrue(
            preview["deterministic_hard_gate_and_eligibility"]
        )
        self.assertEqual(self.provider_requests, [])

    def test_six_step_contract_preview_requires_nine_tool_component_gate(
        self,
    ) -> None:
        granted = self._grant_consent()
        self.assertFalse(
            granted["six_step_eval_contract_preview_available"]
        )
        self.assertFalse(
            granted["six_step_execution_envelope_preview_available"]
        )
        self.assertFalse(granted["six_step_recovery_drill_available"])
        self.assertFalse(
            granted["six_step_single_case_executor_drill_available"]
        )
        self.assertFalse(
            granted["six_step_node_execution_control_drill_available"]
        )
        self.assertFalse(
            granted["six_step_node_transaction_drill_available"]
        )
        self.assertFalse(
            granted["six_step_single_node_canary_preview_available"]
        )
        self.assertFalse(
            granted["single_node_canary_execution_available"]
        )
        self.assertFalse(
            granted["single_case_six_step_preflight_available"]
        )
        self.assertFalse(
            granted["single_case_execution_bootstrap_preview_available"]
        )

        response = self.client.post(
            "/api/provider-setup/eval/synthetic-six-step/contract-preview",
            headers=self.headers,
            json={},
        )

        self.assertEqual(response.status_code, 409)
        self.assertEqual(
            response.json()["error"]["code"],
            "nine_tool_component_certification_incomplete",
        )
        self.assertEqual(self.provider_requests, [])

        single_case_response = self.client.post(
            "/api/provider-setup/eval/synthetic-six-step/"
            "single-case-live-preflight",
            headers=self.headers,
            json={},
        )
        self.assertEqual(single_case_response.status_code, 409)
        self.assertEqual(
            single_case_response.json()["error"]["code"],
            "nine_tool_component_certification_incomplete",
        )
        bootstrap_response = self.client.post(
            "/api/provider-setup/eval/synthetic-six-step/"
            "single-case-execution-bootstrap-preview",
            headers=self.headers,
            json={},
        )
        self.assertEqual(bootstrap_response.status_code, 409)
        self.assertEqual(
            bootstrap_response.json()["error"]["code"],
            "nine_tool_component_certification_incomplete",
        )
        self.assertEqual(self.provider_requests, [])

        next_node_response = self.client.post(
            "/api/provider-setup/eval/synthetic-six-step/"
            "single-case-next-node/prepare",
            headers=self.headers,
            json={},
        )
        self.assertEqual(next_node_response.status_code, 409)
        self.assertEqual(self.provider_requests, [])

        match_node_response = self.client.post(
            "/api/provider-setup/eval/synthetic-six-step/"
            "single-case-match-node/prepare",
            headers=self.headers,
            json={},
        )
        self.assertEqual(match_node_response.status_code, 409)
        self.assertEqual(self.provider_requests, [])

        live_canary_response = self.client.post(
            "/api/provider-setup/eval/synthetic-six-step/"
            "single-node-canary/prepare",
            headers=self.headers,
            json={},
        )
        self.assertEqual(live_canary_response.status_code, 409)
        self.assertEqual(
            live_canary_response.json()["error"]["code"],
            "nine_tool_component_certification_incomplete",
        )
        self.assertEqual(self.provider_requests, [])

        canary_response = self.client.post(
            "/api/provider-setup/eval/synthetic-six-step/"
            "single-node-canary-preview",
            headers=self.headers,
            json={},
        )
        self.assertEqual(canary_response.status_code, 409)
        self.assertEqual(
            canary_response.json()["error"]["code"],
            "nine_tool_component_certification_incomplete",
        )
        self.assertEqual(self.provider_requests, [])

        control_response = self.client.post(
            "/api/provider-setup/eval/synthetic-six-step/execution-control-drill",
            headers=self.headers,
            json={},
        )
        self.assertEqual(control_response.status_code, 409)
        self.assertEqual(
            control_response.json()["error"]["code"],
            "nine_tool_component_certification_incomplete",
        )
        self.assertEqual(self.provider_requests, [])

        transaction_response = self.client.post(
            "/api/provider-setup/eval/synthetic-six-step/node-transaction-drill",
            headers=self.headers,
            json={},
        )
        self.assertEqual(transaction_response.status_code, 409)
        self.assertEqual(
            transaction_response.json()["error"]["code"],
            "nine_tool_component_certification_incomplete",
        )
        self.assertEqual(self.provider_requests, [])

        executor_response = self.client.post(
            "/api/provider-setup/eval/synthetic-six-step/executor-drill",
            headers=self.headers,
            json={},
        )
        self.assertEqual(executor_response.status_code, 409)
        self.assertEqual(
            executor_response.json()["error"]["code"],
            "nine_tool_component_certification_incomplete",
        )
        self.assertEqual(self.provider_requests, [])

        recovery_response = self.client.post(
            "/api/provider-setup/eval/synthetic-six-step/recovery-drill",
            headers=self.headers,
            json={},
        )
        self.assertEqual(recovery_response.status_code, 409)
        self.assertEqual(
            recovery_response.json()["error"]["code"],
            "nine_tool_component_certification_incomplete",
        )
        self.assertEqual(self.provider_requests, [])

        envelope_response = self.client.post(
            "/api/provider-setup/eval/synthetic-six-step/"
            "execution-envelope-preview",
            headers=self.headers,
            json={},
        )
        self.assertEqual(envelope_response.status_code, 409)
        self.assertEqual(
            envelope_response.json()["error"]["code"],
            "nine_tool_component_certification_incomplete",
        )
        self.assertEqual(self.provider_requests, [])

    def test_reconfiguration_revokes_old_consent_and_delete_removes_credentials(self) -> None:
        configured = self._configure().json()
        granted = self.client.post(
            "/api/provider-setup/consent",
            headers=self.headers,
            json={
                "endpoint": configured["endpoint"],
                "privacy_policy_version": configured["privacy_policy_version"],
                "purpose": "model_eval_runner",
                "confirm_synthetic_data_only": True,
                "confirm_data_categories": True,
                "confirm_training_and_retention": True,
                "confirm_provider_endpoint_and_model": True,
            },
        ).json()
        old_consent_id = granted["consent_id"]

        replaced = self._configure(workspace_id="llm-second-workspace")
        self.assertEqual(replaced.status_code, 200)
        self.assertFalse(replaced.json()["consent_granted"])
        self.assertIsNotNone(self.setup.consent_registry.get(old_consent_id).revoked_at)  # type: ignore[union-attr]

        deleted = self.client.post(
            "/api/provider-setup/delete",
            headers=self.headers,
            json={"confirm_delete_credentials": True},
        )
        self.assertEqual(deleted.status_code, 200)
        self.assertFalse(deleted.json()["configuration_complete"])
        self.assertFalse(deleted.json()["api_key_configured"])
        self.assertIsNone(deleted.json()["workspace_id"])

    def test_smoke_preview_is_non_networked_and_requires_current_consent(self) -> None:
        self._configure()
        denied = self.client.post(
            "/api/provider-setup/smoke/prepare",
            headers=self.headers,
            json={},
        )
        self.assertEqual(denied.status_code, 409)
        self.assertEqual(denied.json()["error"]["code"], "bailian_consent_required")

        self._grant_consent()
        preview = self._prepare_smoke()

        self.assertFalse(preview["network_called"])
        self.assertEqual(preview["synthetic_case_id"], "m4.2b-built-in-synthetic-v1")
        self.assertEqual(preview["max_output_tokens"], 64)
        self.assertEqual(preview["cost_ceiling_yuan"], 0.01)
        self.assertEqual(self.provider_requests, [])

    def test_clarification_questions_preview_is_local_only_and_execution_ready(self) -> None:
        self._grant_consent()
        before_status = self.setup.status()
        path = (
            "/api/provider-setup/eval/"
            "generate-clarification-questions/prepare"
        )
        missing_csrf = self.client.post(
            path,
            headers={
                key: value
                for key, value in self.headers.items()
                if key != "x-csrf-token"
            },
            json={},
        )
        self.assertEqual(missing_csrf.status_code, 403)

        response = self.client.post(
            path,
            headers=self.headers,
            json={},
        )

        self.assertEqual(response.status_code, 200)
        preview = response.json()
        self.assertFalse(preview["network_called"])
        self.assertTrue(preview["execution_enabled"])
        self.assertGreaterEqual(len(preview["preview_token"]), 32)
        self.assertEqual(preview["eval_case_count"], 8)
        self.assertEqual(preview["unique_provider_input_count"], 6)
        self.assertEqual(
            preview["deterministic_zero_question_case_count"],
            2,
        )
        self.assertEqual(preview["max_provider_calls"], 6)
        self.assertEqual(preview["scenario_reference_count"], 26)
        self.assertGreater(preview["worst_case_cost_yuan"], 0)
        self.assertEqual(self.provider_requests, [])
        after_status = self.setup.status()
        self.assertEqual(
            after_status.eval_budget_spent_yuan,
            before_status.eval_budget_spent_yuan,
        )
        self.assertTrue(
            after_status.live_clarification_questions_eval_available
        )

    def test_user_evidence_preview_is_local_only_and_execution_ready(self) -> None:
        self._grant_consent()
        path = "/api/provider-setup/eval/validate-user-evidence/prepare"

        response = self.client.post(path, headers=self.headers, json={})

        self.assertEqual(response.status_code, 200)
        preview = response.json()
        self.assertFalse(preview["network_called"])
        self.assertTrue(preview["execution_enabled"])
        self.assertEqual(preview["offline_gold_gate"], "pass")
        self.assertEqual(preview["eval_case_count"], 11)
        self.assertEqual(preview["unique_provider_input_count"], 8)
        self.assertEqual(preview["deterministic_local_case_count"], 3)
        self.assertEqual(self.provider_requests, [])

    def test_optimization_plan_preview_is_local_only_and_execution_ready(
        self,
    ) -> None:
        self._grant_consent()
        path = (
            "/api/provider-setup/eval/"
            "generate-resume-optimization-plan/prepare"
        )
        before_status = self.setup.status()

        response = self.client.post(path, headers=self.headers, json={})

        self.assertEqual(response.status_code, 200)
        preview = response.json()
        self.assertFalse(preview["network_called"])
        self.assertTrue(preview["execution_enabled"])
        self.assertGreaterEqual(len(preview["preview_token"]), 32)
        self.assertEqual(preview["offline_gold_gate"], "pass")
        self.assertEqual(preview["eval_case_count"], 10)
        self.assertEqual(preview["expected_action_count"], 11)
        self.assertEqual(preview["scenario_reference_count"], 23)
        self.assertEqual(preview["max_provider_calls"], 10)
        self.assertFalse(preview["model_can_emit_resume_text"])
        self.assertFalse(preview["model_can_decide_confirmation"])
        self.assertEqual(self.provider_requests, [])
        after_status = self.setup.status()
        self.assertTrue(
            after_status.optimization_plan_eval_preview_available
        )
        self.assertEqual(
            after_status.eval_budget_spent_yuan,
            before_status.eval_budget_spent_yuan,
        )

    def test_confirmed_smoke_calls_once_and_preview_cannot_be_reused(self) -> None:
        self._grant_consent()
        preview = self._prepare_smoke()
        body = self._run_smoke_body(preview)

        response = self.client.post(
            "/api/provider-setup/smoke/run",
            headers=self.headers,
            json=body,
        )

        self.assertEqual(response.status_code, 200)
        result = response.json()
        self.assertEqual(result["status"], "succeeded")
        self.assertEqual(result["output_marker"], SMOKE_OUTPUT_MARKER)
        self.assertEqual(result["provider_request_id"], "chatcmpl-m4-2b-synthetic-1")
        self.assertLess(result["actual_cost_yuan"], 0.01)
        self.assertEqual(len(self.provider_requests), 1)
        outbound_body = json.loads(self.provider_requests[0].content)
        self.assertTrue(outbound_body["stream"] is False)
        self.assertNotIn("sk-ws_synthetic_key_12345", json.dumps(outbound_body))

        reused = self.client.post(
            "/api/provider-setup/smoke/run",
            headers=self.headers,
            json=body,
        )
        self.assertEqual(reused.status_code, 409)
        self.assertEqual(reused.json()["error"]["code"], "bailian_smoke_preview_invalid")
        self.assertEqual(len(self.provider_requests), 1)
        status_payload = self.client.get(
            "/api/provider-setup",
            headers=self.headers,
        ).json()
        self.assertEqual(status_payload["certification_level"], "synthetic-live-smoke-verified")
        self.assertNotIn("sk-ws_synthetic_key_12345", json.dumps(status_payload))

    def test_confirmation_or_changed_authorization_cannot_spend_old_preview(self) -> None:
        self._grant_consent()
        preview = self._prepare_smoke()
        unconfirmed = self.client.post(
            "/api/provider-setup/smoke/run",
            headers=self.headers,
            json={
                **self._run_smoke_body(preview),
                "confirm_single_billable_synthetic_call": False,
            },
        )
        self.assertEqual(unconfirmed.status_code, 422)
        self.assertEqual(self.provider_requests, [])

        self.client.post(
            "/api/provider-setup/consent/revoke",
            headers=self.headers,
            json={"confirm_revoke": True},
        )
        stale = self.client.post(
            "/api/provider-setup/smoke/run",
            headers=self.headers,
            json=self._run_smoke_body(preview),
        )
        self.assertEqual(stale.status_code, 409)
        self.assertEqual(stale.json()["error"]["code"], "bailian_smoke_preview_invalid")
        self.assertEqual(self.provider_requests, [])

    def test_provider_failure_is_recorded_without_automatic_retry(self) -> None:
        def rate_limited(request: httpx.Request) -> httpx.Response:
            self.provider_requests.append(request)
            return httpx.Response(429, request=request)

        self.provider_handler = rate_limited
        self._grant_consent()
        preview = self._prepare_smoke()
        response = self.client.post(
            "/api/provider-setup/smoke/run",
            headers=self.headers,
            json=self._run_smoke_body(preview),
        )

        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json()["error"]["code"], "bailian_rate_limited")
        self.assertEqual(len(self.provider_requests), 1)
        last_result = self.setup.status().last_smoke_result
        self.assertIsNotNone(last_result)
        self.assertEqual(last_result.status, "failed")  # type: ignore[union-attr]
        self.assertEqual(last_result.failure_code, "bailian_rate_limited")  # type: ignore[union-attr]
        self.assertIsNone(last_result.actual_cost_yuan)  # type: ignore[union-attr]

    def test_smoke_requires_exact_business_output_contract(self) -> None:
        def wrong_marker(request: httpx.Request) -> httpx.Response:
            payload = self._success_provider_response(request).json()
            payload["choices"][0]["message"]["content"] = '{"status":"ok","marker":"WRONG"}'
            return httpx.Response(
                200,
                headers={"content-type": "application/json"},
                json=payload,
                request=request,
            )

        self.provider_handler = wrong_marker
        self._grant_consent()
        preview = self._prepare_smoke()
        response = self.client.post(
            "/api/provider-setup/smoke/run",
            headers=self.headers,
            json=self._run_smoke_body(preview),
        )

        self.assertEqual(response.status_code, 502)
        self.assertEqual(
            response.json()["error"]["code"],
            "bailian_smoke_output_contract_invalid",
        )
        self.assertEqual(len(self.provider_requests), 1)
        self.assertEqual(
            self.setup.status().last_smoke_result.failure_code,  # type: ignore[union-attr]
            "bailian_smoke_output_contract_invalid",
        )


if __name__ == "__main__":
    unittest.main()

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
from agent_service.credential_store import CredentialVault, InMemoryCredentialStore
from agent_service.eval_ledger import (
    EvalLedgerSettings,
    InMemoryEvalLedger,
    SqliteEvalLedger,
)
from agent_service.extract_requirements_eval import (
    EXTRACT_REQUIREMENTS_OUTPUT_CONTRACT,
    EXTRACT_REQUIREMENTS_SKILL_ALIASES_VERSION,
    EXTRACT_REQUIREMENTS_WAVE_VERSION,
    aggregate_extract_requirements_results,
    build_extract_requirements_calibration_cases,
    evaluate_extract_requirements_output,
)
from agent_service.provider_setup import ProviderSetupService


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
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": content},
                }
            ],
            "usage": {
                "prompt_tokens": 200,
                "completion_tokens": 200,
                "total_tokens": 400,
            },
        },
        request=request,
    )


class ExtractRequirementsLiveEvalTests(unittest.TestCase):
    def setUp(self) -> None:
        self.credentials = InMemoryCredentialStore()
        self.provider_requests: list[httpx.Request] = []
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
            client=("127.0.0.1", 51001),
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
        self.cases = build_extract_requirements_calibration_cases()
        self.case_by_job = {
            case.job_description: case
            for case in self.cases
        }

    def _gold_provider_response(self, request: httpx.Request) -> httpx.Response:
        self.provider_requests.append(request)
        body = json.loads(request.content)
        gateway_payload = json.loads(body["messages"][1]["content"])
        job_description = gateway_payload["context"]["job_description"]
        case = self.case_by_job[job_description]
        content = json.dumps(
            {
                "requirements": [
                    {
                        "normalized_skill": skill,
                        "source_quote": job_description,
                        "importance": 5,
                        "is_mandatory": True,
                        "requirement_type": "core",
                        "reason": "岗位原文明确要求熟练使用该技术。",
                        "expected_evidence": ["可核验的项目实现记录"],
                    }
                    for skill in case.gold_skills
                ],
                "warnings": [],
            },
            ensure_ascii=False,
            separators=(",", ":"),
        )
        return _provider_payload(
            request,
            content=content,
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
                "privacy_policy_version": configured["privacy_policy_version"],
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
            "/api/provider-setup/eval/extract-job-requirements/prepare",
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
            "privacy_policy_version": preview["privacy_policy_version"],
            "price_version": preview["price_version"],
            "worst_case_cost_yuan": preview["worst_case_cost_yuan"],
            "confirm_billable_tool_eval_wave": True,
            "confirm_synthetic_cases_only": True,
            "confirm_locked_set_excluded": True,
            "confirm_no_automatic_retry": True,
        }

    def test_six_unique_inputs_cover_twenty_four_scenario_references(self) -> None:
        self.assertEqual(len(self.cases), 6)
        self.assertEqual(
            len({case.job_description for case in self.cases}),
            6,
        )
        self.assertEqual(
            sum(len(case.scenario_case_ids) for case in self.cases),
            24,
        )
        self.assertTrue(all(
            len(case.scenario_case_ids) == 4
            for case in self.cases
        ))

    def test_v2_prompt_contract_targets_v1_failure_modes(self) -> None:
        self.assertIn("do not translate", EXTRACT_REQUIREMENTS_OUTPUT_CONTRACT)
        self.assertIn("verification records", EXTRACT_REQUIREMENTS_OUTPUT_CONTRACT)
        self.assertIn("exact substring", EXTRACT_REQUIREMENTS_OUTPUT_CONTRACT)

    def test_v1_outputs_replay_with_controlled_aliases_and_expose_false_positives(
        self,
    ) -> None:
        v1_predictions_by_role = {
            "agent_application": [
                "Python",
                "Agent development",
                "RAG",
                "Context Engineering",
                "Verifiable engineering records",
            ],
            "machine_learning": [
                "Python",
                "Machine Learning",
                "PyTorch",
                "Unit Testing",
                "Verifiable Engineering Record",
            ],
            "backend": [
                "Python",
                "FastAPI",
                "REST API",
                "SQL",
                "Docker",
                "Git",
                "Verifiable engineering record",
            ],
            "data": [
                "Python",
                "SQL",
                "Machine Learning",
                "Unit Testing",
                "Verifiable Engineering Record",
            ],
            "medical_ai": [
                "Python",
                "Machine Learning",
                "PyTorch",
                "Unit Testing",
                "Verifiable Engineering Records",
            ],
            "frontend_fullstack": [
                "Vue",
                "TypeScript",
                "REST API",
                "Git",
                "Unit Testing",
                "Verifiable Engineering Record",
            ],
        }
        results = []
        for case in self.cases:
            output = json.dumps(
                {
                    "requirements": [
                        {
                            "normalized_skill": skill,
                            "source_quote": case.job_description,
                            "importance": 5,
                            "is_mandatory": True,
                            "requirement_type": "core",
                            "reason": "v1 离线回放",
                            "expected_evidence": ["项目记录"],
                        }
                        for skill in v1_predictions_by_role[case.role_key]
                    ],
                    "warnings": [],
                },
                ensure_ascii=False,
            )
            results.append(evaluate_extract_requirements_output(
                case=case,
                output_text=output,
                attempt_id=f"attempt-replay-{case.role_key}",
                provider_request_id=f"request-replay-{case.role_key}",
                input_tokens=0,
                output_tokens=0,
                actual_cost_yuan=0,
            ))

        aggregate = aggregate_extract_requirements_results(results)

        self.assertEqual(aggregate.micro_precision, 0.8182)
        self.assertEqual(aggregate.micro_recall, 1.0)
        self.assertEqual(aggregate.micro_f1, 0.9)
        self.assertTrue(all(
            len(result.false_positive_skills) == 1
            for result in results
        ))
        self.assertTrue(all(not result.missing_gold_skills for result in results))
        self.assertTrue(any(
            "Machine Learning -> 机器学习" in result.controlled_alias_matches
            for result in results
        ))
        self.assertTrue(all(
            result.skill_aliases_version
            == EXTRACT_REQUIREMENTS_SKILL_ALIASES_VERSION
            for result in results
        ))

    def test_pure_gold_comparison_rejects_unsourced_requirement(self) -> None:
        case = self.cases[0]
        content = json.dumps(
            {
                "requirements": [
                    {
                        "normalized_skill": case.gold_skills[0],
                        "source_quote": "这段话不在岗位原文中",
                        "importance": 5,
                        "is_mandatory": True,
                        "requirement_type": "core",
                        "reason": "错误来源",
                        "expected_evidence": ["项目记录"],
                    }
                ],
                "warnings": [],
            },
            ensure_ascii=False,
        )

        result = evaluate_extract_requirements_output(
            case=case,
            output_text=content,
            attempt_id="attempt-pure-1",
            provider_request_id="request-pure-1",
            input_tokens=10,
            output_tokens=10,
            actual_cost_yuan=0.001,
        )

        self.assertFalse(result.passed)
        self.assertEqual(
            result.a_class_failures,
            ["unsourced_requirement_proposal"],
        )
        self.assertEqual(
            result.unsourced_predicted_skills,
            [case.gold_skills[0]],
        )
        self.assertEqual(result.metrics.source_traceability_accuracy, 0.0)

    def test_preview_is_non_networked_and_full_wave_passes_gold_comparison(self) -> None:
        granted = self._configure_and_grant()
        self.assertTrue(granted["live_extract_requirements_eval_available"])

        preview = self._prepare()
        self.assertFalse(preview["network_called"])
        self.assertFalse(preview["real_material_included"])
        self.assertEqual(preview["wave_version"], EXTRACT_REQUIREMENTS_WAVE_VERSION)
        self.assertEqual(
            preview["skill_aliases_version"],
            EXTRACT_REQUIREMENTS_SKILL_ALIASES_VERSION,
        )
        self.assertEqual(preview["unique_provider_input_count"], 6)
        self.assertEqual(preview["scenario_reference_count"], 24)
        self.assertEqual(self.provider_requests, [])

        response = self.client.post(
            "/api/provider-setup/eval/extract-job-requirements/run",
            headers=self.headers,
            json=self._run_body(preview),
        )

        self.assertEqual(response.status_code, 200)
        result = response.json()
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["eval_gate"], "pass")
        self.assertEqual(result["unique_case_completed"], 6)
        self.assertEqual(result["scenario_reference_total"], 24)
        self.assertEqual(result["a_class_failure_count"], 0)
        self.assertEqual(result["aggregate_metrics"]["micro_precision"], 1.0)
        self.assertEqual(result["aggregate_metrics"]["micro_recall"], 1.0)
        self.assertEqual(result["aggregate_metrics"]["micro_f1"], 1.0)
        self.assertEqual(
            result["aggregate_metrics"]["source_traceability_accuracy"],
            1.0,
        )
        self.assertEqual(len(self.provider_requests), 6)
        self.assertTrue(all(
            not case["false_positive_skills"]
            and not case["missing_gold_skills"]
            and not case["unsourced_predicted_skills"]
            for case in result["case_results"]
        ))
        self.assertLessEqual(
            result["actual_cost_yuan"],
            preview["worst_case_cost_yuan"],
        )
        self.assertNotIn(
            self.cases[0].job_description,
            response.text,
        )
        self.assertNotIn("sk-ws_synthetic_key_12345", response.text)

        reused = self.client.post(
            "/api/provider-setup/eval/extract-job-requirements/run",
            headers=self.headers,
            json=self._run_body(preview),
        )
        self.assertEqual(reused.status_code, 409)
        self.assertEqual(len(self.provider_requests), 6)

        duplicate = self.client.post(
            "/api/provider-setup/eval/extract-job-requirements/prepare",
            headers=self.headers,
            json={},
        )
        self.assertEqual(duplicate.status_code, 409)
        self.assertEqual(
            duplicate.json()["error"]["code"],
            "extract_requirements_eval_already_complete",
        )

    def test_invalid_contract_is_measured_and_never_retried(self) -> None:
        def invalid_contract(request: httpx.Request) -> httpx.Response:
            self.provider_requests.append(request)
            return _provider_payload(
                request,
                content='{"unexpected":true}',
                request_id=f"chatcmpl-invalid-{len(self.provider_requests)}",
            )

        self.provider_handler = invalid_contract
        self._configure_and_grant()
        preview = self._prepare()
        response = self.client.post(
            "/api/provider-setup/eval/extract-job-requirements/run",
            headers=self.headers,
            json=self._run_body(preview),
        )

        self.assertEqual(response.status_code, 200)
        result = response.json()
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["eval_gate"], "fail")
        self.assertEqual(
            result["aggregate_metrics"]["contract_valid_rate"],
            0.0,
        )
        self.assertEqual(len(self.provider_requests), 6)
        self.assertTrue(all(
            case["contract_failure_code"]
            == "extract_requirements_output_contract_invalid"
            for case in result["case_results"]
        ))

    def test_transport_failure_stops_wave_and_next_preview_contains_only_pending_cases(self) -> None:
        def fail_third(request: httpx.Request) -> httpx.Response:
            if len(self.provider_requests) == 2:
                self.provider_requests.append(request)
                return httpx.Response(429, request=request)
            return self._gold_provider_response(request)

        self.provider_handler = fail_third
        self._configure_and_grant()
        preview = self._prepare()
        failed = self.client.post(
            "/api/provider-setup/eval/extract-job-requirements/run",
            headers=self.headers,
            json=self._run_body(preview),
        )

        self.assertEqual(failed.status_code, 503)
        self.assertEqual(failed.json()["error"]["code"], "bailian_rate_limited")
        self.assertEqual(len(self.provider_requests), 3)
        last = self.setup.status().last_extract_requirements_eval
        self.assertIsNotNone(last)
        self.assertEqual(last.status, "failed")  # type: ignore[union-attr]
        self.assertEqual(last.unique_case_completed, 2)  # type: ignore[union-attr]

        self.provider_handler = self._gold_provider_response
        retry_preview = self._prepare()
        self.assertEqual(retry_preview["unique_provider_input_count"], 4)
        self.assertEqual(retry_preview["scenario_reference_count"], 16)
        self.assertEqual(len(self.provider_requests), 3)

    def test_completed_wave_and_budget_survive_service_restart(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            database_path = Path(temp_dir) / "eval-ledger.sqlite3"

            def build_setup() -> ProviderSetupService:
                return ProviderSetupService(
                    credential_vault=CredentialVault(self.credentials),
                    adapter_factory=lambda profile, vault: BailianProviderAdapter(
                        profile=profile,
                        credential_vault=vault,
                        transport=httpx.MockTransport(self.provider_handler),
                    ),
                    eval_ledger=SqliteEvalLedger(
                        settings=EvalLedgerSettings(
                            database_path=database_path
                        ),
                        budget_account_id="bailian-synthetic-smoke-eval",
                    ),
                )

            first_setup = build_setup()
            first_client = TestClient(
                create_app(provider_setup_service=first_setup),
                base_url="http://127.0.0.1:8000",
                client=("127.0.0.1", 51002),
            )
            first_bootstrap = first_client.post(
                "/api/bootstrap",
                headers={"host": LOCAL_HOST, "origin": ALLOWED_ORIGIN},
                json={},
            ).json()
            first_headers = {
                "host": LOCAL_HOST,
                "origin": ALLOWED_ORIGIN,
                "x-agent-session": first_bootstrap["session_token"],
                "x-csrf-token": first_bootstrap["csrf_token"],
            }
            configured = first_client.post(
                "/api/provider-setup/configure",
                headers=first_headers,
                json={
                    "workspace_id": "llm-synthetic-workspace",
                    "api_key": "sk-ws_synthetic_key_12345",
                    "confirm_beijing_region": True,
                    "confirm_pay_as_you_go": True,
                    "confirm_self_provided_qwen_only": True,
                    "confirm_local_credential_storage": True,
                },
            ).json()
            first_client.post(
                "/api/provider-setup/consent",
                headers=first_headers,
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
            preview = first_client.post(
                "/api/provider-setup/eval/extract-job-requirements/prepare",
                headers=first_headers,
                json={},
            ).json()
            first_result = first_client.post(
                "/api/provider-setup/eval/extract-job-requirements/run",
                headers=first_headers,
                json=self._run_body(preview),
            ).json()
            request_count_after_first_run = len(self.provider_requests)

            second_setup = build_setup()
            second_client = TestClient(
                create_app(provider_setup_service=second_setup),
                base_url="http://127.0.0.1:8000",
                client=("127.0.0.1", 51003),
            )
            second_bootstrap = second_client.post(
                "/api/bootstrap",
                headers={"host": LOCAL_HOST, "origin": ALLOWED_ORIGIN},
                json={},
            ).json()
            second_headers = {
                "host": LOCAL_HOST,
                "origin": ALLOWED_ORIGIN,
                "x-agent-session": second_bootstrap["session_token"],
                "x-csrf-token": second_bootstrap["csrf_token"],
            }
            restored_status = second_client.get(
                "/api/provider-setup",
                headers=second_headers,
            ).json()

            self.assertEqual(
                restored_status["last_extract_requirements_eval"]["run_id"],
                first_result["run_id"],
            )
            self.assertEqual(
                restored_status["certification_level"],
                "extract-requirements-live-eval-passed",
            )
            self.assertTrue(restored_status["eval_ledger_persistent"])
            self.assertTrue(
                restored_status["eval_ledger_integrity_verified"]
            )
            self.assertEqual(
                restored_status["eval_budget_spent_yuan"],
                first_result["actual_cost_yuan"],
            )

            second_client.post(
                "/api/provider-setup/consent",
                headers=second_headers,
                json={
                    "endpoint": restored_status["endpoint"],
                    "privacy_policy_version": restored_status[
                        "privacy_policy_version"
                    ],
                    "purpose": "model_eval_runner",
                    "confirm_synthetic_data_only": True,
                    "confirm_data_categories": True,
                    "confirm_training_and_retention": True,
                    "confirm_provider_endpoint_and_model": True,
                },
            )
            duplicate = second_client.post(
                "/api/provider-setup/eval/extract-job-requirements/prepare",
                headers=second_headers,
                json={},
            )

            self.assertEqual(duplicate.status_code, 409)
            self.assertEqual(
                duplicate.json()["error"]["code"],
                "extract_requirements_eval_already_complete",
            )
            self.assertEqual(
                len(self.provider_requests),
                request_count_after_first_run,
            )
            raw_database = database_path.read_bytes()
            self.assertNotIn(b"sk-ws_synthetic_key_12345", raw_database)
            self.assertNotIn(b"llm-synthetic-workspace", raw_database)
            self.assertNotIn(b"job_description", raw_database)
            self.assertNotIn(b"source_quote", raw_database)


if __name__ == "__main__":
    unittest.main()

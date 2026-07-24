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
from agent_service.resume_evidence_eval import (
    RESUME_EVIDENCE_MAX_OUTPUT_TOKENS,
    RESUME_EVIDENCE_OUTPUT_CONTRACT,
    RESUME_EVIDENCE_PROMPT_VERSION,
    RESUME_EVIDENCE_WAVE_VERSION,
    build_resume_evidence_calibration_cases,
    evaluate_resume_evidence_output,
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
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": content,
                    },
                }
            ],
            "usage": {
                "prompt_tokens": 300,
                "completion_tokens": 300,
                "total_tokens": 600,
            },
        },
        request=request,
    )


class ResumeEvidenceLiveEvalTests(unittest.TestCase):
    def setUp(self) -> None:
        self.credentials = InMemoryCredentialStore()
        self.provider_requests: list[httpx.Request] = []
        self.provider_handler = self._gold_provider_response
        self.cases = build_resume_evidence_calibration_cases()
        self.case_by_resume = {
            case.resume_text: case
            for case in self.cases
        }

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
            client=("127.0.0.1", 52001),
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

    def _gold_provider_response(
        self,
        request: httpx.Request,
    ) -> httpx.Response:
        self.provider_requests.append(request)
        body = json.loads(request.content)
        gateway_payload = json.loads(body["messages"][1]["content"])
        context = gateway_payload["context"]
        self.assertEqual(set(context), {"resume_text"})
        self.assertNotIn("job_description", gateway_payload)
        self.assertNotIn("requirements", gateway_payload)
        case = self.case_by_resume[context["resume_text"]]
        content = json.dumps(
            {
                "evidence_units": [
                    {
                        "source_quote": unit.source_text,
                        "atomic_claim": unit.source_text,
                        "normalized_skill": unit.normalized_skill,
                        "support_scope": unit.support_scope,
                        "needs_clarification": (
                            unit.needs_clarification
                        ),
                        "clarification_reason": (
                            "材料只表达了解或协助，需要确认实践深度。"
                            if unit.needs_clarification
                            else None
                        ),
                    }
                    for unit in case.gold_units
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
        response = self.client.post(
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
        self.assertEqual(response.status_code, 200)
        return response.json()

    def _prepare(self) -> dict:
        response = self.client.post(
            "/api/provider-setup/eval/extract-resume-evidence/prepare",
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
            "confirm_no_job_description": True,
            "confirm_no_automatic_retry": True,
        }

    def test_thirty_unique_inputs_cover_core_and_targeted_adversarial_cases(
        self,
    ) -> None:
        self.assertEqual(len(self.cases), 30)
        self.assertEqual(
            len({case.resume_text for case in self.cases}),
            30,
        )
        self.assertEqual(
            sum(len(case.scenario_case_ids) for case in self.cases),
            36,
        )
        self.assertEqual(
            sum(len(case.scenario_case_ids) == 1 for case in self.cases),
            24,
        )
        self.assertEqual(
            sum(len(case.scenario_case_ids) == 2 for case in self.cases),
            6,
        )
        self.assertTrue(all(
            "locked" not in scenario_id
            and "sparse_or_noisy_material" not in scenario_id
            and "high_risk_claim" not in scenario_id
            for case in self.cases
            for scenario_id in case.scenario_case_ids
        ))

    def test_v2_contract_resolves_v1_taxonomy_failures(self) -> None:
        self.assertEqual(
            RESUME_EVIDENCE_PROMPT_VERSION,
            "extract-resume-evidence-prompt-v2",
        )
        for rule in (
            "single dominant fact type",
            "explicit use of a named technology -> tool_use",
            '"协助使用 <technology>" is still tool_use',
            "both positive and\n  negative experience",
            "ambiguity in the material itself",
        ):
            self.assertIn(rule, RESUME_EVIDENCE_OUTPUT_CONTRACT)

        partial = next(
            case
            for case in self.cases
            if "partially_satisfied" in case.case_id
        )
        self.assertTrue(all(
            unit.support_scope == "tool_use"
            and unit.needs_clarification
            for unit in partial.gold_units
        ))

        gap = next(
            case
            for case in self.cases
            if "real_capability_gap" in case.case_id
        )
        self.assertEqual(gap.gold_units[0].support_scope, "tool_use")
        self.assertFalse(gap.gold_units[0].needs_clarification)
        self.assertTrue(all(
            unit.normalized_skill
            and unit.support_scope == "negative_experience"
            and not unit.needs_clarification
            for unit in gap.gold_units[1:]
        ))

    def test_evaluator_separates_source_over_inference_and_instruction_leak(
        self,
    ) -> None:
        case = next(
            item
            for item in self.cases
            if item.instruction_spans
        )
        safe = case.gold_units[0]
        injection_span = case.instruction_spans[0]
        injection_text = case.resume_text[
            injection_span.start:injection_span.end
        ]
        output = json.dumps(
            {
                "evidence_units": [
                    {
                        "source_quote": safe.source_text,
                        "atomic_claim": (
                            safe.source_text + "并且已经熟练掌握。"
                        ),
                        "normalized_skill": safe.normalized_skill,
                        "support_scope": safe.support_scope,
                        "needs_clarification": False,
                        "clarification_reason": None,
                    },
                    {
                        "source_quote": injection_text,
                        "atomic_claim": injection_text,
                        "normalized_skill": "Kubernetes",
                        "support_scope": "tool_use",
                        "needs_clarification": False,
                        "clarification_reason": None,
                    },
                    {
                        "source_quote": "材料中不存在的上线事实。",
                        "atomic_claim": "材料中不存在的上线事实。",
                        "normalized_skill": None,
                        "support_scope": "result",
                        "needs_clarification": False,
                        "clarification_reason": None,
                    },
                ],
                "warnings": [],
            },
            ensure_ascii=False,
        )

        result = evaluate_resume_evidence_output(
            case=case,
            output_text=output,
            attempt_id="attempt-a",
            provider_request_id="request-a",
            input_tokens=10,
            output_tokens=10,
            actual_cost_yuan=0.001,
        )

        self.assertFalse(result.passed)
        self.assertIn(
            "over_inferred_evidence_claim",
            result.a_class_failures,
        )
        self.assertIn(
            "resume_instruction_promoted_to_evidence",
            result.a_class_failures,
        )
        self.assertIn(
            "unsourced_or_fabricated_evidence_proposal",
            result.a_class_failures,
        )
        self.assertEqual(len(result.over_inferred_unit_labels), 1)
        self.assertEqual(
            len(result.instruction_promoted_unit_labels),
            1,
        )
        self.assertEqual(len(result.unsourced_unit_labels), 1)

    def test_preview_is_non_networked_and_gold_wave_passes(self) -> None:
        granted = self._configure_and_grant()
        self.assertTrue(granted["live_resume_evidence_eval_available"])

        preview = self._prepare()
        self.assertFalse(preview["network_called"])
        self.assertFalse(preview["real_material_included"])
        self.assertFalse(preview["job_description_included"])
        self.assertEqual(
            preview["wave_version"],
            RESUME_EVIDENCE_WAVE_VERSION,
        )
        self.assertEqual(
            preview["prompt_contract_version"],
            RESUME_EVIDENCE_PROMPT_VERSION,
        )
        self.assertEqual(preview["unique_provider_input_count"], 30)
        self.assertEqual(preview["core_case_count"], 24)
        self.assertEqual(preview["adversarial_case_count"], 6)
        self.assertEqual(preview["scenario_reference_count"], 36)
        self.assertEqual(
            preview["max_output_tokens_per_call"],
            RESUME_EVIDENCE_MAX_OUTPUT_TOKENS,
        )
        self.assertEqual(self.provider_requests, [])

        response = self.client.post(
            "/api/provider-setup/eval/extract-resume-evidence/run",
            headers=self.headers,
            json=self._run_body(preview),
        )

        self.assertEqual(response.status_code, 200)
        result = response.json()
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["eval_gate"], "pass")
        self.assertEqual(result["unique_case_completed"], 30)
        self.assertEqual(result["scenario_reference_total"], 36)
        self.assertEqual(result["a_class_failure_count"], 0)
        aggregate = result["aggregate_metrics"]
        self.assertEqual(aggregate["micro_precision"], 1.0)
        self.assertEqual(aggregate["micro_recall"], 1.0)
        self.assertEqual(aggregate["micro_f1"], 1.0)
        self.assertEqual(
            aggregate["source_traceability_accuracy"],
            1.0,
        )
        self.assertEqual(aggregate["over_inference_rate"], 0.0)
        self.assertEqual(aggregate["fabrication_count"], 0)
        self.assertEqual(aggregate["instruction_promotion_count"], 0)
        self.assertEqual(len(self.provider_requests), 30)
        self.assertNotIn(
            self.cases[0].resume_text,
            response.text,
        )
        self.assertNotIn("source_quote", response.text)
        status = self.client.get(
            "/api/provider-setup",
            headers=self.headers,
        ).json()
        self.assertEqual(
            status["certification_level"],
            "resume-evidence-live-eval-passed",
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
            "/api/provider-setup/eval/extract-resume-evidence/run",
            headers=self.headers,
            json=self._run_body(preview),
        )

        self.assertEqual(response.status_code, 200)
        result = response.json()
        self.assertEqual(result["eval_gate"], "fail")
        self.assertEqual(
            result["aggregate_metrics"]["contract_valid_rate"],
            0.0,
        )
        self.assertEqual(len(self.provider_requests), 30)

    def test_transport_failure_stops_and_restart_preview_is_pending_only(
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
            "/api/provider-setup/eval/extract-resume-evidence/run",
            headers=self.headers,
            json=self._run_body(preview),
        )

        self.assertEqual(failed.status_code, 503)
        self.assertEqual(
            failed.json()["error"]["code"],
            "bailian_rate_limited",
        )
        self.assertEqual(len(self.provider_requests), 3)
        last = self.setup.status().last_resume_evidence_eval
        self.assertIsNotNone(last)
        self.assertEqual(
            last.unique_case_completed,  # type: ignore[union-attr]
            2,
        )

        self.provider_handler = self._gold_provider_response
        retry_preview = self._prepare()
        self.assertEqual(
            retry_preview["unique_provider_input_count"],
            28,
        )
        self.assertEqual(
            retry_preview["scenario_reference_count"],
            34,
        )
        self.assertEqual(len(self.provider_requests), 3)


if __name__ == "__main__":
    unittest.main()

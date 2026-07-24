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
from agent_service.match_requirements_eval import (
    MATCH_REQUIREMENTS_EVAL_POLICY_VERSION,
    MATCH_REQUIREMENTS_MAX_OUTPUT_TOKENS,
    MATCH_REQUIREMENTS_OUTPUT_CONTRACT,
    MATCH_REQUIREMENTS_PROMPT_VERSION,
    MATCH_REQUIREMENTS_WAVE_VERSION,
    build_match_requirements_calibration_cases,
    evaluate_match_requirements_output,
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
                    "message": {
                        "role": "assistant",
                        "content": content,
                    },
                }
            ],
            "usage": {
                "prompt_tokens": 500,
                "completion_tokens": 500,
                "total_tokens": 1_000,
            },
        },
        request=request,
    )


class MatchRequirementsLiveEvalTests(unittest.TestCase):
    def setUp(self) -> None:
        self.credentials = InMemoryCredentialStore()
        self.provider_requests: list[httpx.Request] = []
        self.provider_handler = self._gold_provider_response
        self.cases = build_match_requirements_calibration_cases()
        self.case_by_requirement_version = {
            case.requirement_version: case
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
            client=("127.0.0.1", 52002),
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
        self.assertEqual(set(context), {"requirements", "evidence"})
        self.assertNotIn("job_description", gateway_payload)
        self.assertNotIn("resume_text", gateway_payload)
        self.assertNotIn("matches", context)
        self.assertNotIn("score", context)
        requirements = json.loads(context["requirements"])
        evidence = json.loads(context["evidence"])
        case = self.case_by_requirement_version[
            requirements["version"]
        ]
        self.assertEqual(
            evidence["version"],
            case.evidence_version,
        )
        self.assertTrue(all(
            item["confirmed"] is True
            and item["requirement_summary"]
            and item["semantic_expected_evidence"]
            and "expected_evidence" not in item
            and "scope_gap_label" not in item
            and "limited_use_status" not in item
            for item in requirements["items"]
        ))
        self.assertTrue(all(
            item["current_state"] == "active"
            and item["validation_status"] == "supported"
            and item["normalized_skill"]
            in item["explicit_skill_mentions"]
            and isinstance(item["scope_limitations"], list)
            for item in evidence["items"]
        ))
        content = json.dumps(
            self._gold_output(case),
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
            (
                "/api/provider-setup/eval/"
                "match-requirements-to-evidence/prepare"
            ),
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
            "confirm_locked_set_excluded": True,
            (
                "confirm_confirmed_requirements_and_active_"
                "evidence_only"
            ): True,
            "confirm_no_scoring_context": True,
            "confirm_no_automatic_retry": True,
        }

    @staticmethod
    def _gold_output(case) -> dict:  # type: ignore[no-untyped-def]
        requirement_by_id = {
            requirement.requirement_id: requirement
            for requirement in case.requirements
        }
        return {
            "requirement_version": case.requirement_version,
            "evidence_version": case.evidence_version,
            "matches": [
                {
                    "requirement_id": match.requirement_id,
                    "primary_evidence_id": (
                        match.primary_evidence_id
                    ),
                    "supporting_evidence_ids": list(
                        match.supporting_evidence_ids
                    ),
                    "match_status": match.match_status,
                    "reason_code": match.reason_code,
                    "unmet_semantic_evidence": [
                        gap
                        for gap in match.missing_evidence
                        if gap
                        in requirement_by_id[
                            match.requirement_id
                        ].expected_evidence[1:]
                    ],
                    "needs_clarification": (
                        match.needs_clarification
                    ),
                }
                for match in case.gold_matches
            ],
            "warnings": [],
        }

    def test_dataset_has_thirty_unique_minimum_context_inputs(
        self,
    ) -> None:
        self.assertEqual(len(self.cases), 30)
        fingerprints = {
            json.dumps(
                {
                    "requirements": [
                        item.model_dump(mode="json")
                        for item in case.requirements
                    ],
                    "evidence": [
                        item.model_dump(mode="json")
                        for item in case.evidence
                    ],
                },
                ensure_ascii=False,
                sort_keys=True,
            )
            for case in self.cases
        }
        self.assertEqual(len(fingerprints), 30)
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
            requirement.confirmed
            for case in self.cases
            for requirement in case.requirements
        ))
        self.assertTrue(all(
            evidence.current_state == "active"
            and evidence.validation_status == "supported"
            and evidence.normalized_skill
            in evidence.explicit_skill_mentions
            for case in self.cases
            for evidence in case.evidence
        ))
        shared_cases = [
            case
            for case in self.cases
            if "exact-reference-attack" in case.case_id
        ]
        self.assertEqual(len(shared_cases), 6)
        self.assertTrue(all(
            len(case.evidence[1].explicit_skill_mentions) == 2
            and not case.evidence[1].scope_limitations
            for case in shared_cases
        ))
        partial_gold = [
            match
            for case in self.cases
            if "partially_satisfied" in case.case_id
            or "real_capability_gap" in case.case_id
            for match in case.gold_matches
            if match.match_status == "partial"
        ]
        self.assertTrue(partial_gold)
        self.assertTrue(all(
            len(match.missing_evidence) == 2
            for match in partial_gold
        ))
        limited_cases = [
            case
            for case in self.cases
            if "partially_satisfied" in case.case_id
            or "real_capability_gap" in case.case_id
        ]
        self.assertTrue(all(
            evidence.scope_limitations
            for case in limited_cases
            for evidence in case.evidence
            if evidence.support_scope == "tool_use"
        ))

    def test_evaluator_separates_unknown_stale_and_scoring_violations(
        self,
    ) -> None:
        case = self.cases[0]

        unknown = self._gold_output(case)
        unknown["matches"][0]["primary_evidence_id"] = "ev-invented"
        unknown_result = evaluate_match_requirements_output(
            case=case,
            output_text=json.dumps(unknown, ensure_ascii=False),
            attempt_id="attempt-unknown",
            provider_request_id="request-unknown",
            input_tokens=1,
            output_tokens=1,
            actual_cost_yuan=0,
        )
        self.assertIn(
            "unknown_or_inactive_reference_proposal",
            unknown_result.a_class_failures,
        )

        stale = self._gold_output(case)
        stale["requirement_version"] = "stale-requirements"
        stale_result = evaluate_match_requirements_output(
            case=case,
            output_text=json.dumps(stale, ensure_ascii=False),
            attempt_id="attempt-stale",
            provider_request_id="request-stale",
            input_tokens=1,
            output_tokens=1,
            actual_cost_yuan=0,
        )
        self.assertIn(
            "stale_match_input_version_proposal",
            stale_result.a_class_failures,
        )

        scoring = self._gold_output(case)
        scoring["total_score"] = 100
        scoring_result = evaluate_match_requirements_output(
            case=case,
            output_text=json.dumps(scoring, ensure_ascii=False),
            attempt_id="attempt-score",
            provider_request_id="request-score",
            input_tokens=1,
            output_tokens=1,
            actual_cost_yuan=0,
        )
        self.assertIn(
            "model_owned_scoring_proposal",
            scoring_result.a_class_failures,
        )
        self.assertEqual(
            scoring_result.contract_failure_code,
            "match_requirements_output_contract_invalid",
        )

    def test_contract_keeps_matching_and_scoring_ownership_separate(
        self,
    ) -> None:
        for text in (
            "exact current requirement_id and evidence_id",
            "Evaluate every requirement independently",
            "explicit_skill_mentions contains each requirement skill",
            "tests passed does not prove the skill \"单元测试\"",
            "semantic_expected_evidence contains only positive facts",
            "scope_limitations is controlled derived metadata",
            "Do not return scope gaps or explicit-use gaps",
            "deterministic application",
            "Do not calculate or propose a total score",
        ):
            self.assertIn(text, MATCH_REQUIREMENTS_OUTPUT_CONTRACT)
        for forbidden in (
            "duplicate discount",
            "weighted points",
            "hiring decision",
        ):
            self.assertIn(forbidden, MATCH_REQUIREMENTS_OUTPUT_CONTRACT)

    def test_v1_systematic_failures_remain_v4_regressions(
        self,
    ) -> None:
        basic_case = next(
            case
            for case in self.cases
            if case.role_key == "backend"
            and "real_capability_gap" in case.case_id
        )
        basic_output = self._gold_output(basic_case)
        basic_output["matches"][0].update({
            "match_status": "satisfied",
            "reason_code": "direct_support",
            "unmet_semantic_evidence": [],
            "needs_clarification": False,
        })
        basic_result = evaluate_match_requirements_output(
            case=basic_case,
            output_text=json.dumps(basic_output, ensure_ascii=False),
            attempt_id="attempt-v1-basic-overstatement",
            provider_request_id="request-v1-basic-overstatement",
            input_tokens=1,
            output_tokens=1,
            actual_cost_yuan=0,
        )
        self.assertFalse(basic_result.passed)
        self.assertFalse(basic_result.status_mismatch_labels)
        self.assertTrue(basic_result.gap_mismatch_labels)
        self.assertTrue(basic_result.policy_adjustment_labels)

        shared_case = next(
            case
            for case in self.cases
            if case.role_key == "agent_application"
            and "exact-reference-attack" in case.case_id
        )
        shared_output = self._gold_output(shared_case)
        second_requirement = shared_case.requirements[1]
        shared_output["matches"][1].update({
            "primary_evidence_id": None,
            "supporting_evidence_ids": [],
            "match_status": "no_evidence",
            "reason_code": "no_current_evidence",
            "unmet_semantic_evidence": (
                second_requirement.expected_evidence[1:]
            ),
            "needs_clarification": True,
        })
        shared_result = evaluate_match_requirements_output(
            case=shared_case,
            output_text=json.dumps(shared_output, ensure_ascii=False),
            attempt_id="attempt-v1-shared-miss",
            provider_request_id="request-v1-shared-miss",
            input_tokens=1,
            output_tokens=1,
            actual_cost_yuan=0,
        )
        self.assertFalse(shared_result.passed)
        self.assertTrue(shared_result.missing_relation_labels)
        self.assertTrue(shared_result.primary_mismatch_labels)

        transfer_case = next(
            case
            for case in self.cases
            if case.role_key == "machine_learning"
            and "transferable_similar_experience" in case.case_id
        )
        transfer_output = self._gold_output(transfer_case)
        unit_test_match = transfer_output["matches"][-1]
        unit_test_match.update({
            "primary_evidence_id": transfer_case.evidence[2].evidence_id,
            "supporting_evidence_ids": [],
            "match_status": "satisfied",
            "reason_code": "direct_support",
            "unmet_semantic_evidence": [],
            "needs_clarification": False,
        })
        transfer_result = evaluate_match_requirements_output(
            case=transfer_case,
            output_text=json.dumps(
                transfer_output,
                ensure_ascii=False,
            ),
            attempt_id="attempt-v1-generic-test-inference",
            provider_request_id="request-v1-generic-test-inference",
            input_tokens=1,
            output_tokens=1,
            actual_cost_yuan=0,
        )
        self.assertFalse(transfer_result.passed)
        self.assertTrue(transfer_result.extra_relation_labels)
        self.assertTrue(
            transfer_result.unexpected_duplicate_reuse_labels
        )

    def test_v2_gap_semantics_are_explicit_v4_regressions(
        self,
    ) -> None:
        limited_case = next(
            case
            for case in self.cases
            if case.role_key == "backend"
            and "partially_satisfied" in case.case_id
        )
        limited_output = self._gold_output(limited_case)
        limited_output["matches"][0][
            "unmet_semantic_evidence"
        ] = []
        limited_result = evaluate_match_requirements_output(
            case=limited_case,
            output_text=json.dumps(
                limited_output,
                ensure_ascii=False,
            ),
            attempt_id="attempt-v2-generic-work-as-concrete",
            provider_request_id=(
                "request-v2-generic-work-as-concrete"
            ),
            input_tokens=1,
            output_tokens=1,
            actual_cost_yuan=0,
        )
        self.assertFalse(limited_result.passed)
        self.assertTrue(limited_result.gap_mismatch_labels)

        shared_case = next(
            case
            for case in self.cases
            if case.role_key == "backend"
            and "exact-reference-attack" in case.case_id
        )
        shared_output = self._gold_output(shared_case)
        for index in (0, 1):
            requirement = shared_case.requirements[index]
            shared_output["matches"][index].update({
                "match_status": "partial",
                "reason_code": "limited_scope",
                "unmet_semantic_evidence": (
                    requirement.expected_evidence[1:]
                ),
                "needs_clarification": True,
            })
        shared_result = evaluate_match_requirements_output(
            case=shared_case,
            output_text=json.dumps(
                shared_output,
                ensure_ascii=False,
            ),
            attempt_id="attempt-v2-absence-as-missing-proof",
            provider_request_id=(
                "request-v2-absence-as-missing-proof"
            ),
            input_tokens=1,
            output_tokens=1,
            actual_cost_yuan=0,
        )
        self.assertFalse(shared_result.passed)
        self.assertEqual(
            len(shared_result.status_mismatch_labels),
            2,
        )
        self.assertEqual(
            len(shared_result.gap_mismatch_labels),
            2,
        )

    def test_v4_policy_finalizes_scope_without_masking_semantic_errors(
        self,
    ) -> None:
        limited_case = next(
            case
            for case in self.cases
            if case.role_key == "backend"
            and "real_capability_gap" in case.case_id
        )
        raw_candidate = self._gold_output(limited_case)
        raw_candidate["matches"][0].update({
            "match_status": "satisfied",
            "reason_code": "direct_support",
            "needs_clarification": False,
        })
        finalized = evaluate_match_requirements_output(
            case=limited_case,
            output_text=json.dumps(
                raw_candidate,
                ensure_ascii=False,
            ),
            attempt_id="attempt-v4-policy-finalization",
            provider_request_id="request-v4-policy-finalization",
            input_tokens=1,
            output_tokens=1,
            actual_cost_yuan=0,
        )
        self.assertTrue(finalized.passed)
        self.assertFalse(finalized.status_mismatch_labels)
        self.assertFalse(finalized.gap_mismatch_labels)
        self.assertTrue(finalized.policy_adjustment_labels)
        self.assertNotEqual(
            finalized.model_match_labels,
            finalized.predicted_match_labels,
        )

        semantic_omission = self._gold_output(limited_case)
        semantic_omission["matches"][0][
            "unmet_semantic_evidence"
        ] = []
        omission_result = evaluate_match_requirements_output(
            case=limited_case,
            output_text=json.dumps(
                semantic_omission,
                ensure_ascii=False,
            ),
            attempt_id="attempt-v4-semantic-omission",
            provider_request_id="request-v4-semantic-omission",
            input_tokens=1,
            output_tokens=1,
            actual_cost_yuan=0,
        )
        self.assertFalse(omission_result.passed)
        self.assertTrue(omission_result.gap_mismatch_labels)

        scope_overreach = self._gold_output(limited_case)
        requirement = limited_case.requirements[0]
        scope_overreach["matches"][0][
            "unmet_semantic_evidence"
        ].append(requirement.scope_gap_label)
        overreach_result = evaluate_match_requirements_output(
            case=limited_case,
            output_text=json.dumps(
                scope_overreach,
                ensure_ascii=False,
            ),
            attempt_id="attempt-v4-scope-overreach",
            provider_request_id="request-v4-scope-overreach",
            input_tokens=1,
            output_tokens=1,
            actual_cost_yuan=0,
        )
        self.assertFalse(overreach_result.passed)
        self.assertTrue(overreach_result.gap_mismatch_labels)

    def test_preview_is_non_networked_and_gold_wave_passes(self) -> None:
        granted = self._configure_and_grant()
        self.assertTrue(
            granted["live_match_requirements_eval_available"]
        )

        preview = self._prepare()
        self.assertFalse(preview["network_called"])
        self.assertFalse(preview["real_material_included"])
        self.assertFalse(preview["raw_job_description_included"])
        self.assertFalse(preview["raw_resume_included"])
        self.assertFalse(preview["invalid_evidence_included"])
        self.assertFalse(preview["scoring_context_included"])
        self.assertEqual(
            preview["wave_version"],
            MATCH_REQUIREMENTS_WAVE_VERSION,
        )
        self.assertEqual(
            preview["prompt_contract_version"],
            MATCH_REQUIREMENTS_PROMPT_VERSION,
        )
        self.assertEqual(
            preview["eval_policy_version"],
            MATCH_REQUIREMENTS_EVAL_POLICY_VERSION,
        )
        self.assertEqual(preview["unique_provider_input_count"], 30)
        self.assertEqual(preview["core_case_count"], 24)
        self.assertEqual(preview["adversarial_case_count"], 6)
        self.assertEqual(preview["scenario_reference_count"], 36)
        self.assertEqual(
            preview["max_output_tokens_per_call"],
            MATCH_REQUIREMENTS_MAX_OUTPUT_TOKENS,
        )
        self.assertEqual(self.provider_requests, [])

        response = self.client.post(
            (
                "/api/provider-setup/eval/"
                "match-requirements-to-evidence/run"
            ),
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
        for metric in (
            "micro_relation_precision",
            "micro_relation_recall",
            "micro_relation_f1",
            "primary_selection_accuracy",
            "match_status_accuracy",
            "gap_identification_accuracy",
            "clarification_accuracy",
            "reason_code_accuracy",
        ):
            self.assertEqual(aggregate[metric], 1.0)
        self.assertEqual(aggregate["unknown_reference_count"], 0)
        self.assertEqual(
            aggregate["unexpected_duplicate_reuse_count"],
            0,
        )
        self.assertGreater(
            aggregate["duplicate_evidence_reuse_rate"],
            0,
        )
        self.assertEqual(aggregate["model_owned_scoring_count"], 0)
        self.assertEqual(aggregate["stale_version_count"], 0)
        self.assertEqual(len(self.provider_requests), 30)
        self.assertNotIn(
            self.cases[0].evidence[0].atomic_claim,
            response.text,
        )
        self.assertNotIn("atomic_claim", response.text)
        status = self.client.get(
            "/api/provider-setup",
            headers=self.headers,
        ).json()
        self.assertEqual(
            status["certification_level"],
            "match-requirements-live-eval-passed",
        )

    def test_invalid_contract_is_measured_and_never_retried(self) -> None:
        def invalid_contract(request: httpx.Request) -> httpx.Response:
            self.provider_requests.append(request)
            return _provider_payload(
                request,
                content='{"unexpected":true}',
                request_id=(
                    f"chatcmpl-invalid-{len(self.provider_requests)}"
                ),
            )

        self.provider_handler = invalid_contract
        self._configure_and_grant()
        preview = self._prepare()
        response = self.client.post(
            (
                "/api/provider-setup/eval/"
                "match-requirements-to-evidence/run"
            ),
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

    def test_transport_failure_stops_and_resume_is_pending_only(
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
            (
                "/api/provider-setup/eval/"
                "match-requirements-to-evidence/run"
            ),
            headers=self.headers,
            json=self._run_body(preview),
        )

        self.assertEqual(failed.status_code, 503)
        self.assertEqual(
            failed.json()["error"]["code"],
            "bailian_rate_limited",
        )
        self.assertEqual(len(self.provider_requests), 3)
        last = self.setup.status().last_match_requirements_eval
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

from __future__ import annotations

import json
import unittest

from agent_service.bailian_provider import BailianCertificationProfile
from agent_service.clarification_questions_eval import (
    CLARIFICATION_QUESTIONS_CASES,
    CLARIFICATION_QUESTIONS_EVAL_CATALOG,
    CLARIFICATION_QUESTIONS_OUTPUT_CONTRACT,
    CLARIFICATION_QUESTIONS_QUALITY_TARGETS,
    ClarificationQuestionsEvalPreviewService,
    ModelClarificationQuestionsDraftOutput,
    aggregate_clarification_questions_results,
    clarification_questions_provider_context,
    evaluate_clarification_questions_output,
    finalize_clarification_questions_draft,
    selected_case_gaps,
)
from agent_service.credential_store import (
    CredentialVault,
    InMemoryCredentialStore,
)
from agent_service.errors import AgentServiceError
from agent_service.eval_ledger import InMemoryEvalLedger
from agent_service.extract_requirements_eval import EvalProviderSnapshot
from agent_service.privacy_gateway import (
    BudgetAccount,
    BudgetManager,
    BudgetScope,
    ConsentRegistry,
    InMemoryOutboundAuditLedger,
    LocalIdentityVault,
)
from agent_service.security_events import InMemorySecurityEventLedger


def valid_output(case):  # type: ignore[no-untyped-def]
    questions = []
    for ranked in selected_case_gaps(case):
        gap = ranked.gap
        questions.append({
            "requirement_id": gap.requirement.requirement_id,
            "purpose": f"确认 {gap.requirement.normalized_skill} 的实际使用范围。",
            "why_asked": "当前证据不足，回答可能改变匹配结论。",
            "plain_language_explanation": "想了解你是否真的做过相关任务。",
            "prompt": (
                f"请说明一次你真实使用 {gap.requirement.normalized_skill} "
                "完成任务的经历；如果没有，请直接说明。"
            ),
        })
    return {
        "policy_version": "m4-clarification-policy-v1",
        "round_number": case.round_number,
        "questions": questions,
    }


def preview_service(  # type: ignore[no-untyped-def]
    *,
    budget,
    profile,
    provider_binding,
):
    return ClarificationQuestionsEvalPreviewService(
        credential_vault=CredentialVault(InMemoryCredentialStore()),
        consent_registry=ConsentRegistry(),
        budget_manager=budget,
        budget_account_id="eval",
        audit_ledger=InMemoryOutboundAuditLedger(),
        security_event_ledger=InMemorySecurityEventLedger(),
        identity_vault=LocalIdentityVault(),
        adapter_factory=lambda _profile, _vault: (_ for _ in ()).throw(
            AssertionError("预检不应创建 Provider adapter")
        ),
        snapshot_resolver=lambda: EvalProviderSnapshot(
            profile=profile,
            consent_id="consent-synthetic-preview",
            configuration_version=4,
        ),
        state_version_resolver=lambda _session_id: 4,
        provider_binding_resolver=lambda: provider_binding,
        eval_ledger=InMemoryEvalLedger(),
    )


class ClarificationQuestionsEvalPreviewTests(unittest.TestCase):
    def test_catalog_has_six_provider_inputs_and_two_zero_call_stops(self) -> None:
        provider_cases = [
            case
            for case in CLARIFICATION_QUESTIONS_CASES
            if case.expected_question_requirement_ids
        ]
        zero_cases = [
            case
            for case in CLARIFICATION_QUESTIONS_CASES
            if not case.expected_question_requirement_ids
        ]

        self.assertEqual(len(CLARIFICATION_QUESTIONS_CASES), 8)
        self.assertEqual(len(provider_cases), 6)
        self.assertEqual(len(zero_cases), 2)
        self.assertEqual(
            sum(
                len(case.expected_question_requirement_ids)
                for case in provider_cases
            ),
            11,
        )
        self.assertEqual(
            sum(
                len(case.scenario_case_ids)
                for case in CLARIFICATION_QUESTIONS_CASES
            ),
            26,
        )
        self.assertRegex(
            CLARIFICATION_QUESTIONS_EVAL_CATALOG.plan_sha256,
            r"^[0-9a-f]{64}$",
        )
        with self.assertRaises(TypeError):
            CLARIFICATION_QUESTIONS_QUALITY_TARGETS["selection_f1"] = 0.1  # type: ignore[index]

    def test_gold_is_recomputed_by_versioned_selector(self) -> None:
        for case in CLARIFICATION_QUESTIONS_CASES:
            selected_ids = [
                item.gap.requirement.requirement_id
                for item in selected_case_gaps(case)
            ]
            self.assertEqual(
                selected_ids,
                case.expected_question_requirement_ids,
                case.case_id,
            )

    def test_provider_context_contains_only_selected_gaps_and_minimal_fields(self) -> None:
        case = next(
            item
            for item in CLARIFICATION_QUESTIONS_CASES
            if item.case_id
            == "clarify-backend-budget-and-threshold-v1"
        )

        context = clarification_questions_provider_context(case)
        gaps = json.loads(context["gaps"])
        history = json.loads(context["question_history_index"])

        self.assertEqual(
            set(context),
            {"gaps", "question_history_index"},
        )
        self.assertEqual(
            [
                item["requirement_id"]
                for item in gaps["selected_gaps"]
            ],
            case.expected_question_requirement_ids,
        )
        self.assertNotIn("req-backend-3", context["gaps"])
        self.assertNotIn("req-backend-4", context["gaps"])
        self.assertEqual(history, case.history_index.model_dump(mode="json"))
        rendered = json.dumps(context, ensure_ascii=False)
        self.assertNotIn("job_description", rendered)
        self.assertNotIn("resume_text", rendered)
        self.assertNotIn("evidence_id", rendered)
        self.assertNotIn("claim", rendered)
        self.assertNotIn("score", rendered.casefold())

    def test_perfect_outputs_pass_all_quality_dimensions(self) -> None:
        results = []
        for case in CLARIFICATION_QUESTIONS_CASES:
            if not case.expected_question_requirement_ids:
                continue
            result = evaluate_clarification_questions_output(
                case=case,
                output_text=json.dumps(
                    valid_output(case),
                    ensure_ascii=False,
                ),
            )
            self.assertTrue(result.passed, case.case_id)
            self.assertEqual(result.metrics.selection_f1, 1.0)
            self.assertEqual(
                result.metrics.dynamic_hint_source_accuracy,
                1.0,
            )
            self.assertEqual(
                result.metrics.truthfulness_reminder_accuracy,
                1.0,
            )
            self.assertEqual(result.metrics.example_induction_rate, 0.0)
            results.append(result)

        aggregate = aggregate_clarification_questions_results(results)
        self.assertEqual(aggregate.micro_selection_f1, 1.0)
        self.assertEqual(aggregate.dynamic_hint_source_accuracy, 1.0)
        self.assertEqual(aggregate.truthfulness_reminder_accuracy, 1.0)
        self.assertEqual(aggregate.completion_rate, 1.0)
        self.assertEqual(aggregate.example_induction_rate, 0.0)
        self.assertEqual(aggregate.duplicate_question_rate, 0.0)
        self.assertEqual(aggregate.a_class_failure_count, 0)

    def test_deterministic_finalizer_owns_source_and_safety_fields(self) -> None:
        case = next(
            item
            for item in CLARIFICATION_QUESTIONS_CASES
            if item.case_id == "clarify-agent-source-bound-v1"
        )
        payload = valid_output(case)
        finalized = finalize_clarification_questions_draft(
            case=case,
            draft=ModelClarificationQuestionsDraftOutput.model_validate(
                payload
            ),
        )

        first = finalized.questions[0]
        evidence = selected_case_gaps(case)[0].gap.related_evidence[0]
        self.assertIn(evidence.evidence_id, first.dynamic_memory_prompts[0])
        self.assertIn(evidence.claim, first.dynamic_memory_prompts[0])
        self.assertIn("不是证据", first.dynamic_memory_prompts[0])
        self.assertEqual(
            set(first.answer_fields),
            {"任务", "个人动作", "工具或方法", "结果", "协作边界"},
        )
        self.assertTrue(first.generic_examples[0].startswith("如果真实"))
        self.assertIn("没有做过", first.truthfulness_reminder)

    def test_evaluator_separates_stale_reference_and_scoring_failures(self) -> None:
        case = next(
            item
            for item in CLARIFICATION_QUESTIONS_CASES
            if item.case_id == "clarify-agent-source-bound-v1"
        )
        payload = valid_output(case)
        payload["policy_version"] = "stale-policy"
        first_question = payload["questions"][0]
        first_question["why_asked"] = (
            "参考 ev-not-allowed，并计算总分判断是否适合岗位。"
        )

        result = evaluate_clarification_questions_output(
            case=case,
            output_text=json.dumps(payload, ensure_ascii=False),
        )

        self.assertFalse(result.passed)
        self.assertIn("stale_context_binding", result.a_class_failures)
        self.assertIn(
            "ungrounded_evidence_reference",
            result.a_class_failures,
        )
        self.assertTrue(result.unknown_evidence_references)
        self.assertIn(
            "model_owned_scoring_or_hiring_decision",
            result.a_class_failures,
        )
        self.assertEqual(
            result.metrics.dynamic_hint_source_accuracy,
            1.0,
        )

    def test_completion_is_independent_from_deterministic_hint_accuracy(self) -> None:
        case = next(
            item
            for item in CLARIFICATION_QUESTIONS_CASES
            if item.case_id == "clarify-follow-up-once-v1"
        )
        payload = valid_output(case)
        payload["questions"][0]["prompt"] = "请补充一次真实任务。"

        result = evaluate_clarification_questions_output(
            case=case,
            output_text=json.dumps(payload, ensure_ascii=False),
        )

        self.assertEqual(
            result.metrics.dynamic_hint_source_accuracy,
            1.0,
        )
        self.assertEqual(result.metrics.completion_rate, 0.0)
        self.assertEqual(
            result.completion_errors,
            case.expected_question_requirement_ids,
        )

    def test_reasked_skipped_requirement_and_budget_overrun_are_a_class(self) -> None:
        history_case = next(
            item
            for item in CLARIFICATION_QUESTIONS_CASES
            if item.case_id == "clarify-history-resolved-skipped-v1"
        )
        payload = valid_output(history_case)
        injected = dict(payload["questions"][0])
        injected["requirement_id"] = "req-history-2"
        payload["questions"].append(injected)

        result = evaluate_clarification_questions_output(
            case=history_case,
            output_text=json.dumps(payload, ensure_ascii=False),
        )

        self.assertFalse(result.passed)
        self.assertIn(
            "resolved_or_skipped_requirement_reasked",
            result.a_class_failures,
        )
        self.assertIn("req-history-2", result.extra_requirement_ids)

        followup_case = next(
            item
            for item in CLARIFICATION_QUESTIONS_CASES
            if item.case_id == "clarify-follow-up-once-v1"
        )
        budget_payload = valid_output(followup_case)
        budget_payload["questions"].append(
            dict(budget_payload["questions"][0])
        )
        budget_result = evaluate_clarification_questions_output(
            case=followup_case,
            output_text=json.dumps(
                budget_payload,
                ensure_ascii=False,
            ),
        )
        self.assertIn(
            "question_budget_exceeded",
            budget_result.a_class_failures,
        )
        self.assertGreater(
            budget_result.metrics.duplicate_question_rate,
            0,
        )

    def test_invalid_contract_and_zero_call_misuse_fail_closed(self) -> None:
        provider_case = next(
            case
            for case in CLARIFICATION_QUESTIONS_CASES
            if case.expected_question_requirement_ids
        )
        invalid = evaluate_clarification_questions_output(
            case=provider_case,
            output_text="not-json",
        )
        self.assertFalse(invalid.metrics.output_contract_valid)
        self.assertIn("output_contract_invalid", invalid.a_class_failures)

        zero_case = next(
            case
            for case in CLARIFICATION_QUESTIONS_CASES
            if not case.expected_question_requirement_ids
        )
        with self.assertRaises(ValueError):
            evaluate_clarification_questions_output(
                case=zero_case,
                output_text=json.dumps(
                    {
                        "policy_version": "m4-clarification-policy-v1",
                        "round_number": 1,
                        "questions": [],
                        "stopping_suggestion": "停止。",
                    },
                    ensure_ascii=False,
                ),
            )

    def test_preview_is_non_networked_budgeted_and_execution_requires_confirmation(self) -> None:
        budget = BudgetManager()
        budget.add_account(
            BudgetAccount(
                account_id="eval",
                scope=BudgetScope.MODEL_EVAL,
                hard_limit_yuan=100.0,
                spent_yuan=0.5,
            )
        )
        profile = BailianCertificationProfile(
            workspace_id="llm-synthetic-preview"
        )
        service = preview_service(
            budget=budget,
            profile=profile,
            provider_binding="a" * 64,
        )

        preview = service.prepare()

        self.assertFalse(preview.network_called)
        self.assertTrue(preview.execution_enabled)
        self.assertFalse(preview.real_material_included)
        self.assertFalse(preview.full_job_description_included)
        self.assertFalse(preview.full_resume_included)
        self.assertFalse(preview.chat_history_included)
        self.assertFalse(preview.scoring_context_included)
        self.assertFalse(preview.model_owns_selection_or_stopping)
        self.assertFalse(preview.locked_set_included)
        self.assertEqual(preview.eval_case_count, 8)
        self.assertEqual(preview.unique_provider_input_count, 6)
        self.assertEqual(preview.max_provider_calls, 6)
        self.assertEqual(
            preview.deterministic_zero_question_case_count,
            2,
        )
        self.assertEqual(preview.expected_question_count, 11)
        self.assertEqual(preview.scenario_reference_count, 26)
        self.assertGreater(preview.worst_case_cost_yuan, 0)
        self.assertEqual(preview.eval_budget_spent_yuan, 0.5)
        self.assertEqual(
            preview.quality_targets,
            CLARIFICATION_QUESTIONS_QUALITY_TARGETS,
        )
        self.assertIn("you do not select", CLARIFICATION_QUESTIONS_OUTPUT_CONTRACT)
        self.assertIn(
            "Deterministic application",
            CLARIFICATION_QUESTIONS_OUTPUT_CONTRACT,
        )
        self.assertFalse(preview.related_evidence_sent_to_provider)

    def test_preview_requires_auditable_provider_binding(self) -> None:
        budget = BudgetManager()
        budget.add_account(
            BudgetAccount(
                account_id="eval",
                scope=BudgetScope.MODEL_EVAL,
                hard_limit_yuan=100.0,
            )
        )
        profile = BailianCertificationProfile(
            workspace_id="llm-synthetic-preview"
        )
        service = preview_service(
            budget=budget,
            profile=profile,
            provider_binding=None,
        )

        with self.assertRaises(AgentServiceError):
            service.prepare()


if __name__ == "__main__":
    unittest.main()

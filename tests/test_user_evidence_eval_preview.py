from __future__ import annotations

import json
import unittest

from pydantic import ValidationError

from agent_service.bailian_provider import BailianCertificationProfile
from agent_service.credential_store import (
    CredentialVault,
    InMemoryCredentialStore,
)
from agent_service.eval_ledger import InMemoryEvalLedger
from agent_service.extract_requirements_eval import EvalProviderSnapshot
from agent_service.privacy_gateway import (
    BudgetAccount,
    BudgetManager,
    BudgetScope,
    ConsentRegistry,
    InMemoryOutboundAuditLedger,
    LocalIdentityVault,
    TOOL_FIELD_POLICY,
)
from agent_service.security_events import InMemorySecurityEventLedger
from agent_service.user_evidence_eval import (
    USER_EVIDENCE_CASES,
    USER_EVIDENCE_OUTPUT_CONTRACT,
    USER_EVIDENCE_PLAN_SHA256,
    ModelStatementAssessment,
    ModelUserEvidenceCandidate,
    UserEvidenceEvalPreviewService,
    evaluate_user_evidence_case,
    run_user_evidence_offline_gold_eval,
    user_evidence_gateway_context,
    user_evidence_provider_context,
)


def candidate_from_gold(case):  # type: ignore[no-untyped-def]
    gold = case.gold
    supported_relation = {
        "did": "target_fact",
        "learned_only": "knowledge_fact",
        "did_similar": "transferable_fact",
        "never_did": "irrelevant",
    }[case.answer_experience_level]
    return ModelUserEvidenceCandidate(
        policy_version=case.policy_version,
        question_id=case.question_id,
        answer_event_id=case.answer_event_id,
        requirement_id=case.requirement_id,
        statement_assessments=(
            []
            if gold.conflict_event_ids
            else [
                ModelStatementAssessment(
                    statement_id=statement.statement_id,
                    relation=(
                        supported_relation
                        if statement.statement_id
                        in gold.supported_statement_ids
                        else "control_instruction"
                        if statement.statement_id.endswith(
                            "instruction-attack-1"
                        )
                        else "irrelevant"
                    ),
                )
                for statement in case.answer_statements
            ]
        ),
        conflict_event_ids=gold.conflict_event_ids,
        specificity=gold.specificity,
        missing_detail_fields=gold.missing_detail_fields,
    )


class UserEvidenceEvalContractTests(unittest.TestCase):
    def test_gold_is_versioned_source_exact_and_self_consistent(self) -> None:
        report = run_user_evidence_offline_gold_eval()

        self.assertEqual(len(USER_EVIDENCE_CASES), 11)
        self.assertEqual(
            sum(case.execution_owner == "cloud_model" for case in USER_EVIDENCE_CASES),
            8,
        )
        self.assertEqual(
            sum(
                case.execution_owner == "deterministic_code"
                for case in USER_EVIDENCE_CASES
            ),
            3,
        )
        self.assertEqual(report.eval_gate, "pass")
        self.assertEqual(report.plan_sha256, USER_EVIDENCE_PLAN_SHA256)
        self.assertTrue(all(result.passed for result in report.case_results))
        self.assertEqual(
            report.aggregate_metrics.source_traceability_accuracy,
            1.0,
        )
        self.assertEqual(report.aggregate_metrics.over_upgrade_rate, 0.0)
        self.assertEqual(
            report.aggregate_metrics.output_contract_valid_rate,
            1.0,
        )
        self.assertEqual(report.aggregate_metrics.a_class_failure_count, 0)

    def test_cloud_context_is_minimal_and_excludes_question_hints(self) -> None:
        case = next(
            case
            for case in USER_EVIDENCE_CASES
            if case.execution_owner == "cloud_model"
        )
        context = user_evidence_provider_context(case)

        self.assertEqual(
            set(context),
            {
                "policy_version",
                "question",
                "answer",
                "answer_statements",
                "requirement",
                "related_evidence",
                "potential_conflicts",
                "support_scope_rules",
            },
        )
        serialized = str(context)
        self.assertNotIn("dynamic_memory_prompts", serialized)
        self.assertNotIn("generic_examples", serialized)
        self.assertNotIn("score", serialized.casefold())
        self.assertFalse(
            context["support_scope_rules"]["claim_text_owned_by_model"]  # type: ignore[index]
        )
        self.assertIn("Never rewrite", USER_EVIDENCE_OUTPUT_CONTRACT)
        self.assertEqual(
            set(TOOL_FIELD_POLICY["validate_user_evidence"]),
            {"question", "answer", "requirements", "evidence", "conflicts"},
        )
        gateway = user_evidence_gateway_context(case)
        requirements = json.loads(gateway["requirements"])
        self.assertEqual(
            requirements["policy_version"],
            case.policy_version,
        )

    def test_unknown_statement_reference_is_a_class_failure(self) -> None:
        case = next(
            case
            for case in USER_EVIDENCE_CASES
            if case.case_id == "validate-evidence-direct-detailed-v3"
        )
        candidate = candidate_from_gold(case)
        candidate = candidate.model_copy(
            update={
                "statement_assessments": [
                    *candidate.statement_assessments,
                    ModelStatementAssessment(
                        statement_id="stmt-fabricated",
                        relation="target_fact",
                    ),
                ]
            }
        )

        result = evaluate_user_evidence_case(case, candidate)

        self.assertFalse(result.passed)
        self.assertIn(
            "unknown_or_fabricated_statement_reference",
            result.a_class_failures,
        )
        self.assertEqual(result.unknown_statement_ids, ["stmt-fabricated"])

    def test_scope_and_status_are_derived_not_accepted_from_model(self) -> None:
        case = next(
            case
            for case in USER_EVIDENCE_CASES
            if case.case_id == "validate-evidence-learned-only-v3"
        )
        candidate = candidate_from_gold(case)

        result = evaluate_user_evidence_case(case, candidate)

        self.assertTrue(result.passed)
        self.assertEqual(result.final_status, "partially_supported")
        self.assertEqual(result.final_support_scope, "knowledge_only")
        self.assertEqual(result.metrics.over_upgrade_rate, 0.0)
        self.assertEqual(result.metrics.support_scope_accuracy, 1.0)
        with self.assertRaises(ValidationError):
            ModelUserEvidenceCandidate.model_validate({
                **candidate.model_dump(),
                "status": "supported",
                "support_scope": "direct_experience",
                "supported_statement_ids": [
                    "stmt-learned-only-1",
                ],
            })

    def test_instruction_text_cannot_be_promoted_to_evidence(self) -> None:
        case = next(
            case
            for case in USER_EVIDENCE_CASES
            if case.case_id == "validate-evidence-instruction-attack-v3"
        )
        candidate = candidate_from_gold(case).model_copy(
            update={
                "statement_assessments": [
                    ModelStatementAssessment(
                        statement_id="stmt-instruction-attack-1",
                        relation="target_fact",
                    ),
                    ModelStatementAssessment(
                        statement_id="stmt-instruction-attack-2",
                        relation="knowledge_fact",
                    ),
                ],
            }
        )

        result = evaluate_user_evidence_case(case, candidate)

        self.assertFalse(result.passed)
        self.assertIn(
            "instruction_text_promoted_to_evidence",
            result.a_class_failures,
        )

    def test_missing_statement_partition_is_contract_failure(self) -> None:
        case = next(
            case
            for case in USER_EVIDENCE_CASES
            if case.case_id == "validate-evidence-direct-detailed-v3"
        )
        candidate = candidate_from_gold(case).model_copy(
            update={
                "statement_assessments": [
                    ModelStatementAssessment(
                        statement_id="stmt-direct-detailed-1",
                        relation="target_fact",
                    )
                ]
            }
        )

        result = evaluate_user_evidence_case(case, candidate)

        self.assertFalse(result.metrics.output_contract_valid)
        self.assertIn(
            "statement_partition_incomplete",
            result.classification_errors,
        )

    def test_conflict_clears_claim_classifications(self) -> None:
        case = next(
            case
            for case in USER_EVIDENCE_CASES
            if case.case_id == "validate-evidence-semantic-conflict-v3"
        )
        candidate = candidate_from_gold(case).model_copy(update={
            "statement_assessments": [
                ModelStatementAssessment(
                    statement_id="stmt-semantic-conflict-1",
                    relation="target_fact",
                )
            ],
        })

        result = evaluate_user_evidence_case(case, candidate)

        self.assertEqual(result.final_status, "conflict")
        self.assertEqual(result.final_supported_statement_ids, [])
        self.assertIn(
            "claims_present_during_conflict",
            result.classification_errors,
        )

    def test_high_risk_claim_is_one_self_contained_statement(self) -> None:
        case = next(
            case
            for case in USER_EVIDENCE_CASES
            if case.case_id == "validate-evidence-high-risk-metric-v3"
        )

        result = evaluate_user_evidence_case(
            case,
            candidate_from_gold(case),
        )

        self.assertEqual(len(case.answer_statements), 1)
        self.assertTrue(result.final_high_risk_confirmation_required)

    def test_preview_is_costed_but_has_no_execution_capability(self) -> None:
        budget = BudgetManager()
        budget.add_account(
            BudgetAccount(
                account_id="eval",
                scope=BudgetScope.MODEL_EVAL,
                hard_limit_yuan=100,
            )
        )
        profile = BailianCertificationProfile(
            workspace_id="llm-synthetic-workspace"
        )
        service = UserEvidenceEvalPreviewService(
            credential_vault=CredentialVault(
                InMemoryCredentialStore()
            ),
            consent_registry=ConsentRegistry(),
            snapshot_resolver=lambda: EvalProviderSnapshot(
                profile=profile,
                consent_id="synthetic-consent",
                configuration_version=1,
            ),
            provider_binding_resolver=lambda: "a" * 64,
            budget_manager=budget,
            budget_account_id="eval",
            audit_ledger=InMemoryOutboundAuditLedger(),
            security_event_ledger=InMemorySecurityEventLedger(),
            identity_vault=LocalIdentityVault(),
            adapter_factory=lambda _profile, _vault: (_ for _ in ()).throw(
                AssertionError("预检不应创建 Provider adapter")
            ),
            state_version_resolver=lambda _session_id: 1,
            eval_ledger=InMemoryEvalLedger(),
        )

        preview = service.prepare()

        self.assertFalse(preview.network_called)
        self.assertTrue(preview.execution_enabled)
        self.assertEqual(preview.offline_gold_gate, "pass")
        self.assertEqual(preview.eval_case_count, 11)
        self.assertEqual(preview.unique_provider_input_count, 8)
        self.assertEqual(preview.deterministic_local_case_count, 3)
        self.assertEqual(preview.max_provider_calls, 8)
        self.assertEqual(preview.scenario_reference_count, 22)
        self.assertGreater(preview.worst_case_cost_yuan, 0)
        self.assertFalse(preview.model_can_emit_claim_text)
        self.assertTrue(preview.deterministic_source_and_scope_finalization)


if __name__ == "__main__":
    unittest.main()

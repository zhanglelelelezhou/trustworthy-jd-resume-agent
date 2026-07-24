from __future__ import annotations

import unittest

from agent_service.application import AgentCoordinator
from agent_service.domain import (
    BusinessStage,
    ClarificationAnswerDetails,
    ClarificationAnswerInput,
    ConfirmRequirementsRequest,
    ExperienceLevel,
    LockOptimizationPlanRequest,
    OptimizationChangeType,
    OptimizationDecisionInput,
    OptimizationDecisionKind,
    ResumeDraftStatus,
    RunStatus,
    SubmitClarificationRoundRequest,
    SubmitMaterialsRequest,
    SubmitOptimizationDecisionsRequest,
    TruthfulnessRisk,
)
from agent_service.errors import AgentServiceError, GateViolation
from agent_service.gates import validate_targeted_resume_proposal


JOB = "合成岗位：要求熟练使用 Python、FastAPI、Docker 和 Git；有单元测试经验优先。"
RESUME = "合成候选人：使用 Python 编写课程数据处理程序，并核对了合成数据输出。"


def concrete_details() -> ClarificationAnswerDetails:
    return ClarificationAnswerDetails(
        task="完成合成课程项目任务",
        actions="编写实现并检查输入输出",
        tools_or_methods="使用对应技术和单元测试",
        result="完成任务并通过本地测试",
        collaboration_boundaries="由我完成实现，课程提供合成需求",
    )


def run_to_plan(coordinator: AgentCoordinator, *, high_risk_first: bool = False):
    created = coordinator.create_session()
    requirements_ready = coordinator.submit_materials(
        created.session_id,
        SubmitMaterialsRequest(
            job_description=JOB,
            resume_text=RESUME,
            synthetic_acknowledged=True,
        ),
    )
    assert requirements_ready.requirements is not None
    initial = coordinator.confirm_requirements(
        created.session_id,
        ConfirmRequirementsRequest(
            requirement_version=requirements_ready.requirements.version,
            accepted_requirement_ids=[
                requirement.requirement_id
                for requirement in requirements_ready.requirements.requirements
            ],
        ),
    )
    started = coordinator.start_clarification(initial.session_id)
    assert started.clarification is not None
    question_set = started.clarification.question_sets[-1]
    answers = [
        ClarificationAnswerInput(
            question_id=question.question_id,
            experience_level=ExperienceLevel.DID,
            raw_text=(
                "我独立负责该技术并让合成系统性能提升 30%。"
                if high_risk_first and index == 0
                else "我在合成课程项目中完成了对应任务、个人实现和本地测试。"
            ),
            details=concrete_details(),
        )
        for index, question in enumerate(question_set.questions)
    ]
    clarified = coordinator.submit_clarification_round(
        started.session_id,
        SubmitClarificationRoundRequest(
            question_set_version=question_set.version,
            answers=answers,
        ),
    )
    return coordinator.generate_optimization_plan(clarified.session_id)


def run_high_risk_resume_to_plan(coordinator: AgentCoordinator):
    created = coordinator.create_session()
    requirements_ready = coordinator.submit_materials(
        created.session_id,
        SubmitMaterialsRequest(
            job_description="合成岗位：要求熟练使用 Python 完成后端开发和自动化任务。",
            resume_text="合成候选人：主导使用 Python 完成系统上线，并让性能提升 30%。",
            synthetic_acknowledged=True,
        ),
    )
    assert requirements_ready.requirements is not None
    initial = coordinator.confirm_requirements(
        created.session_id,
        ConfirmRequirementsRequest(
            requirement_version=requirements_ready.requirements.version,
            accepted_requirement_ids=[
                requirement.requirement_id
                for requirement in requirements_ready.requirements.requirements
            ],
        ),
    )
    clarified = coordinator.start_clarification(initial.session_id)
    assert clarified.clarification is not None
    assert clarified.clarification.completed
    return coordinator.generate_optimization_plan(clarified.session_id)


def lock_plan(
    coordinator: AgentCoordinator,
    planned,  # type: ignore[no-untyped-def]
    *,
    overrides: dict[str, OptimizationDecisionKind] | None = None,
):
    assert planned.optimization_plan is not None
    overrides = overrides or {}
    decided = coordinator.submit_optimization_decisions(
        planned.session_id,
        SubmitOptimizationDecisionsRequest(
            plan_version=planned.optimization_plan.version,
            decisions=[
                OptimizationDecisionInput(
                    change_id=action.change_id,
                    kind=overrides.get(
                        action.change_id,
                        OptimizationDecisionKind.ACCEPTED,
                    ),
                )
                for action in planned.optimization_plan.actions
            ],
        ),
    )
    return coordinator.lock_optimization_plan(
        decided.session_id,
        LockOptimizationPlanRequest(plan_version=planned.optimization_plan.version),
    )


class ResumeGenerationTests(unittest.TestCase):
    def test_generation_requires_separately_locked_plan(self) -> None:
        coordinator = AgentCoordinator()
        planned = run_to_plan(coordinator)

        with self.assertRaises(AgentServiceError) as raised:
            coordinator.generate_targeted_resume(planned.session_id)

        self.assertEqual(raised.exception.code, "invalid_transition")
        self.assertEqual(coordinator.get_session(planned.session_id), planned)

    def test_generated_result_is_traceable_working_draft_not_final_output(self) -> None:
        coordinator = AgentCoordinator()
        planned = run_to_plan(coordinator)
        locked = lock_plan(coordinator, planned)

        result = coordinator.generate_targeted_resume(locked.session_id)

        self.assertEqual(result.stage, BusinessStage.RESUME_GENERATION)
        self.assertEqual(result.run_status, RunStatus.READY)
        self.assertEqual(len(result.resume_drafts), 1)
        draft = result.resume_drafts[0]
        self.assertEqual(draft.status, ResumeDraftStatus.WORKING_DRAFT)
        self.assertEqual(result.current_resume_draft_id, draft.draft_id)
        self.assertTrue(draft.rendered_text.startswith(RESUME))
        self.assertTrue(all(claim.source_evidence for claim in draft.claims))
        self.assertTrue(all(claim.defensibility_status for claim in draft.claims))

    def test_gap_rejected_and_keep_original_actions_are_not_executed(self) -> None:
        coordinator = AgentCoordinator()
        planned = run_to_plan(coordinator)
        assert planned.optimization_plan is not None
        rewrite = next(
            action
            for action in planned.optimization_plan.actions
            if action.change_type == OptimizationChangeType.REWRITE
        )
        rejected_expand = next(
            action
            for action in planned.optimization_plan.actions
            if action.change_type == OptimizationChangeType.EXPAND
        )
        gap = next(
            action
            for action in planned.optimization_plan.actions
            if action.change_type == OptimizationChangeType.GAP_ACTION
        )
        locked = lock_plan(
            coordinator,
            planned,
            overrides={
                rewrite.change_id: OptimizationDecisionKind.KEEP_ORIGINAL,
                rejected_expand.change_id: OptimizationDecisionKind.REJECTED,
            },
        )

        result = coordinator.generate_targeted_resume(locked.session_id)

        draft = result.resume_drafts[0]
        self.assertIn(rewrite.change_id, draft.protected_action_ids)
        self.assertIn(rejected_expand.change_id, draft.protected_action_ids)
        self.assertIn(gap.change_id, draft.unexecuted_action_ids)
        self.assertFalse(
            any(
                claim.authorized_change_id in {
                    rejected_expand.change_id,
                    gap.change_id,
                }
                for claim in draft.claims
            )
        )

    def test_gate_rejects_hidden_text_outside_structured_claims(self) -> None:
        coordinator = AgentCoordinator()
        planned = run_to_plan(coordinator)
        locked = lock_plan(coordinator, planned)
        generated = coordinator.generate_targeted_resume(locked.session_id)
        draft = generated.resume_drafts[0]
        forged = draft.model_copy(
            update={"rendered_text": draft.rendered_text + "\n隐藏的无来源上线成果"}
        )
        assert generated.requirements is not None
        assert generated.optimization_plan is not None
        assert generated.optimization_decisions is not None
        assert generated.materials is not None

        with self.assertRaises(GateViolation):
            validate_targeted_resume_proposal(
                forged,
                generated.requirements,
                generated.optimization_plan,
                generated.optimization_decisions,
                AgentCoordinator._build_generation_facts(generated),
                material_version=generated.materials.version,
            )

    def test_gate_rejects_claim_authorized_by_rejected_action(self) -> None:
        coordinator = AgentCoordinator()
        planned = run_to_plan(coordinator)
        assert planned.optimization_plan is not None
        expansions = [
            action
            for action in planned.optimization_plan.actions
            if action.change_type == OptimizationChangeType.EXPAND
        ]
        rejected = expansions[0]
        locked = lock_plan(
            coordinator,
            planned,
            overrides={rejected.change_id: OptimizationDecisionKind.REJECTED},
        )
        generated = coordinator.generate_targeted_resume(locked.session_id)
        draft = generated.resume_drafts[0]
        accepted_claim = next(
            claim for claim in draft.claims if claim.authorized_change_id is not None
        )
        forged_claim = accepted_claim.model_copy(
            update={"authorized_change_id": rejected.change_id}
        )
        forged = draft.model_copy(
            update={
                "claims": [
                    forged_claim
                    if claim.final_claim_id == accepted_claim.final_claim_id
                    else claim
                    for claim in draft.claims
                ]
            }
        )
        assert generated.requirements is not None
        assert generated.optimization_plan is not None
        assert generated.optimization_decisions is not None
        assert generated.materials is not None

        with self.assertRaises(GateViolation):
            validate_targeted_resume_proposal(
                forged,
                generated.requirements,
                generated.optimization_plan,
                generated.optimization_decisions,
                AgentCoordinator._build_generation_facts(generated),
                material_version=generated.materials.version,
            )

    def test_unconfirmed_high_risk_answer_never_enters_generation_context(self) -> None:
        coordinator = AgentCoordinator()
        planned = run_to_plan(coordinator, high_risk_first=True)
        locked = lock_plan(coordinator, planned)
        facts = AgentCoordinator._build_generation_facts(locked)

        self.assertFalse(
            any("提升 30%" in fact.source_text for fact in facts)
        )
        generated = coordinator.generate_targeted_resume(locked.session_id)
        self.assertNotIn("提升 30%", generated.resume_drafts[0].rendered_text)

    def test_high_risk_original_resume_requires_explicit_fact_confirmation(self) -> None:
        coordinator = AgentCoordinator()
        planned = run_high_risk_resume_to_plan(coordinator)
        assert planned.optimization_plan is not None
        risky_action = planned.optimization_plan.actions[0]
        self.assertEqual(risky_action.truthfulness_risk, TruthfulnessRisk.HIGH)
        rejected = lock_plan(
            coordinator,
            planned,
            overrides={risky_action.change_id: OptimizationDecisionKind.REJECTED},
        )
        before = coordinator.get_session(rejected.session_id)

        with self.assertRaises(AgentServiceError) as raised:
            coordinator.generate_targeted_resume(rejected.session_id)

        self.assertEqual(raised.exception.code, "high_risk_confirmation_missing")
        self.assertEqual(coordinator.get_session(rejected.session_id), before)

    def test_confirmed_high_risk_original_is_marked_for_deep_audit(self) -> None:
        coordinator = AgentCoordinator()
        planned = run_high_risk_resume_to_plan(coordinator)
        locked = lock_plan(coordinator, planned)

        generated = coordinator.generate_targeted_resume(locked.session_id)

        base_claim = generated.resume_drafts[0].claims[0]
        self.assertTrue(base_claim.high_risk)
        self.assertTrue(base_claim.user_confirmed)

    def test_material_change_invalidates_generated_draft_and_all_downstream_state(self) -> None:
        coordinator = AgentCoordinator()
        planned = run_to_plan(coordinator)
        locked = lock_plan(coordinator, planned)
        generated = coordinator.generate_targeted_resume(locked.session_id)

        refreshed = coordinator.submit_materials(
            generated.session_id,
            SubmitMaterialsRequest(
                job_description="合成新岗位：要求熟练使用 Vue 和 TypeScript 完成页面开发。",
                resume_text="合成新候选人：使用 Vue 和 TypeScript 完成课程页面开发。",
                synthetic_acknowledged=True,
            ),
        )

        self.assertEqual(refreshed.resume_drafts, [])
        self.assertIsNone(refreshed.current_resume_draft_id)
        self.assertIsNone(refreshed.optimization_plan)
        self.assertIsNone(refreshed.optimization_decisions)


if __name__ == "__main__":
    unittest.main()

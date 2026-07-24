from __future__ import annotations

import unittest

from agent_service.application import AgentCoordinator
from agent_service.domain import (
    BusinessStage,
    ClarificationAnswerDetails,
    ClarificationAnswerInput,
    ConfirmationMode,
    ConfirmRequirementsRequest,
    ExperienceLevel,
    LockOptimizationPlanRequest,
    OptimizationChangeType,
    OptimizationDecisionInput,
    OptimizationDecisionKind,
    RunStatus,
    SubmitClarificationRoundRequest,
    SubmitMaterialsRequest,
    SubmitOptimizationDecisionsRequest,
)
from agent_service.errors import AgentServiceError, GateViolation
from agent_service.gates import validate_optimization_plan_proposal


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


def run_to_clarification(
    coordinator: AgentCoordinator,
    *,
    high_risk_first: bool = False,
):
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
    answers: list[ClarificationAnswerInput] = []
    for index, question in enumerate(question_set.questions):
        answers.append(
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
        )
    return coordinator.submit_clarification_round(
        started.session_id,
        SubmitClarificationRoundRequest(
            question_set_version=question_set.version,
            answers=answers,
        ),
    )


def run_to_plan(coordinator: AgentCoordinator):
    clarified = run_to_clarification(coordinator)
    return coordinator.generate_optimization_plan(clarified.session_id)


def accept_all_request(session):  # type: ignore[no-untyped-def]
    assert session.optimization_plan is not None
    return SubmitOptimizationDecisionsRequest(
        plan_version=session.optimization_plan.version,
        decisions=[
            OptimizationDecisionInput(
                change_id=action.change_id,
                kind=OptimizationDecisionKind.ACCEPTED,
            )
            for action in session.optimization_plan.actions
        ],
    )


class OptimizationPlanTests(unittest.TestCase):
    def test_plan_separates_rewrite_expand_and_gap_boundaries(self) -> None:
        coordinator = AgentCoordinator()
        clarified = run_to_clarification(coordinator)

        result = coordinator.generate_optimization_plan(clarified.session_id)

        assert result.optimization_plan is not None
        self.assertEqual(result.stage, BusinessStage.OPTIMIZATION_PLAN)
        self.assertEqual(result.run_status, RunStatus.WAITING_USER)
        action_types = {action.change_type for action in result.optimization_plan.actions}
        self.assertIn(OptimizationChangeType.REWRITE, action_types)
        self.assertIn(OptimizationChangeType.EXPAND, action_types)
        self.assertIn(OptimizationChangeType.GAP_ACTION, action_types)
        for action in result.optimization_plan.actions:
            if action.change_type == OptimizationChangeType.REWRITE:
                self.assertEqual(action.confirmation_mode, ConfirmationMode.BATCH_ELIGIBLE)
            elif action.change_type in {
                OptimizationChangeType.EXPAND,
                OptimizationChangeType.GAP_ACTION,
            }:
                self.assertEqual(action.confirmation_mode, ConfirmationMode.ITEM_REQUIRED)
            if action.change_type == OptimizationChangeType.GAP_ACTION:
                self.assertFalse(action.executable)
                self.assertEqual(action.supporting_evidence_ids, [])

    def test_gate_rejects_plan_text_outside_source_chain(self) -> None:
        coordinator = AgentCoordinator()
        result = run_to_plan(coordinator)
        assert result.optimization_plan is not None
        assert result.requirements is not None
        assert result.evidence is not None
        assert result.clarified_matches is not None
        rewrite = next(
            action
            for action in result.optimization_plan.actions
            if action.change_type == OptimizationChangeType.REWRITE
        )
        forged_action = rewrite.model_copy(
            update={"proposed_text": "我主导了不存在的线上系统并提升营收 80%。"}
        )
        forged_plan = result.optimization_plan.model_copy(
            update={
                "actions": [
                    forged_action if action.change_id == rewrite.change_id else action
                    for action in result.optimization_plan.actions
                ]
            }
        )

        with self.assertRaises(GateViolation):
            validate_optimization_plan_proposal(
                forged_plan,
                result.requirements,
                result.evidence,
                result.clarified_matches,
                AgentCoordinator._available_user_validations(result),
            )

    def test_gate_rejects_action_without_structured_preserve_constraints(
        self,
    ) -> None:
        coordinator = AgentCoordinator()
        result = run_to_plan(coordinator)
        assert result.optimization_plan is not None
        assert result.requirements is not None
        assert result.evidence is not None
        assert result.clarified_matches is not None
        action = result.optimization_plan.actions[0]
        unsafe_action = action.model_copy(
            update={"preserve_constraints": ["do_not_add_new_facts"]}
        )
        unsafe_plan = result.optimization_plan.model_copy(
            update={
                "actions": [
                    unsafe_action
                    if item.change_id == action.change_id
                    else item
                    for item in result.optimization_plan.actions
                ]
            }
        )

        with self.assertRaises(GateViolation):
            validate_optimization_plan_proposal(
                unsafe_plan,
                result.requirements,
                result.evidence,
                result.clarified_matches,
                AgentCoordinator._available_user_validations(result),
            )

    def test_unconfirmed_high_risk_claim_becomes_gap_not_expand(self) -> None:
        coordinator = AgentCoordinator()
        clarified = run_to_clarification(coordinator, high_risk_first=True)
        assert clarified.clarification is not None
        risky_validation = next(
            validation
            for validation in clarified.clarification.validations
            if validation.supported_claims
            and validation.supported_claims[0].user_confirmation_required
        )

        result = coordinator.generate_optimization_plan(clarified.session_id)

        assert result.optimization_plan is not None
        risky_action = next(
            action
            for action in result.optimization_plan.actions
            if risky_validation.requirement_id in action.related_requirement_ids
        )
        self.assertEqual(risky_action.change_type, OptimizationChangeType.GAP_ACTION)
        self.assertNotIn(
            risky_validation.supported_claims[0].claim_id,
            risky_action.supporting_evidence_ids,
        )

    def test_decisions_are_append_only_and_can_be_revised(self) -> None:
        coordinator = AgentCoordinator()
        planned = run_to_plan(coordinator)
        assert planned.optimization_plan is not None
        action = planned.optimization_plan.actions[0]
        pending = coordinator.submit_optimization_decisions(
            planned.session_id,
            SubmitOptimizationDecisionsRequest(
                plan_version=planned.optimization_plan.version,
                decisions=[
                    OptimizationDecisionInput(
                        change_id=action.change_id,
                        kind=OptimizationDecisionKind.PENDING,
                    )
                ],
            ),
        )
        revised = coordinator.submit_optimization_decisions(
            pending.session_id,
            SubmitOptimizationDecisionsRequest(
                plan_version=planned.optimization_plan.version,
                decisions=[
                    OptimizationDecisionInput(
                        change_id=action.change_id,
                        kind=OptimizationDecisionKind.REJECTED,
                    )
                ],
            ),
        )

        assert revised.optimization_decisions is not None
        self.assertEqual(len(revised.optimization_decisions.events), 2)
        self.assertEqual(
            revised.optimization_decisions.events[1].revision_of_decision_id,
            revised.optimization_decisions.events[0].decision_id,
        )

    def test_plan_cannot_lock_until_every_action_has_resolved_decision(self) -> None:
        coordinator = AgentCoordinator()
        planned = run_to_plan(coordinator)
        assert planned.optimization_plan is not None

        with self.assertRaises(AgentServiceError) as raised:
            coordinator.lock_optimization_plan(
                planned.session_id,
                LockOptimizationPlanRequest(plan_version=planned.optimization_plan.version),
            )

        self.assertEqual(raised.exception.code, "incomplete_optimization_decisions")
        self.assertEqual(coordinator.get_session(planned.session_id), planned)

    def test_pending_decision_blocks_collection_lock(self) -> None:
        coordinator = AgentCoordinator()
        planned = run_to_plan(coordinator)
        request = accept_all_request(planned)
        request.decisions[0].kind = OptimizationDecisionKind.PENDING
        decided = coordinator.submit_optimization_decisions(planned.session_id, request)

        with self.assertRaises(AgentServiceError) as raised:
            coordinator.lock_optimization_plan(
                decided.session_id,
                LockOptimizationPlanRequest(plan_version=request.plan_version),
            )

        self.assertEqual(raised.exception.code, "unresolved_optimization_decisions")
        self.assertEqual(coordinator.get_session(decided.session_id), decided)

    def test_all_explicit_decisions_then_active_lock_succeeds(self) -> None:
        coordinator = AgentCoordinator()
        planned = run_to_plan(coordinator)
        request = accept_all_request(planned)
        decided = coordinator.submit_optimization_decisions(planned.session_id, request)

        locked = coordinator.lock_optimization_plan(
            decided.session_id,
            LockOptimizationPlanRequest(plan_version=request.plan_version),
        )

        assert locked.optimization_plan is not None
        assert locked.optimization_decisions is not None
        self.assertTrue(locked.optimization_decisions.locked)
        self.assertEqual(
            len(locked.optimization_decisions.locked_decision_ids),
            len(locked.optimization_plan.actions),
        )
        self.assertEqual(locked.stage, BusinessStage.OPTIMIZATION_PLAN)
        self.assertEqual(locked.run_status, RunStatus.WAITING_USER)

    def test_edited_acceptance_cannot_introduce_new_fact(self) -> None:
        coordinator = AgentCoordinator()
        planned = run_to_plan(coordinator)
        assert planned.optimization_plan is not None
        action = next(
            action for action in planned.optimization_plan.actions if action.executable
        )
        before = coordinator.get_session(planned.session_id)

        with self.assertRaises(AgentServiceError) as raised:
            coordinator.submit_optimization_decisions(
                planned.session_id,
                SubmitOptimizationDecisionsRequest(
                    plan_version=planned.optimization_plan.version,
                    decisions=[
                        OptimizationDecisionInput(
                            change_id=action.change_id,
                            kind=OptimizationDecisionKind.ACCEPTED_WITH_EDIT,
                            edited_text="新增一个没有来源的上线结果。",
                        )
                    ],
                ),
            )

        self.assertEqual(raised.exception.code, "evidence_revalidation_required")
        self.assertEqual(coordinator.get_session(planned.session_id), before)


if __name__ == "__main__":
    unittest.main()

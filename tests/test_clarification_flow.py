from __future__ import annotations

import unittest

from agent_service.application import AgentCoordinator
from agent_service.domain import (
    BusinessStage,
    ClarificationAnswerDetails,
    ClarificationAnswerInput,
    ConfirmRequirementsRequest,
    ExperienceLevel,
    MatchStatus,
    ReopenClarificationQuestionRequest,
    RunStatus,
    SubmitClarificationRoundRequest,
    SubmitMaterialsRequest,
    SubmitReopenedClarificationAnswerRequest,
)
from agent_service.errors import AgentServiceError, StaleStateError
from agent_service.clarification_policy import (
    DEFAULT_CLARIFICATION_POLICY_VERSION,
)


JOB_WITH_GAPS = "合成岗位：要求熟练使用 Python、FastAPI、Docker 和 Git；有单元测试经验优先。"
RESUME_WITH_GAPS = "合成候选人：使用 Python 编写课程数据处理程序，并核对了合成数据输出。"
JOB_WITHOUT_GAPS = "合成岗位：要求熟练使用 Python 完成数据处理和自动化任务。"
RESUME_WITHOUT_GAPS = "合成候选人：使用 Python 完成课程数据处理任务，并核对合成输出。"


def run_to_initial_match(
    coordinator: AgentCoordinator,
    *,
    job: str = JOB_WITH_GAPS,
    resume: str = RESUME_WITH_GAPS,
):
    session = coordinator.create_session()
    requirements_ready = coordinator.submit_materials(
        session.session_id,
        SubmitMaterialsRequest(
            job_description=job,
            resume_text=resume,
            synthetic_acknowledged=True,
        ),
    )
    assert requirements_ready.requirements is not None
    return coordinator.confirm_requirements(
        session.session_id,
        ConfirmRequirementsRequest(
            requirement_version=requirements_ready.requirements.version,
            accepted_requirement_ids=[
                requirement.requirement_id
                for requirement in requirements_ready.requirements.requirements
            ],
        ),
    )


def active_question_set(session):  # type: ignore[no-untyped-def]
    assert session.clarification is not None
    summarized = {summary.round_number for summary in session.clarification.round_summaries}
    return next(
        question_set
        for question_set in session.clarification.question_sets
        if question_set.round_number not in summarized
    )


def concrete_details() -> ClarificationAnswerDetails:
    return ClarificationAnswerDetails(
        task="完成合成课程项目中的接口任务",
        actions="编写实现并检查请求与响应",
        tools_or_methods="使用对应技术和单元测试",
        result="完成合成任务并通过本地测试",
        collaboration_boundaries="由我完成实现，课程提供合成需求",
    )


def round_request(
    session,  # type: ignore[no-untyped-def]
    *,
    vague_question_id: str | None = None,
    high_risk_question_id: str | None = None,
) -> SubmitClarificationRoundRequest:
    question_set = active_question_set(session)
    answers: list[ClarificationAnswerInput] = []
    for question in question_set.questions:
        if question.question_id == vague_question_id:
            answers.append(
                ClarificationAnswerInput(
                    question_id=question.question_id,
                    experience_level=ExperienceLevel.DID,
                    raw_text="我在合成课程项目中用过这个技术。",
                    details=ClarificationAnswerDetails(task="合成课程项目"),
                )
            )
        elif question.question_id == high_risk_question_id:
            answers.append(
                ClarificationAnswerInput(
                    question_id=question.question_id,
                    experience_level=ExperienceLevel.DID,
                    raw_text="我独立负责该技术并让合成系统性能提升 30%。",
                    details=concrete_details(),
                )
            )
        else:
            answers.append(
                ClarificationAnswerInput(
                    question_id=question.question_id,
                    experience_level=ExperienceLevel.DID,
                    raw_text="我在合成课程项目中完成了对应任务、个人实现和本地测试。",
                    details=concrete_details(),
                )
            )
    return SubmitClarificationRoundRequest(
        question_set_version=question_set.version,
        answers=answers,
    )


class ClarificationFlowTests(unittest.TestCase):
    def test_start_creates_only_one_bounded_round_and_waits_for_user(self) -> None:
        coordinator = AgentCoordinator()
        initial = run_to_initial_match(coordinator)

        result = coordinator.start_clarification(initial.session_id)

        assert result.clarification is not None
        self.assertEqual(result.stage, BusinessStage.CLARIFICATION)
        self.assertEqual(result.run_status, RunStatus.WAITING_USER)
        self.assertEqual(len(result.clarification.question_sets), 1)
        self.assertLessEqual(len(result.clarification.question_sets[0].questions), 3)
        self.assertEqual(
            result.clarification_policy_version,
            DEFAULT_CLARIFICATION_POLICY_VERSION,
        )
        self.assertEqual(
            result.clarification.question_sets[0].policy_version,
            result.clarification_policy_version,
        )
        self.assertFalse(result.clarification.completed)
        self.assertEqual(result.budget.tool_calls, initial.budget.tool_calls + 1)

    def test_complete_round_is_atomic_and_preserves_initial_snapshot(self) -> None:
        coordinator = AgentCoordinator()
        initial = run_to_initial_match(coordinator)
        original_matches = initial.matches.model_copy(deep=True) if initial.matches else None
        started = coordinator.start_clarification(initial.session_id)

        result = coordinator.submit_clarification_round(
            started.session_id,
            round_request(started),
        )

        assert result.clarification is not None
        assert result.initial_score is not None
        assert result.clarified_score is not None
        self.assertTrue(result.clarification.completed)
        self.assertEqual(len(result.clarification.round_summaries), 1)
        self.assertEqual(result.matches, original_matches)
        self.assertIsNotNone(result.clarified_matches)
        self.assertGreater(result.clarified_score.value, result.initial_score.value)
        self.assertEqual(result.run_status, RunStatus.WAITING_USER)

    def test_vague_first_answer_creates_one_follow_up_then_stops(self) -> None:
        coordinator = AgentCoordinator()
        initial = run_to_initial_match(coordinator)
        started = coordinator.start_clarification(initial.session_id)
        first_set = active_question_set(started)
        vague_question = first_set.questions[0]

        second_round = coordinator.submit_clarification_round(
            started.session_id,
            round_request(started, vague_question_id=vague_question.question_id),
        )

        assert second_round.clarification is not None
        self.assertFalse(second_round.clarification.completed)
        self.assertEqual(len(second_round.clarification.question_sets), 2)
        follow_up_set = active_question_set(second_round)
        follow_ups = [
            question
            for question in follow_up_set.questions
            if question.follow_up_of_question_id == vague_question.question_id
        ]
        self.assertEqual(len(follow_ups), 1)

        completed = coordinator.submit_clarification_round(
            second_round.session_id,
            round_request(second_round, vague_question_id=follow_ups[0].question_id),
        )

        assert completed.clarification is not None
        self.assertTrue(completed.clarification.completed)
        self.assertEqual(len(completed.clarification.question_sets), 2)
        self.assertEqual(len(completed.clarification.round_summaries), 2)
        self.assertIn("最多两轮", completed.clarification.stop_reason)

    def test_incomplete_or_stale_round_does_not_mutate_session(self) -> None:
        coordinator = AgentCoordinator()
        initial = run_to_initial_match(coordinator)
        started = coordinator.start_clarification(initial.session_id)
        valid_request = round_request(started)
        incomplete = SubmitClarificationRoundRequest(
            question_set_version=valid_request.question_set_version,
            answers=valid_request.answers[:-1],
        )

        with self.assertRaises(AgentServiceError) as incomplete_error:
            coordinator.submit_clarification_round(started.session_id, incomplete)
        self.assertEqual(incomplete_error.exception.code, "incomplete_clarification_round")
        self.assertEqual(coordinator.get_session(started.session_id), started)

        stale = valid_request.model_copy(
            update={"question_set_version": valid_request.question_set_version + 1}
        )
        with self.assertRaises(AgentServiceError) as stale_error:
            coordinator.submit_clarification_round(started.session_id, stale)
        self.assertEqual(stale_error.exception.code, "stale_version")
        self.assertEqual(coordinator.get_session(started.session_id), started)

    def test_unconfirmed_high_risk_claim_cannot_raise_match_score(self) -> None:
        coordinator = AgentCoordinator()
        initial = run_to_initial_match(coordinator)
        started = coordinator.start_clarification(initial.session_id)
        risky_question = active_question_set(started).questions[0]

        result = coordinator.submit_clarification_round(
            started.session_id,
            round_request(started, high_risk_question_id=risky_question.question_id),
        )

        assert result.clarification is not None
        assert result.clarified_matches is not None
        validation = next(
            item
            for item in result.clarification.validations
            if item.question_id == risky_question.question_id
        )
        risky_match = next(
            item
            for item in result.clarified_matches.matches
            if item.requirement_id == risky_question.requirement_id
        )
        self.assertTrue(validation.supported_claims[0].user_confirmation_required)
        self.assertEqual(risky_match.status, MatchStatus.CANNOT_DETERMINE)
        self.assertIsNone(risky_match.primary_evidence_id)

    def test_skip_can_be_reopened_without_turning_skip_into_evidence(self) -> None:
        coordinator = AgentCoordinator()
        initial = run_to_initial_match(coordinator)
        started = coordinator.start_clarification(initial.session_id)
        question_set = active_question_set(started)
        skipped_question = question_set.questions[0]

        skipped = coordinator.submit_clarification_round(
            started.session_id,
            SubmitClarificationRoundRequest(
                question_set_version=question_set.version,
                skipped_question_ids=[
                    question.question_id for question in question_set.questions
                ],
            ),
        )

        assert skipped.clarification is not None
        self.assertTrue(skipped.clarification.completed)
        self.assertEqual(skipped.clarification.answer_events, [])
        self.assertEqual(skipped.clarification.validations, [])
        self.assertEqual(
            set(skipped.clarification.round_summaries[0].skipped_question_ids),
            {question.question_id for question in question_set.questions},
        )
        history = coordinator._build_clarification_history_index(skipped)
        self.assertIn(
            skipped_question.requirement_id,
            history.skipped_requirement_ids,
        )

        budget_before_reopen = skipped.budget.model_copy(deep=True)
        reopened = coordinator.reopen_clarification_question(
            skipped.session_id,
            ReopenClarificationQuestionRequest(
                expected_state_version=skipped.state_version,
                question_id=skipped_question.question_id,
            ),
        )
        assert reopened.clarification is not None
        self.assertFalse(reopened.clarification.completed)
        self.assertEqual(reopened.budget, budget_before_reopen)
        self.assertEqual(
            reopened.clarification.disposition_events[-1].kind.value,
            "reopened",
        )

        stale_request = SubmitReopenedClarificationAnswerRequest(
            expected_state_version=reopened.state_version - 1,
            answer=ClarificationAnswerInput(
                question_id=skipped_question.question_id,
                experience_level=ExperienceLevel.DID,
                raw_text="我在合成课程项目中完成了对应任务、个人实现和本地测试。",
                details=concrete_details(),
            ),
        )
        with self.assertRaises(StaleStateError):
            coordinator.submit_reopened_clarification_answer(
                reopened.session_id,
                stale_request,
            )
        self.assertEqual(coordinator.get_session(reopened.session_id), reopened)

        completed = coordinator.submit_reopened_clarification_answer(
            reopened.session_id,
            stale_request.model_copy(
                update={"expected_state_version": reopened.state_version}
            ),
        )
        assert completed.clarification is not None
        self.assertTrue(completed.clarification.completed)
        self.assertEqual(len(completed.clarification.answer_events), 1)
        self.assertEqual(len(completed.clarification.validations), 1)
        self.assertEqual(
            [
                event.kind.value
                for event in completed.clarification.disposition_events
                if event.question_id == skipped_question.question_id
            ],
            ["skipped", "reopened", "answered"],
        )
        refreshed_history = coordinator._build_clarification_history_index(completed)
        self.assertNotIn(
            skipped_question.requirement_id,
            refreshed_history.skipped_requirement_ids,
        )

    def test_zero_question_path_is_recorded_and_scored(self) -> None:
        coordinator = AgentCoordinator()
        initial = run_to_initial_match(
            coordinator,
            job=JOB_WITHOUT_GAPS,
            resume=RESUME_WITHOUT_GAPS,
        )

        result = coordinator.start_clarification(initial.session_id)

        assert result.clarification is not None
        self.assertTrue(result.clarification.completed)
        self.assertEqual(result.clarification.question_sets[0].questions, [])
        self.assertTrue(result.clarification.round_summaries[0].zero_question_reason)
        self.assertIsNotNone(result.clarified_matches)
        self.assertIsNotNone(result.clarified_score)
        self.assertEqual(result.run_status, RunStatus.WAITING_USER)


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import unittest

from agent_service.application import AgentCoordinator
from agent_service.domain import (
    BusinessStage,
    ConfirmRequirementsRequest,
    RunStatus,
    SubmitMaterialsRequest,
)
from agent_service.errors import AgentServiceError
from agent_service.tools import calculate_match_score


JOB_V1 = (
    "合成岗位：要求熟练使用 Python 和 FastAPI 开发 REST API；"
    "掌握 SQL；有单元测试经验优先。"
)
RESUME_V1 = (
    "合成候选人：使用 Python 与 FastAPI 开发课程管理 REST API，"
    "使用 SQLite 完成数据存储，并编写 unittest 单元测试。"
)
JOB_V2 = "合成岗位：要求熟练使用 Vue 和 TypeScript 开发页面，并使用 Git 进行版本控制。"
RESUME_V2 = "合成候选人：使用 Vue 与 TypeScript 完成课程页面，并使用 Git 管理合成代码。"


def materials(job: str = JOB_V1, resume: str = RESUME_V1) -> SubmitMaterialsRequest:
    return SubmitMaterialsRequest(
        job_description=job,
        resume_text=resume,
        synthetic_acknowledged=True,
    )


def run_to_initial_match(coordinator: AgentCoordinator):
    session = coordinator.create_session()
    requirements_ready = coordinator.submit_materials(session.session_id, materials())
    requirement_set = requirements_ready.requirements
    assert requirement_set is not None
    return coordinator.confirm_requirements(
        session.session_id,
        ConfirmRequirementsRequest(
            requirement_version=requirement_set.version,
            accepted_requirement_ids=[
                item.requirement_id for item in requirement_set.requirements
            ],
        ),
    )


class M1AcceptanceTests(unittest.TestCase):
    def test_same_synthetic_input_produces_same_domain_outputs(self) -> None:
        first = run_to_initial_match(AgentCoordinator())
        second = run_to_initial_match(AgentCoordinator())

        self.assertEqual(first.requirements, second.requirements)
        self.assertEqual(first.evidence, second.evidence)
        self.assertEqual(first.matches, second.matches)
        self.assertEqual(first.initial_score, second.initial_score)

    def test_partial_requirement_confirmation_is_rejected_without_mutation(self) -> None:
        coordinator = AgentCoordinator()
        created = coordinator.create_session()
        ready = coordinator.submit_materials(created.session_id, materials())
        requirement_set = ready.requirements
        assert requirement_set is not None
        before = coordinator.get_session(created.session_id)

        with self.assertRaises(AgentServiceError) as raised:
            coordinator.confirm_requirements(
                created.session_id,
                ConfirmRequirementsRequest(
                    requirement_version=requirement_set.version,
                    accepted_requirement_ids=[
                        item.requirement_id for item in requirement_set.requirements[:-1]
                    ],
                ),
            )

        after = coordinator.get_session(created.session_id)
        self.assertEqual(raised.exception.code, "incomplete_confirmation")
        self.assertEqual(after, before)

    def test_old_requirement_version_cannot_confirm_new_materials(self) -> None:
        coordinator = AgentCoordinator()
        created = coordinator.create_session()
        first_ready = coordinator.submit_materials(created.session_id, materials())
        first_requirements = first_ready.requirements
        assert first_requirements is not None
        second_ready = coordinator.submit_materials(
            created.session_id,
            materials(JOB_V2, RESUME_V2),
        )
        second_requirements = second_ready.requirements
        assert second_requirements is not None
        before = coordinator.get_session(created.session_id)

        with self.assertRaises(AgentServiceError) as raised:
            coordinator.confirm_requirements(
                created.session_id,
                ConfirmRequirementsRequest(
                    requirement_version=first_requirements.version,
                    accepted_requirement_ids=[
                        item.requirement_id for item in second_requirements.requirements
                    ],
                ),
            )

        after = coordinator.get_session(created.session_id)
        self.assertEqual(raised.exception.code, "stale_version")
        self.assertEqual(after, before)

    def test_committed_score_recalculates_and_audit_ledgers_are_consistent(self) -> None:
        result = run_to_initial_match(AgentCoordinator())
        assert result.requirements is not None
        assert result.evidence is not None
        assert result.matches is not None
        assert result.initial_score is not None

        recalculated = calculate_match_score(
            result.requirements,
            result.evidence,
            result.matches,
            policy_version=result.initial_score.policy_version,
        )

        self.assertEqual(result.stage, BusinessStage.INITIAL_MATCH)
        self.assertEqual(result.run_status, RunStatus.WAITING_USER)
        self.assertEqual(recalculated, result.initial_score)
        self.assertEqual(result.budget.tool_calls, 4)
        self.assertEqual(result.budget.model_calls, 0)
        self.assertEqual(result.budget.estimated_cost_yuan, 0)
        self.assertEqual(
            [event.sequence for event in result.trace],
            list(range(1, len(result.trace) + 1)),
        )


if __name__ == "__main__":
    unittest.main()

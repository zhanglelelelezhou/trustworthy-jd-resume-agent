from __future__ import annotations

import unittest

from agent_service.application import AgentCoordinator, InMemorySessionRepository
from agent_service.domain import (
    AgentSession,
    BusinessStage,
    ConfirmRequirementsRequest,
    RunStatus,
    SubmitMaterialsRequest,
)
from agent_service.tools import DeterministicMockModel


FIRST_JOB = (
    "合成岗位：要求熟练使用 Python 和 FastAPI 开发 REST API；"
    "掌握 SQL；有单元测试经验优先。"
)
FIRST_RESUME = (
    "合成候选人：使用 Python 与 FastAPI 开发课程管理 REST API，"
    "使用 SQLite 完成数据存储，并编写 unittest 单元测试。"
)
SECOND_JOB = "合成岗位：要求熟练使用 Vue 和 TypeScript 开发前端页面，并使用 Git 进行版本控制。"
SECOND_RESUME = "合成候选人：使用 Vue 与 TypeScript 完成课程页面，并使用 Git 管理合成代码版本。"


def material_request(job: str, resume: str) -> SubmitMaterialsRequest:
    return SubmitMaterialsRequest(
        job_description=job,
        resume_text=resume,
        synthetic_acknowledged=True,
    )


class FabricatingMockModel(DeterministicMockModel):
    def extract_job_requirements(self, job_description: str, version: int):  # type: ignore[no-untyped-def]
        proposal = super().extract_job_requirements(job_description, version)
        proposal.requirements[0].source_refs[0].text = "这段文字并不存在于 JD 中"
        return proposal


class GateAndAtomicCommitTests(unittest.TestCase):
    def test_gate_rejects_entire_fabricated_proposal(self) -> None:
        coordinator = AgentCoordinator(model=FabricatingMockModel())
        session = coordinator.create_session()

        result = coordinator.submit_materials(
            session.session_id,
            material_request(FIRST_JOB, FIRST_RESUME),
        )

        self.assertEqual(result.run_status, RunStatus.BLOCKED)
        self.assertIsNone(result.requirements)
        self.assertEqual(result.stage, BusinessStage.MATERIALS)
        self.assertEqual(result.trace[-1].status.value, "failed")
        self.assertIn("来源文本", result.trace[-1].message)

    def test_compare_and_swap_discards_slow_result_based_on_old_state(self) -> None:
        repository = InMemorySessionRepository()
        coordinator = AgentCoordinator(repository=repository)
        session = coordinator.create_session()

        def operation() -> object:
            user_update = repository.get(session.session_id)
            user_update.run_status = RunStatus.PAUSED
            user_update.state_version += 1
            repository.save_if_version(user_update, expected_version=session.state_version)
            return object()

        def commit(working: AgentSession, _proposal: object) -> None:
            working.run_status = RunStatus.WAITING_USER

        result = coordinator._run_tool(
            session,
            tool_name="synthetic_slow_tool",
            stage=BusinessStage.REQUIREMENTS,
            operation=operation,
            gate=lambda _proposal: None,
            commit=commit,
        )

        self.assertEqual(result.state_version, 2)
        self.assertEqual(result.run_status, RunStatus.PAUSED)
        self.assertEqual(result.stage, BusinessStage.MATERIALS)
        self.assertIn("旧状态", result.trace[-1].message)
        self.assertIn("已丢弃", result.trace[-1].message)

    def test_new_materials_invalidate_all_old_downstream_results(self) -> None:
        coordinator = AgentCoordinator()
        session = coordinator.create_session()
        requirements_ready = coordinator.submit_materials(
            session.session_id,
            material_request(FIRST_JOB, FIRST_RESUME),
        )
        requirement_ids = [
            item.requirement_id
            for item in requirements_ready.requirements.requirements  # type: ignore[union-attr]
        ]
        initial_match = coordinator.confirm_requirements(
            session.session_id,
            ConfirmRequirementsRequest(
                requirement_version=requirements_ready.requirements.version,  # type: ignore[union-attr]
                accepted_requirement_ids=requirement_ids,
            ),
        )
        self.assertIsNotNone(initial_match.evidence)
        self.assertIsNotNone(initial_match.matches)
        self.assertIsNotNone(initial_match.initial_score)

        refreshed = coordinator.submit_materials(
            session.session_id,
            material_request(SECOND_JOB, SECOND_RESUME),
        )

        self.assertEqual(refreshed.stage, BusinessStage.REQUIREMENTS)
        self.assertEqual(refreshed.run_status, RunStatus.WAITING_USER)
        self.assertEqual(refreshed.materials.version, 2)  # type: ignore[union-attr]
        self.assertEqual(refreshed.requirements.version, 2)  # type: ignore[union-attr]
        self.assertFalse(refreshed.requirements.confirmed)  # type: ignore[union-attr]
        self.assertIsNone(refreshed.evidence)
        self.assertIsNone(refreshed.matches)
        self.assertIsNone(refreshed.initial_score)
        self.assertTrue(any("失效" in event.message for event in refreshed.trace))


if __name__ == "__main__":
    unittest.main()

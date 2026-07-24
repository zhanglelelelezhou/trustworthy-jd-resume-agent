from __future__ import annotations

import unittest

from agent_service.application import AgentCoordinator
from agent_service.domain import (
    BusinessStage,
    ClarificationAnswerDetails,
    ClarificationAnswerInput,
    ConfirmFinalTextRequest,
    ConfirmRequirementsRequest,
    LockOptimizationPlanRequest,
    OptimizationChangeType,
    OptimizationDecisionInput,
    OptimizationDecisionKind,
    ReviewFinding,
    ReviewReport,
    ReviewRubric,
    ReviewSeverity,
    ReviewToolPhase,
    ReviewToolResult,
    RunStatus,
    SubmitClarificationRoundRequest,
    SubmitMaterialsRequest,
    SubmitOptimizationDecisionsRequest,
    ExperienceLevel,
)
from agent_service.errors import GateViolation
from agent_service.gates import validate_review_tool_result
from agent_service.tools import review_resume_and_generate_defense_pack


JOB = "合成岗位：要求熟练使用 Python、FastAPI、Docker 和 Git；有单元测试经验优先。"
RESUME = "合成候选人：使用 Python 编写课程数据处理程序，并核对了合成数据输出。"
RESUME_WITH_SPACES = "合成候选人：使用  Python 编写课程数据处理程序，并核对了合成数据输出。"


def details() -> ClarificationAnswerDetails:
    return ClarificationAnswerDetails(
        task="完成合成课程项目任务",
        actions="编写实现并检查输入输出",
        tools_or_methods="使用对应技术和单元测试",
        result="完成任务并通过本地测试",
        collaboration_boundaries="由我完成实现，课程提供合成需求",
    )


def run_to_plan(coordinator: AgentCoordinator, *, resume: str = RESUME):
    created = coordinator.create_session()
    requirements_ready = coordinator.submit_materials(
        created.session_id,
        SubmitMaterialsRequest(
            job_description=JOB,
            resume_text=resume,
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
    clarified = coordinator.submit_clarification_round(
        started.session_id,
        SubmitClarificationRoundRequest(
            question_set_version=question_set.version,
            answers=[
                ClarificationAnswerInput(
                    question_id=question.question_id,
                    experience_level=ExperienceLevel.DID,
                    raw_text="我在合成课程项目中完成了对应任务、个人实现和本地测试。",
                    details=details(),
                )
                for question in question_set.questions
            ],
        ),
    )
    return coordinator.generate_optimization_plan(clarified.session_id)


def lock_and_generate(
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
    locked = coordinator.lock_optimization_plan(
        decided.session_id,
        LockOptimizationPlanRequest(plan_version=planned.optimization_plan.version),
    )
    return coordinator.generate_targeted_resume(locked.session_id)


def confirm_reviewed(coordinator: AgentCoordinator, reviewed):  # type: ignore[no-untyped-def]
    draft = AgentCoordinator._current_resume_draft(reviewed)
    report = reviewed.review_reports[-1]
    pack = reviewed.defense_packs[-1]
    return coordinator.confirm_final_text(
        reviewed.session_id,
        ConfirmFinalTextRequest(
            expected_state_version=reviewed.state_version,
            draft_id=draft.draft_id,
            draft_version=draft.version,
            review_id=report.review_id,
            defense_pack_id=pack.defense_pack_id,
            confirm_final_text=True,
        ),
    )


class ReviewFlowTests(unittest.TestCase):
    def test_clean_draft_passes_review_then_gets_bound_defense_pack(self) -> None:
        coordinator = AgentCoordinator()
        generated = lock_and_generate(coordinator, run_to_plan(coordinator))

        reviewed = coordinator.review_resume(generated.session_id)

        self.assertEqual(reviewed.stage, BusinessStage.REVIEW)
        self.assertEqual(reviewed.run_status, RunStatus.WAITING_USER)
        self.assertEqual(len(reviewed.review_reports), 1)
        self.assertTrue(reviewed.review_reports[0].final_output_eligible)
        self.assertFalse(reviewed.automatic_repair_used)
        self.assertIsNone(reviewed.approved_resume_version)
        self.assertIsNone(reviewed.final_output)
        self.assertEqual(len(reviewed.defense_packs), 1)
        pack = reviewed.defense_packs[0]
        self.assertEqual(pack.approved_review_id, reviewed.review_reports[0].review_id)
        self.assertTrue(all(item.source_ids for item in pack.items))

        result = confirm_reviewed(coordinator, reviewed)

        self.assertEqual(result.stage, BusinessStage.FINAL_OUTPUT)
        self.assertEqual(result.run_status, RunStatus.COMPLETED)
        self.assertIsNotNone(result.approved_resume_version)
        self.assertIsNotNone(result.final_output)
        assert result.approved_resume_version is not None
        self.assertEqual(result.approved_resume_version.confirmed_by, "user")
        self.assertEqual(result.approved_resume_version.defense_pack_id, pack.defense_pack_id)

    def test_minor_whitespace_uses_one_repair_and_fresh_second_review(self) -> None:
        coordinator = AgentCoordinator()
        planned = run_to_plan(coordinator, resume=RESUME_WITH_SPACES)
        generated = lock_and_generate(coordinator, planned)

        result = coordinator.review_resume(generated.session_id)

        self.assertEqual(result.run_status, RunStatus.WAITING_USER)
        self.assertTrue(result.automatic_repair_used)
        self.assertEqual(len(result.resume_drafts), 2)
        self.assertEqual(len(result.review_reports), 2)
        repaired = result.resume_drafts[-1]
        self.assertEqual(repaired.parent_draft_id, result.resume_drafts[0].draft_id)
        self.assertEqual(repaired.repair_attempt, 1)
        self.assertNotIn("使用  Python", repaired.rendered_text)
        self.assertEqual(result.review_reports[1].review_attempt, 2)
        self.assertFalse(result.review_reports[1].prior_review_visible)

    def test_failed_repair_consumes_budget_and_preserves_last_valid_draft(self) -> None:
        def failing_repair(*args, **kwargs):  # type: ignore[no-untyped-def]
            raise ValueError("synthetic repair failure")

        coordinator = AgentCoordinator(repair_tool=failing_repair)
        planned = run_to_plan(coordinator, resume=RESUME_WITH_SPACES)
        generated = lock_and_generate(coordinator, planned)
        original_draft_id = generated.current_resume_draft_id

        result = coordinator.review_resume(generated.session_id)

        self.assertEqual(result.run_status, RunStatus.BLOCKED)
        self.assertTrue(result.automatic_repair_used)
        self.assertEqual(len(result.resume_drafts), 1)
        self.assertEqual(result.current_resume_draft_id, original_draft_id)
        self.assertIsNone(result.final_output)

    def test_nonrepairable_major_waits_for_user_without_spending_repair(self) -> None:
        coordinator = AgentCoordinator()
        planned = run_to_plan(coordinator)
        assert planned.optimization_plan is not None
        rejected_expand = next(
            action
            for action in planned.optimization_plan.actions
            if action.change_type == OptimizationChangeType.EXPAND
        )
        generated = lock_and_generate(
            coordinator,
            planned,
            overrides={rejected_expand.change_id: OptimizationDecisionKind.REJECTED},
        )

        result = coordinator.review_resume(generated.session_id)

        self.assertEqual(result.stage, BusinessStage.REVIEW)
        self.assertEqual(result.run_status, RunStatus.WAITING_USER)
        self.assertFalse(result.automatic_repair_used)
        self.assertTrue(
            any(
                finding.severity == ReviewSeverity.MAJOR
                for finding in result.review_reports[0].findings
            )
        )
        self.assertIsNone(result.final_output)
        self.assertEqual(result.defense_packs, [])

    def test_blocker_never_enters_automatic_repair(self) -> None:
        def blocker_reviewer(**kwargs):  # type: ignore[no-untyped-def]
            base = review_resume_and_generate_defense_pack(**kwargs)
            if kwargs["phase"] != ReviewToolPhase.REVIEW:
                return base
            assert base.review_report is not None
            snapshot = kwargs["resume_snapshot"]
            claim = snapshot.claims[0]
            blocker = ReviewFinding(
                finding_id="synthetic-blocker",
                draft_id=snapshot.draft_id,
                final_claim_id=claim.final_claim_id,
                anchored_text=claim.final_text,
                related_requirement_ids=claim.related_requirement_ids,
                source_ids=[source.source_id for source in claim.source_evidence],
                rubric=ReviewRubric.TRUTHFULNESS_SOURCE,
                severity=ReviewSeverity.BLOCKER,
                message="合成 Blocker，用于验证人工接管路径。",
                suggested_fix="返回来源与确认节点处理。",
            )
            report_data = base.review_report.model_dump()
            report_data.update(
                findings=base.review_report.findings + [blocker],
                final_output_eligible=False,
            )
            return ReviewToolResult(
                phase=ReviewToolPhase.REVIEW,
                review_report=ReviewReport.model_validate(report_data),
            )

        coordinator = AgentCoordinator(review_tool=blocker_reviewer)
        generated = lock_and_generate(coordinator, run_to_plan(coordinator))

        result = coordinator.review_resume(generated.session_id)

        self.assertEqual(result.run_status, RunStatus.BLOCKED)
        self.assertFalse(result.automatic_repair_used)
        self.assertIsNone(result.final_output)

    def test_reviewer_context_never_contains_writer_rationale_or_prior_report(self) -> None:
        calls: list[dict[str, object]] = []

        def recording_reviewer(**kwargs):  # type: ignore[no-untyped-def]
            if kwargs["phase"] == ReviewToolPhase.REVIEW:
                calls.append(dict(kwargs))
            return review_resume_and_generate_defense_pack(**kwargs)

        coordinator = AgentCoordinator(review_tool=recording_reviewer)
        planned = run_to_plan(coordinator, resume=RESUME_WITH_SPACES)
        generated = lock_and_generate(coordinator, planned)

        result = coordinator.review_resume(generated.session_id)

        self.assertEqual(result.run_status, RunStatus.WAITING_USER)
        self.assertEqual(len(calls), 2)
        for call in calls:
            self.assertNotIn("optimization_plan", call)
            self.assertNotIn("modification_records", call)
            self.assertNotIn("prior_review", call)
            snapshot = call["resume_snapshot"]
            self.assertFalse(hasattr(snapshot, "modification_records"))
            self.assertFalse(hasattr(snapshot.claims[0], "agent_transformation"))

    def test_defense_pack_gate_rejects_new_interview_fact(self) -> None:
        coordinator = AgentCoordinator()
        reviewed = coordinator.review_resume(
            lock_and_generate(coordinator, run_to_plan(coordinator)).session_id
        )
        finalized = confirm_reviewed(coordinator, reviewed)
        pack = finalized.defense_packs[0]
        item = pack.items[0]
        forged_item = item.model_copy(
            update={"answer_90_seconds": "新增一个简历和证据中不存在的部署故事。"}
        )
        forged_pack = pack.model_copy(
            update={
                "items": [
                    forged_item if current.defense_item_id == item.defense_item_id else current
                    for current in pack.items
                ]
            }
        )
        proposal = ReviewToolResult(
            phase=ReviewToolPhase.DEFENSE_PACK,
            defense_pack=forged_pack,
        )
        draft = AgentCoordinator._current_resume_draft(finalized)
        snapshot = AgentCoordinator._build_review_snapshot(draft)
        assert finalized.requirements is not None

        with self.assertRaises(GateViolation):
            validate_review_tool_result(
                proposal,
                expected_phase=ReviewToolPhase.DEFENSE_PACK,
                resume_snapshot=snapshot,
                requirements=finalized.requirements,
                available_facts=AgentCoordinator._build_generation_facts(finalized),
                approved_report=finalized.review_reports[-1],
            )

    def test_material_change_invalidates_review_approval_and_final_bundle(self) -> None:
        coordinator = AgentCoordinator()
        reviewed = coordinator.review_resume(
            lock_and_generate(coordinator, run_to_plan(coordinator)).session_id
        )
        finalized = confirm_reviewed(coordinator, reviewed)

        refreshed = coordinator.submit_materials(
            finalized.session_id,
            SubmitMaterialsRequest(
                job_description="合成新岗位：要求熟练使用 Vue 和 TypeScript 完成页面开发。",
                resume_text="合成新候选人：使用 Vue 和 TypeScript 完成课程页面开发。",
                synthetic_acknowledged=True,
            ),
        )

        self.assertEqual(refreshed.review_reports, [])
        self.assertIsNone(refreshed.coverage_score)
        self.assertEqual(refreshed.defense_packs, [])
        self.assertIsNone(refreshed.approved_resume_version)
        self.assertIsNone(refreshed.final_output)
        self.assertFalse(refreshed.automatic_repair_used)


if __name__ == "__main__":
    unittest.main()

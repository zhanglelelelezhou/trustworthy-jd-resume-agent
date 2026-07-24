from __future__ import annotations

import hashlib
import unittest

import fitz
from pydantic import ValidationError

from agent_service.application import AgentCoordinator
from agent_service.domain import (
    BusinessStage,
    ConfirmFinalTextRequest,
    EditResumeDraftRequest,
    ManualClaimEditInput,
    PdfExportMode,
    PdfExportRequest,
    PdfRenderSettings,
    ReviewFinding,
    ReviewReport,
    ReviewRubric,
    ReviewSeverity,
    ReviewToolPhase,
    ReviewToolResult,
    RunStatus,
)
from agent_service.errors import AgentServiceError, StaleStateError
from agent_service.pdf_export import UNREVIEWED_LABEL
from agent_service.tools import review_resume_and_generate_defense_pack
from tests.test_review_flow import (
    RESUME_WITH_SPACES,
    confirm_reviewed,
    lock_and_generate,
    run_to_plan,
)


class ManualReviewAndPdfTests(unittest.TestCase):
    def test_known_truthfulness_blocker_cannot_use_unreviewed_pdf_escape_hatch(self) -> None:
        def blocker_reviewer(**kwargs):  # type: ignore[no-untyped-def]
            base = review_resume_and_generate_defense_pack(**kwargs)
            if kwargs["phase"] != ReviewToolPhase.REVIEW:
                return base
            assert base.review_report is not None
            snapshot = kwargs["resume_snapshot"]
            claim = snapshot.claims[0]
            report_data = base.review_report.model_dump()
            report_data.update(
                findings=[
                    *base.review_report.findings,
                    ReviewFinding(
                        finding_id="synthetic-pdf-blocker",
                        draft_id=snapshot.draft_id,
                        final_claim_id=claim.final_claim_id,
                        anchored_text=claim.final_text,
                        related_requirement_ids=claim.related_requirement_ids,
                        source_ids=[source.source_id for source in claim.source_evidence],
                        rubric=ReviewRubric.TRUTHFULNESS_SOURCE,
                        severity=ReviewSeverity.BLOCKER,
                        message="合成真实性 Blocker。",
                        suggested_fix="返回来源处理。",
                    ),
                ],
                final_output_eligible=False,
            )
            return ReviewToolResult(
                phase=ReviewToolPhase.REVIEW,
                review_report=ReviewReport.model_validate(report_data),
            )

        coordinator = AgentCoordinator(review_tool=blocker_reviewer)
        generated = lock_and_generate(coordinator, run_to_plan(coordinator))
        blocked = coordinator.review_resume(generated.session_id)
        draft = AgentCoordinator._current_resume_draft(blocked)

        with self.assertRaises(AgentServiceError) as captured:
            coordinator.export_resume_pdf(
                blocked.session_id,
                PdfExportRequest(
                    expected_state_version=blocked.state_version,
                    draft_id=draft.draft_id,
                    draft_version=draft.version,
                    mode=PdfExportMode.UNREVIEWED,
                    acknowledge_unreviewed=True,
                ),
            )

        self.assertEqual(captured.exception.code, "unreviewed_pdf_blocked")

    def test_defense_pack_failure_preserves_review_and_can_retry(self) -> None:
        defense_attempts = 0

        def fail_once(**kwargs):  # type: ignore[no-untyped-def]
            nonlocal defense_attempts
            if kwargs["phase"] == ReviewToolPhase.DEFENSE_PACK:
                defense_attempts += 1
                if defense_attempts == 1:
                    raise ValueError("synthetic defense-pack failure")
            return review_resume_and_generate_defense_pack(**kwargs)

        coordinator = AgentCoordinator(review_tool=fail_once)
        generated = lock_and_generate(coordinator, run_to_plan(coordinator))

        reviewed = coordinator.review_resume(generated.session_id)

        self.assertEqual(reviewed.run_status, RunStatus.WAITING_USER)
        self.assertTrue(reviewed.review_reports[-1].final_output_eligible)
        self.assertEqual(reviewed.defense_packs, [])
        self.assertIsNone(reviewed.final_output)

        retried = coordinator.retry_defense_pack(reviewed.session_id)

        self.assertEqual(retried.run_status, RunStatus.WAITING_USER)
        self.assertEqual(len(retried.defense_packs), 1)
        self.assertEqual(defense_attempts, 2)

    def test_user_can_explicitly_approve_safe_incomplete_output_without_defense_pack(self) -> None:
        def failing_defense_pack(**kwargs):  # type: ignore[no-untyped-def]
            if kwargs["phase"] == ReviewToolPhase.DEFENSE_PACK:
                raise ValueError("synthetic persistent defense-pack failure")
            return review_resume_and_generate_defense_pack(**kwargs)

        coordinator = AgentCoordinator(review_tool=failing_defense_pack)
        generated = lock_and_generate(coordinator, run_to_plan(coordinator))
        reviewed = coordinator.review_resume(generated.session_id)
        draft = AgentCoordinator._current_resume_draft(reviewed)
        report = reviewed.review_reports[-1]

        finalized = coordinator.confirm_final_text(
            reviewed.session_id,
            ConfirmFinalTextRequest(
                expected_state_version=reviewed.state_version,
                draft_id=draft.draft_id,
                draft_version=draft.version,
                review_id=report.review_id,
                defense_pack_id=None,
                confirm_without_defense_pack=True,
                confirm_final_text=True,
            ),
        )

        assert finalized.final_output is not None
        assert finalized.approved_resume_version is not None
        self.assertFalse(finalized.final_output.complete)
        self.assertIsNotNone(finalized.final_output.incomplete_reason)
        self.assertIsNone(finalized.final_output.defense_pack_id)
        self.assertIsNone(finalized.approved_resume_version.defense_pack_id)
        exported, pdf_bytes, _ = coordinator.export_resume_pdf(
            finalized.session_id,
            PdfExportRequest(
                expected_state_version=finalized.state_version,
                draft_id=draft.draft_id,
                draft_version=draft.version,
                mode=PdfExportMode.FORMAL,
            ),
        )
        self.assertEqual(exported.run_status, RunStatus.COMPLETED)
        self._assert_text_layer_pdf(
            pdf_bytes,
            expected_text=draft.rendered_text,
            expected_label=None,
        )

    def test_reviewer_pass_is_not_user_approval_and_confirmation_is_snapshot_bound(self) -> None:
        coordinator = AgentCoordinator()
        generated = lock_and_generate(coordinator, run_to_plan(coordinator))

        reviewed = coordinator.review_resume(generated.session_id)

        self.assertEqual(reviewed.stage, BusinessStage.REVIEW)
        self.assertEqual(reviewed.run_status, RunStatus.WAITING_USER)
        self.assertIsNone(reviewed.approved_resume_version)
        self.assertIsNone(reviewed.final_output)
        draft = AgentCoordinator._current_resume_draft(reviewed)
        report = reviewed.review_reports[-1]
        pack = reviewed.defense_packs[-1]
        stale_request = ConfirmFinalTextRequest(
            expected_state_version=reviewed.state_version - 1,
            draft_id=draft.draft_id,
            draft_version=draft.version,
            review_id=report.review_id,
            defense_pack_id=pack.defense_pack_id,
            confirm_final_text=True,
        )
        before = coordinator.get_session(reviewed.session_id)
        with self.assertRaises(StaleStateError):
            coordinator.confirm_final_text(reviewed.session_id, stale_request)
        self.assertEqual(coordinator.get_session(reviewed.session_id), before)

        finalized = confirm_reviewed(coordinator, reviewed)

        assert finalized.approved_resume_version is not None
        self.assertEqual(finalized.run_status, RunStatus.COMPLETED)
        self.assertEqual(
            finalized.approved_resume_version.content_sha256,
            hashlib.sha256(draft.rendered_text.encode("utf-8")).hexdigest(),
        )

    def test_manual_text_change_creates_child_and_never_reuses_old_review(self) -> None:
        coordinator = AgentCoordinator()
        generated = lock_and_generate(
            coordinator,
            run_to_plan(coordinator, resume=RESUME_WITH_SPACES),
        )
        parent = AgentCoordinator._current_resume_draft(generated)
        original_claim = parent.claims[0]
        edited = coordinator.edit_resume_draft(
            generated.session_id,
            EditResumeDraftRequest(
                expected_state_version=generated.state_version,
                draft_id=parent.draft_id,
                draft_version=parent.version,
                edits=[
                    ManualClaimEditInput(
                        final_claim_id=original_claim.final_claim_id,
                        edited_text=original_claim.final_text.replace("  ", " "),
                    )
                ],
            ),
        )
        child = AgentCoordinator._current_resume_draft(edited)
        self.assertEqual(child.parent_draft_id, parent.draft_id)
        self.assertEqual(child.version, parent.version + 1)
        self.assertEqual(child.manual_edit_records[-1].actor, "user")
        self.assertEqual(edited.review_reports, [])

        finalized = confirm_reviewed(
            coordinator,
            coordinator.review_resume(edited.session_id),
        )
        assert finalized.approved_resume_version is not None
        approved_id = finalized.approved_resume_version.approved_version_id
        current = AgentCoordinator._current_resume_draft(finalized)
        changed_again = coordinator.edit_resume_draft(
            finalized.session_id,
            EditResumeDraftRequest(
                expected_state_version=finalized.state_version,
                draft_id=current.draft_id,
                draft_version=current.version,
                edits=[
                    ManualClaimEditInput(
                        final_claim_id=current.claims[0].final_claim_id,
                        edited_text=current.claims[0].source_evidence[0].source_text,
                    )
                ],
            ),
        )
        self.assertNotEqual(
            AgentCoordinator._current_resume_draft(changed_again).draft_id,
            current.draft_id,
        )
        self.assertEqual(changed_again.review_reports, [])
        self.assertIsNone(changed_again.coverage_score)
        self.assertEqual(changed_again.defense_packs, [])
        self.assertIsNone(changed_again.approved_resume_version)
        self.assertIsNone(changed_again.final_output)
        self.assertNotIn(
            approved_id,
            [
                export.approved_version_id
                for export in changed_again.pdf_exports
                if export.approved_version_id is not None
            ],
        )

    def test_manual_wording_outside_source_boundary_is_rejected_without_mutation(self) -> None:
        coordinator = AgentCoordinator()
        generated = lock_and_generate(coordinator, run_to_plan(coordinator))
        draft = AgentCoordinator._current_resume_draft(generated)
        before = coordinator.get_session(generated.session_id)

        with self.assertRaises(AgentServiceError) as captured:
            coordinator.edit_resume_draft(
                generated.session_id,
                EditResumeDraftRequest(
                    expected_state_version=generated.state_version,
                    draft_id=draft.draft_id,
                    draft_version=draft.version,
                    edits=[
                        ManualClaimEditInput(
                            final_claim_id=draft.claims[0].final_claim_id,
                            edited_text="新增一个来源中不存在的线上业绩数字 300%。",
                        )
                    ],
                ),
            )

        self.assertEqual(captured.exception.code, "manual_edit_requires_revalidation")
        self.assertEqual(coordinator.get_session(generated.session_id), before)

    def test_unreviewed_and_formal_pdf_have_distinct_gates_and_real_text_layers(self) -> None:
        coordinator = AgentCoordinator()
        generated = lock_and_generate(coordinator, run_to_plan(coordinator))
        draft = AgentCoordinator._current_resume_draft(generated)
        formal_request = PdfExportRequest(
            expected_state_version=generated.state_version,
            draft_id=draft.draft_id,
            draft_version=draft.version,
            mode=PdfExportMode.FORMAL,
        )
        with self.assertRaises(AgentServiceError) as captured:
            coordinator.export_resume_pdf(generated.session_id, formal_request)
        self.assertEqual(captured.exception.code, "formal_pdf_not_eligible")

        with self.assertRaises(ValidationError):
            PdfExportRequest(
                expected_state_version=generated.state_version,
                draft_id=draft.draft_id,
                draft_version=draft.version,
                mode=PdfExportMode.UNREVIEWED,
            )

        unreviewed_session, unreviewed_pdf, unreviewed_name = coordinator.export_resume_pdf(
            generated.session_id,
            PdfExportRequest(
                expected_state_version=generated.state_version,
                draft_id=draft.draft_id,
                draft_version=draft.version,
                mode=PdfExportMode.UNREVIEWED,
                acknowledge_unreviewed=True,
            ),
        )
        self.assertTrue(unreviewed_name.startswith("UNREVIEWED-"))
        self._assert_text_layer_pdf(
            unreviewed_pdf,
            expected_text=draft.rendered_text,
            expected_label=UNREVIEWED_LABEL,
        )
        unreviewed_record = unreviewed_session.pdf_exports[-1]
        self.assertIsNone(unreviewed_record.approved_version_id)
        self.assertIsNone(unreviewed_record.review_id)

        reviewed = coordinator.review_resume(generated.session_id)
        finalized = confirm_reviewed(coordinator, reviewed)
        formal_draft = AgentCoordinator._current_resume_draft(finalized)
        settings = PdfRenderSettings(
            font_size_pt=12,
            line_spacing=1.5,
            margin_top_pt=36,
            margin_right_pt=36,
            margin_bottom_pt=36,
            margin_left_pt=36,
        )
        exported, formal_pdf, formal_name = coordinator.export_resume_pdf(
            finalized.session_id,
            PdfExportRequest(
                expected_state_version=finalized.state_version,
                draft_id=formal_draft.draft_id,
                draft_version=formal_draft.version,
                mode=PdfExportMode.FORMAL,
                settings=settings,
            ),
        )
        self.assertTrue(formal_name.startswith("agent-approved-"))
        self._assert_text_layer_pdf(
            formal_pdf,
            expected_text=formal_draft.rendered_text,
            expected_label=None,
        )
        assert exported.approved_resume_version is not None
        formal_record = exported.pdf_exports[-1]
        self.assertEqual(
            formal_record.approved_version_id,
            exported.approved_resume_version.approved_version_id,
        )
        self.assertEqual(formal_record.review_id, exported.approved_resume_version.review_id)
        self.assertEqual(formal_record.settings, settings)
        self.assertEqual(exported.run_status, RunStatus.COMPLETED)

    def _assert_text_layer_pdf(
        self,
        pdf_bytes: bytes,
        *,
        expected_text: str,
        expected_label: str | None,
    ) -> None:
        document = fitz.open(stream=pdf_bytes, filetype="pdf")
        try:
            extracted = "".join(page.get_text() for page in document)
            self.assertGreater(document.page_count, 0)
            for page in document:
                self.assertAlmostEqual(page.rect.width, 595.276, delta=0.1)
                self.assertAlmostEqual(page.rect.height, 841.89, delta=0.1)
                self.assertEqual(page.get_images(full=True), [])
            self.assertIn("".join(expected_text.split()), "".join(extracted.split()))
            if expected_label is None:
                self.assertNotIn(UNREVIEWED_LABEL, extracted)
            else:
                self.assertIn(expected_label, extracted)
        finally:
            document.close()


if __name__ == "__main__":
    unittest.main()

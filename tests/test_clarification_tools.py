from __future__ import annotations

import unittest
from datetime import datetime, timezone

from agent_service.domain import (
    AnswerEventKind,
    ClarificationAnswerDetails,
    ClarificationAnswerEvent,
    EvidenceValidationStatus,
    ExperienceLevel,
)
from agent_service.gates import (
    validate_clarification_question_proposal,
    validate_user_evidence_proposal,
)
from agent_service.tools import (
    ClarificationGap,
    DeterministicMockModel,
    generate_clarification_questions,
    match_requirements_to_evidence,
    validate_user_evidence,
)


NOW = datetime(2026, 7, 15, tzinfo=timezone.utc)
JOB = "合成岗位：要求熟练使用 Python、FastAPI、Docker 和 Git；有单元测试经验优先。"
RESUME = "合成候选人：使用 Python 编写课程数据处理程序，并核对了合成数据输出。"


def answer(
    question_id: str,
    *,
    level: ExperienceLevel,
    raw_text: str,
    details: ClarificationAnswerDetails | None = None,
    event_id: str = "answer-1",
) -> ClarificationAnswerEvent:
    return ClarificationAnswerEvent(
        event_id=event_id,
        question_id=question_id,
        kind=AnswerEventKind.SUBMITTED,
        experience_level=level,
        raw_text=raw_text,
        details=details,
        created_at=NOW,
    )


class ClarificationToolTests(unittest.TestCase):
    def setUp(self) -> None:
        model = DeterministicMockModel()
        self.requirements = model.extract_job_requirements(JOB, version=1)
        self.requirements.confirmed = True
        self.evidence = model.extract_resume_evidence(RESUME, version=1)
        self.matches = match_requirements_to_evidence(
            self.requirements,
            self.evidence,
            version=2,
        )
        requirement_by_id = {
            item.requirement_id: item for item in self.requirements.requirements
        }
        evidence_by_id = {item.evidence_id: item for item in self.evidence.evidences}
        self.gaps = [
            ClarificationGap(
                requirement=requirement_by_id[item.requirement_id],
                match=item,
                related_evidence=tuple(
                    evidence_by_id[evidence_id]
                    for evidence_id in [item.primary_evidence_id, *item.supporting_evidence_ids]
                    if evidence_id is not None
                ),
            )
            for item in self.matches.matches
            if item.needs_clarification
        ]

    def question_set(self):  # type: ignore[no-untyped-def]
        proposal = generate_clarification_questions(
            self.gaps,
            round_number=1,
            version=1,
            match_version=self.matches.version,
        )
        validate_clarification_question_proposal(
            proposal,
            self.requirements,
            self.evidence,
            self.matches,
        )
        return proposal

    def test_question_generator_prioritizes_at_most_three_real_gaps(self) -> None:
        proposal = self.question_set()

        self.assertGreater(len(proposal.questions), 0)
        self.assertLessEqual(len(proposal.questions), 3)
        self.assertEqual(
            [question.requirement_id for question in proposal.questions],
            [gap.requirement.requirement_id for gap in self.gaps[:3]],
        )
        self.assertTrue(all(question.truthfulness_reminder for question in proposal.questions))

    def test_zero_gap_generation_records_a_reason(self) -> None:
        proposal = generate_clarification_questions(
            [],
            round_number=1,
            version=1,
            match_version=self.matches.version,
        )

        self.assertEqual(proposal.questions, [])
        self.assertTrue(proposal.zero_question_reason)

    def test_never_did_is_a_resolved_gap_not_fabricated_evidence(self) -> None:
        question = self.question_set().questions[0]
        user_answer = answer(
            question.question_id,
            level=ExperienceLevel.NEVER_DID,
            raw_text="我没有实际做过，只能明确保留这个能力缺口。",
        )

        validation = validate_user_evidence(question, user_answer, created_at=NOW)
        validate_user_evidence_proposal(validation, question, user_answer)

        self.assertEqual(validation.status, EvidenceValidationStatus.UNSUPPORTED)
        self.assertEqual(validation.supported_claims, [])
        self.assertFalse(validation.follow_up_recommended)

    def test_vague_positive_answer_allows_only_one_bounded_follow_up(self) -> None:
        question = self.question_set().questions[0]
        user_answer = answer(
            question.question_id,
            level=ExperienceLevel.DID,
            raw_text="我在合成课程中做过相关任务。",
        )

        validation = validate_user_evidence(question, user_answer, created_at=NOW)

        self.assertEqual(validation.status, EvidenceValidationStatus.PARTIALLY_SUPPORTED)
        self.assertTrue(validation.follow_up_recommended)
        self.assertTrue(validation.follow_up_reason)

    def test_concrete_answer_produces_only_source_anchored_claim(self) -> None:
        question = self.question_set().questions[0]
        raw_text = "我在合成课程项目中编写 Dockerfile，构建容器并在本机验证启动结果。"
        user_answer = answer(
            question.question_id,
            level=ExperienceLevel.DID,
            raw_text=raw_text,
            details=ClarificationAnswerDetails(
                task="为合成课程服务建立运行环境",
                actions="编写 Dockerfile 并构建容器",
                tools_or_methods="Docker",
                result="在本机验证服务成功启动",
            ),
        )

        validation = validate_user_evidence(question, user_answer, created_at=NOW)
        validate_user_evidence_proposal(validation, question, user_answer)

        self.assertEqual(validation.status, EvidenceValidationStatus.SUPPORTED)
        self.assertEqual(validation.supported_claims[0].text, raw_text)
        self.assertEqual(validation.supported_claims[0].source_ref.text, raw_text)
        self.assertFalse(validation.follow_up_recommended)

    def test_high_risk_claim_is_marked_for_user_confirmation(self) -> None:
        question = self.question_set().questions[0]
        user_answer = answer(
            question.question_id,
            level=ExperienceLevel.DID,
            raw_text="我独立负责合成服务上线，并将处理速度提升 30%。",
            details=ClarificationAnswerDetails(
                task="合成服务上线",
                actions="独立负责部署",
                tools_or_methods="容器部署",
                result="处理速度提升 30%",
            ),
        )

        validation = validate_user_evidence(question, user_answer, created_at=NOW)

        self.assertTrue(validation.supported_claims[0].high_risk)
        self.assertTrue(validation.supported_claims[0].user_confirmation_required)

    def test_conflicting_experience_levels_are_blocked(self) -> None:
        question = self.question_set().questions[0]
        earlier = answer(
            question.question_id,
            level=ExperienceLevel.NEVER_DID,
            raw_text="我完全没有做过。",
            event_id="answer-earlier",
        )
        current = answer(
            question.question_id,
            level=ExperienceLevel.DID,
            raw_text="更正之前的说法，我实际做过。",
            event_id="answer-current",
        )

        validation = validate_user_evidence(
            question,
            current,
            created_at=NOW,
            potential_conflicts=[earlier],
        )

        self.assertEqual(validation.status, EvidenceValidationStatus.CONFLICT)
        self.assertEqual(validation.supported_claims, [])
        self.assertEqual(validation.conflict_with_event_ids, [earlier.event_id])


if __name__ == "__main__":
    unittest.main()

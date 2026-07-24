from __future__ import annotations

import unittest
from datetime import datetime, timezone

from pydantic import ValidationError

from agent_service.domain import (
    AnswerEventKind,
    ClarificationAnswerDetails,
    ClarificationAnswerEvent,
    ClarificationDispositionEvent,
    ClarificationDispositionKind,
    ClarificationLedger,
    ClarificationQuestion,
    ClarificationQuestionSet,
    ClarificationRoundSummary,
    EvidenceValidationStatus,
    ExperienceLevel,
    UserEvidenceValidation,
    ValidatedUserClaim,
    AnswerSourceRef,
)


NOW = datetime(2026, 7, 15, tzinfo=timezone.utc)


def question(
    question_id: str,
    *,
    round_number: int = 1,
    follow_up_of: str | None = None,
) -> ClarificationQuestion:
    return ClarificationQuestion(
        question_id=question_id,
        round_number=round_number,
        requirement_id="req-python",
        related_evidence_ids=[],
        purpose="确认是否有实际 Python 项目经验",
        why_asked="当前材料只有相关线索，可能改变匹配结论。",
        plain_language_explanation="想确认你是否真的用 Python 完成过任务。",
        prompt="你是否使用 Python 完成过一个具体任务？",
        dynamic_memory_prompts=["可以回忆合成课程项目中的数据处理任务。"],
        generic_examples=["例如说明任务、个人动作和结果，但不要照抄例子。"],
        answer_fields=["任务", "个人动作", "结果", "协作边界"],
        truthfulness_reminder="只填写真实做过的内容；没有做过可以直接选择没有。",
        follow_up_of_question_id=follow_up_of,
    )


def question_set(*questions: ClarificationQuestion) -> ClarificationQuestionSet:
    return ClarificationQuestionSet(
        version=1,
        round_number=questions[0].round_number if questions else 1,
        match_version=6,
        policy_version="m2-clarification-v1",
        questions=list(questions),
        zero_question_reason=None if questions else "没有达到信息增益阈值的缺口。",
    )


def submitted_answer() -> ClarificationAnswerEvent:
    return ClarificationAnswerEvent(
        event_id="answer-1",
        question_id="question-1",
        kind=AnswerEventKind.SUBMITTED,
        experience_level=ExperienceLevel.DID,
        raw_text="我在合成课程项目中使用 Python 清洗课程数据，并核对了输出。",
        details=ClarificationAnswerDetails(
            task="清洗合成课程数据",
            actions="编写 Python 处理脚本",
            result="完成数据清洗并核对输出",
            collaboration_boundaries="由我独立完成脚本，课程数据为合成数据",
        ),
        created_at=NOW,
    )


class ClarificationContractTests(unittest.TestCase):
    def test_question_set_allows_zero_questions_only_with_reason(self) -> None:
        empty = question_set()

        self.assertEqual(empty.questions, [])
        self.assertTrue(empty.zero_question_reason)
        with self.assertRaises(ValidationError):
            ClarificationQuestionSet(
                version=1,
                round_number=1,
                match_version=6,
                policy_version="m2-clarification-v1",
                questions=[],
            )

    def test_round_limits_are_enforced_by_the_contract(self) -> None:
        with self.assertRaises(ValidationError):
            question_set(
                question("q1"),
                question("q2"),
                question("q3"),
                question("q4"),
            )
        with self.assertRaises(ValidationError):
            question("q-round-3", round_number=3)

    def test_correction_and_withdrawal_must_reference_earlier_answer(self) -> None:
        with self.assertRaises(ValidationError):
            ClarificationAnswerEvent(
                event_id="answer-2",
                question_id="question-1",
                kind=AnswerEventKind.CORRECTED,
                experience_level=ExperienceLevel.DID_SIMILAR,
                raw_text="更正：我只做过类似任务。",
                created_at=NOW,
            )

    def test_append_only_ledger_preserves_original_and_corrected_answers(self) -> None:
        original = submitted_answer()
        corrected = ClarificationAnswerEvent(
            event_id="answer-2",
            question_id="question-1",
            kind=AnswerEventKind.CORRECTED,
            revision_of_event_id=original.event_id,
            experience_level=ExperienceLevel.DID_SIMILAR,
            raw_text="更正：我做过类似的数据清洗任务，但不是完整课程系统。",
            created_at=NOW,
        )
        validation = UserEvidenceValidation(
            validation_id="validation-2",
            question_id="question-1",
            answer_event_id=corrected.event_id,
            requirement_id="req-python",
            status=EvidenceValidationStatus.PARTIALLY_SUPPORTED,
            specificity_notes="任务和动作明确，但范围比原回答更小。",
            follow_up_recommended=False,
            created_at=NOW,
        )
        summary = ClarificationRoundSummary(
            round_number=1,
            question_set_version=1,
            referenced_answer_event_ids=[original.event_id, corrected.event_id],
            referenced_validation_ids=[validation.validation_id],
            partially_resolved_question_ids=["question-1"],
        )

        ledger = ClarificationLedger(
            version=1,
            question_sets=[question_set(question("question-1"))],
            answer_events=[original, corrected],
            validations=[validation],
            round_summaries=[summary],
        )

        self.assertEqual([event.kind for event in ledger.answer_events], [
            AnswerEventKind.SUBMITTED,
            AnswerEventKind.CORRECTED,
        ])
        self.assertEqual(ledger.answer_events[1].revision_of_event_id, original.event_id)

    def test_same_question_cannot_receive_more_than_one_follow_up(self) -> None:
        first = question("question-1")
        follow_up_one = question("follow-up-1", round_number=2, follow_up_of=first.question_id)
        follow_up_two = question("follow-up-2", round_number=2, follow_up_of=first.question_id)

        with self.assertRaises(ValidationError):
            ClarificationLedger(
                version=1,
                question_sets=[
                    question_set(first),
                    ClarificationQuestionSet(
                        version=2,
                        round_number=2,
                        match_version=8,
                        policy_version="m2-clarification-v1",
                        questions=[follow_up_one, follow_up_two],
                    ),
                ],
            )

    def test_skipped_question_reopen_and_answer_order_is_append_only(self) -> None:
        current_question = question("question-1")
        skipped = ClarificationDispositionEvent(
            event_id="disposition-1",
            question_id=current_question.question_id,
            requirement_id=current_question.requirement_id,
            kind=ClarificationDispositionKind.SKIPPED,
            created_at=NOW,
        )
        reopened = ClarificationDispositionEvent(
            event_id="disposition-2",
            question_id=current_question.question_id,
            requirement_id=current_question.requirement_id,
            kind=ClarificationDispositionKind.REOPENED,
            created_at=NOW,
        )
        answered = ClarificationDispositionEvent(
            event_id="disposition-3",
            question_id=current_question.question_id,
            requirement_id=current_question.requirement_id,
            kind=ClarificationDispositionKind.ANSWERED,
            created_at=NOW,
        )
        summary = ClarificationRoundSummary(
            round_number=1,
            question_set_version=1,
            skipped_question_ids=[current_question.question_id],
        )

        with self.assertRaises(ValidationError):
            ClarificationLedger(
                version=1,
                question_sets=[question_set(current_question)],
                disposition_events=[reopened],
                round_summaries=[summary],
            )
        with self.assertRaises(ValidationError):
            ClarificationLedger(
                version=1,
                question_sets=[question_set(current_question)],
                disposition_events=[skipped, answered],
                round_summaries=[summary],
            )

        answer = submitted_answer()
        validation = UserEvidenceValidation(
            validation_id="validation-reopened",
            question_id=current_question.question_id,
            answer_event_id=answer.event_id,
            requirement_id=current_question.requirement_id,
            status=EvidenceValidationStatus.SUPPORTED,
            specificity_notes="补答包含具体任务、动作和结果。",
            follow_up_recommended=False,
            created_at=NOW,
        )
        ledger = ClarificationLedger(
            version=3,
            question_sets=[question_set(current_question)],
            answer_events=[answer],
            disposition_events=[skipped, reopened, answered],
            validations=[validation],
            round_summaries=[summary],
            completed=True,
            stop_reason="用户已完成补答。",
        )
        self.assertEqual(
            [event.kind for event in ledger.disposition_events],
            [
                ClarificationDispositionKind.SKIPPED,
                ClarificationDispositionKind.REOPENED,
                ClarificationDispositionKind.ANSWERED,
            ],
        )

    def test_high_risk_claim_cannot_bypass_user_confirmation(self) -> None:
        with self.assertRaises(ValidationError):
            ValidatedUserClaim(
                claim_id="claim-1",
                requirement_id="req-python",
                text="独立负责关键系统上线",
                source_ref=AnswerSourceRef(
                    answer_event_id="answer-1",
                    start=0,
                    end=8,
                    text="独立负责关键系统",
                    locator="回答 answer-1，字符 1-8",
                ),
                support_scope="高影响个人贡献声明",
                high_risk=True,
                user_confirmation_required=False,
            )


if __name__ == "__main__":
    unittest.main()

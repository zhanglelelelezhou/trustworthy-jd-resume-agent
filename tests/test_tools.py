from __future__ import annotations

import unittest

from agent_service.domain import MatchStatus
from agent_service.tools import (
    DeterministicMockModel,
    calculate_match_score,
    match_requirements_to_evidence,
)


class DeterministicMockToolTests(unittest.TestCase):
    def setUp(self) -> None:
        self.model = DeterministicMockModel()

    def test_requirement_extraction_is_deterministic_and_source_grounded(self) -> None:
        job_description = (
            "合成岗位：要求熟练使用 Python 和 FastAPI 开发 REST API；"
            "掌握 SQL；有单元测试经验优先。"
        )

        first = self.model.extract_job_requirements(job_description, version=2)
        second = self.model.extract_job_requirements(job_description, version=2)

        self.assertEqual(first.model_dump(), second.model_dump())
        self.assertEqual(first.version, 2)
        self.assertGreaterEqual(len(first.requirements), 1)
        for requirement in first.requirements:
            for source in requirement.source_refs:
                self.assertEqual(
                    source.text,
                    job_description[source.start : source.end],
                )

    def test_evidence_extraction_does_not_invent_absent_skills(self) -> None:
        resume_text = "合成候选人：使用 Python 完成课程数据清洗任务，并记录处理结果。"

        evidence_set = self.model.extract_resume_evidence(resume_text, version=3)

        self.assertEqual(
            {evidence.normalized_skill for evidence in evidence_set.evidences},
            {"Python"},
        )
        for evidence in evidence_set.evidences:
            source = evidence.source_ref
            self.assertEqual(source.text, resume_text[source.start : source.end])
            self.assertEqual(evidence.claim, source.text)

    def test_matching_marks_missing_evidence_instead_of_fabricating_it(self) -> None:
        requirements = self.model.extract_job_requirements(
            "合成岗位：要求熟练使用 Python；Docker 经验优先。",
            version=4,
        )
        evidence_set = self.model.extract_resume_evidence(
            "合成候选人：使用 Python 编写数据处理程序并完成验证。",
            version=4,
        )

        matches = match_requirements_to_evidence(requirements, evidence_set, version=4)
        skill_by_requirement = {
            item.requirement_id: item.normalized_skill
            for item in requirements.requirements
        }
        match_by_skill = {
            skill_by_requirement[item.requirement_id]: item
            for item in matches.matches
        }

        self.assertEqual(match_by_skill["Python"].status, MatchStatus.SATISFIED)
        self.assertEqual(match_by_skill["Docker"].status, MatchStatus.NO_EVIDENCE)
        self.assertIsNone(match_by_skill["Docker"].primary_evidence_id)
        self.assertTrue(match_by_skill["Docker"].missing_evidence)

    def test_score_is_reproducible_and_has_per_requirement_contributions(self) -> None:
        requirements = self.model.extract_job_requirements(
            "合成岗位：要求熟练使用 Python；Docker 经验优先。",
            version=5,
        )
        evidence_set = self.model.extract_resume_evidence(
            "合成候选人：使用 Python 编写数据处理程序并完成验证。",
            version=5,
        )
        matches = match_requirements_to_evidence(requirements, evidence_set, version=5)

        score = calculate_match_score(requirements, evidence_set, matches)

        self.assertEqual(score.value, 71.4)
        self.assertEqual(score.evaluation_coverage, 1.0)
        self.assertEqual(len(score.contributions), len(requirements.requirements))
        self.assertEqual(
            {item.requirement_id for item in score.contributions},
            {item.requirement_id for item in requirements.requirements},
        )
        self.assertIn("不代表", score.explanation)


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class MatchScoreFrontendContractTests(unittest.TestCase):
    def test_final_diagnostic_hides_single_score_when_coverage_is_insufficient(self) -> None:
        page = (ROOT / "src" / "views" / "AgentM1.vue").read_text(encoding="utf-8")

        self.assertIn("initial_score?.single_value_allowed", page)
        self.assertIn("clarified_score?.single_value_allowed", page)
        self.assertGreaterEqual(page.count("'评估不完整'"), 2)

    def test_known_part_and_interval_remain_visible_during_diagnosis(self) -> None:
        page = (ROOT / "src" / "views" / "AgentM1.vue").read_text(encoding="utf-8")

        self.assertIn("已判断部分得分", page)
        self.assertIn("补证据后已判断部分", page)
        self.assertIn("uncertainty_lower", page)
        self.assertIn("evaluation_coverage", page)
        self.assertIn("initial_score.warnings", page)
        self.assertIn("clarified_score.warnings", page)

    def test_final_diagnostic_uses_bound_four_component_coverage_score(self) -> None:
        page = (ROOT / "src" / "views" / "AgentM1.vue").read_text(encoding="utf-8")
        types = (ROOT / "src" / "types" / "agent.ts").read_text(encoding="utf-8")

        self.assertIn("优化后覆盖分", page)
        self.assertIn("coverage_score.contributions", page)
        self.assertIn("coverageComponentLabel", page)
        self.assertIn("coverage.review_id === review.review_id", page)
        self.assertIn("export interface ResumeCoverageScore", types)
        self.assertIn("truthfulness_traceability", types)


if __name__ == "__main__":
    unittest.main()

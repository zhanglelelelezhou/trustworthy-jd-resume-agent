from __future__ import annotations

import unittest
from pathlib import Path

from agent_service.extract_requirements_eval import (
    EXTRACT_REQUIREMENTS_COMPATIBLE_LEGACY_PLAN_SHA256S,
    EXTRACT_REQUIREMENTS_PLAN_SHA256,
)
from agent_service.match_requirements_eval import (
    MATCH_REQUIREMENTS_COMPATIBLE_LEGACY_PLAN_SHA256S,
    _WAVE_PLAN_SHA256 as MATCH_REQUIREMENTS_PLAN_SHA256,
)
from agent_service.optimization_plan_eval import (
    OPTIMIZATION_PLAN_COMPATIBLE_LEGACY_SHA256S,
    OPTIMIZATION_PLAN_PLAN_SHA256,
)
from agent_service.resume_evidence_eval import (
    RESUME_EVIDENCE_COMPATIBLE_LEGACY_PLAN_SHA256S,
    _WAVE_PLAN_SHA256 as RESUME_EVIDENCE_PLAN_SHA256,
)
from agent_service.targeted_resume_eval import (
    TARGETED_RESUME_COMPATIBLE_LEGACY_PLAN_SHA256S,
    TARGETED_RESUME_PLAN_SHA256,
)


ROOT = Path(__file__).resolve().parents[1]


class EvalPlanHashIsolationTests(unittest.TestCase):
    def test_tool_plan_hashes_do_not_depend_on_unrelated_global_plan(self) -> None:
        for relative_path in (
            "agent_service/extract_requirements_eval.py",
            "agent_service/resume_evidence_eval.py",
            "agent_service/match_requirements_eval.py",
            "agent_service/optimization_plan_eval.py",
            "agent_service/targeted_resume_eval.py",
        ):
            source = (ROOT / relative_path).read_text(encoding="utf-8")
            self.assertNotIn("global_plan_sha256", source)
            self.assertNotIn("_LIVE_PLAN.manifest_sha256", source)
            self.assertIn("tool_contract", source)

    def test_new_local_hashes_are_distinct_from_exact_legacy_bindings(self) -> None:
        pairs = (
            (
                EXTRACT_REQUIREMENTS_PLAN_SHA256,
                EXTRACT_REQUIREMENTS_COMPATIBLE_LEGACY_PLAN_SHA256S,
            ),
            (
                RESUME_EVIDENCE_PLAN_SHA256,
                RESUME_EVIDENCE_COMPATIBLE_LEGACY_PLAN_SHA256S,
            ),
            (
                MATCH_REQUIREMENTS_PLAN_SHA256,
                MATCH_REQUIREMENTS_COMPATIBLE_LEGACY_PLAN_SHA256S,
            ),
            (
                OPTIMIZATION_PLAN_PLAN_SHA256,
                OPTIMIZATION_PLAN_COMPATIBLE_LEGACY_SHA256S,
            ),
            (
                TARGETED_RESUME_PLAN_SHA256,
                TARGETED_RESUME_COMPATIBLE_LEGACY_PLAN_SHA256S,
            ),
        )
        for current, legacy in pairs:
            self.assertRegex(current, r"^[0-9a-f]{64}$")
            self.assertNotIn(current, legacy)
            self.assertTrue(legacy)
            self.assertTrue(
                all(len(plan_sha256) == 64 for plan_sha256 in legacy)
            )


if __name__ == "__main__":
    unittest.main()

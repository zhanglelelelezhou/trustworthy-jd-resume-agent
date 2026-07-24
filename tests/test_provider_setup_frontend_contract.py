from __future__ import annotations

import pathlib
import unittest


class ProviderSetupFrontendContractTests(unittest.TestCase):
    def setUp(self) -> None:
        root = pathlib.Path(__file__).resolve().parents[1]
        self.page = (root / "src" / "views" / "AgentM1.vue").read_text(encoding="utf-8")
        self.client = (root / "src" / "services" / "agent.ts").read_text(encoding="utf-8")

    def test_api_key_uses_password_input_and_is_cleared_without_browser_storage(self) -> None:
        self.assertIn('v-model="providerApiKey" type="password"', self.page)
        self.assertIn("providerApiKey.value = ''", self.page)
        self.assertNotIn("localStorage", self.client)
        self.assertNotIn("sessionStorage", self.client)
        self.assertNotIn("api_key_configured: boolean\n  api_key:", self.client)

    def test_configuration_consent_and_network_are_three_separate_actions(self) -> None:
        self.assertIn("/api/provider-setup/configure", self.client)
        self.assertIn("/api/provider-setup/consent", self.client)
        self.assertIn("/api/provider-setup/consent/revoke", self.client)
        self.assertIn("/api/provider-setup/smoke/prepare", self.client)
        self.assertIn("/api/provider-setup/smoke/run", self.client)
        self.assertIn("第一步：生成零联网预检", self.page)
        self.assertIn("第二步：执行唯一一次联网调用", self.page)
        self.assertIn("providerSmokeConfirmed", self.page)
        self.assertIn("系统不会自动重试", self.page)
        self.assertIn("输入 Token", self.page)
        self.assertIn("输出 Token", self.page)

    def test_user_sees_provider_data_policy_and_real_material_boundary(self) -> None:
        for text in (
            "华北 2（北京）",
            "按量付费 API",
            "阿里云直接提供的千问固定快照",
            "合成岗位/简历文本",
            "训练与保留",
            "真实材料",
            "硬关闭",
        ):
            self.assertIn(text, self.page)

    def test_first_live_tool_eval_is_previewed_confirmed_and_never_automatic(self) -> None:
        self.assertIn(
            "/api/provider-setup/eval/extract-job-requirements/prepare",
            self.client,
        )
        self.assertIn(
            "/api/provider-setup/eval/extract-job-requirements/run",
            self.client,
        )
        self.assertIn("第一步：生成岗位要求提取 Eval 预检", self.page)
        self.assertIn("第二步：执行岗位要求提取 Eval 波次", self.page)
        self.assertIn("providerEvalConfirmed", self.page)
        self.assertIn("锁定集为 0，真实材料为 0", self.page)
        self.assertIn("失败不自动重试", self.page)

    def test_resume_evidence_eval_keeps_context_and_confirmation_boundaries(self) -> None:
        self.assertIn(
            "/api/provider-setup/eval/extract-resume-evidence/prepare",
            self.client,
        )
        self.assertIn(
            "/api/provider-setup/eval/extract-resume-evidence/run",
            self.client,
        )
        self.assertIn(
            "工具 Eval · `extract_resume_evidence` Prompt v2",
            self.page,
        )
        self.assertIn("第一步：生成简历证据提取 Eval 预检", self.page)
        self.assertIn("第二步：执行简历证据提取 Eval 波次", self.page)
        self.assertIn("providerEvidenceEvalConfirmed", self.page)
        self.assertIn("输入仍不含 JD、岗位权重或匹配结论", self.page)
        self.assertIn("不含 JD、真实材料和锁定集", self.page)
        self.assertIn("失败不自动重试", self.page)


    def test_requirement_matching_eval_keeps_scoring_and_context_out(self) -> None:
        self.assertIn(
            "/api/provider-setup/eval/match-requirements-to-evidence/prepare",
            self.client,
        )
        self.assertIn(
            "/api/provider-setup/eval/match-requirements-to-evidence/run",
            self.client,
        )
        self.assertIn(
            "工具 Eval · `match_requirements_to_evidence` Prompt v4",
            self.page,
        )
        self.assertIn("模型候选：", self.page)
        self.assertIn("工具最终输出：", self.page)
        self.assertIn("确定性策略调整：", self.page)
        self.assertIn("providerMatchEvalConfirmed", self.page)
        self.assertIn("只发送已确认要求和当前有效合成证据", self.page)
        self.assertIn("评分上下文 0", self.page)
        self.assertIn(
            "confirm_confirmed_requirements_and_active_evidence_only: true",
            self.client,
        )
        self.assertIn("confirm_no_scoring_context: true", self.client)
        self.assertIn("失败不自动重试", self.page)

    def test_clarification_question_eval_has_two_stage_confirmed_execution(self) -> None:
        root = pathlib.Path(__file__).resolve().parents[1]
        types = (root / "src" / "types" / "agent.ts").read_text(
            encoding="utf-8"
        )

        self.assertIn(
            "generate-clarification-questions/prepare",
            self.client,
        )
        self.assertIn(
            "generate-clarification-questions/run",
            self.client,
        )
        self.assertIn("第一步：生成问题工具 Eval 预检", self.page)
        self.assertIn("第二步：执行问题工具 Eval 波次", self.page)
        self.assertIn("providerClarificationEvalConfirmed", self.page)
        self.assertIn(
            "模型只起草中立问题措辞",
            self.page,
        )
        self.assertIn(
            "完整 JD 0、完整简历 0、相关证据片段 0",
            self.page,
        )
        self.assertIn("execution_enabled: true", types)
        self.assertIn(
            "model_owns_selection_or_stopping: false",
            types,
        )
        self.assertIn(
            "confirm_selected_gaps_and_history_only: true",
            self.client,
        )
        self.assertIn(
            "confirm_deterministic_selection_and_stopping: true",
            self.client,
        )
        self.assertIn(
            "confirm_related_evidence_kept_local: true",
            self.client,
        )
        self.assertIn(
            "confirm_deterministic_source_and_safety_finalization: true",
            self.client,
        )

    def test_user_evidence_eval_is_two_stage_and_source_bounded(self) -> None:
        root = pathlib.Path(__file__).resolve().parents[1]
        types = (root / "src" / "types" / "agent.ts").read_text(
            encoding="utf-8"
        )

        self.assertIn(
            "/api/provider-setup/eval/validate-user-evidence/prepare",
            self.client,
        )
        self.assertIn(
            "/api/provider-setup/eval/validate-user-evidence/run",
            self.client,
        )
        self.assertIn(
            "工具 Eval · `validate_user_evidence` 窄事实关系 v3",
            self.page,
        )
        self.assertIn("模型逐条选择原子陈述 ID", self.page)
        self.assertIn("分类为目标事实、知识事实、可迁移事实", self.page)
        self.assertIn("不能决定最终状态、能力范围、是否追问", self.page)
        self.assertIn("第二步：执行用户证据验证 Eval 波次", self.page)
        self.assertIn("providerUserEvidenceEvalConfirmed", self.page)
        self.assertIn("execution_enabled: true", types)
        self.assertIn("model_can_emit_claim_text: false", types)
        self.assertIn(
            "confirm_model_selects_statement_ids_only: true",
            self.client,
        )
        self.assertIn(
            "confirm_deterministic_source_scope_and_confirmation: true",
            self.client,
        )

    def test_optimization_plan_eval_has_two_stage_confirmed_execution(
        self,
    ) -> None:
        root = pathlib.Path(__file__).resolve().parents[1]
        types = (root / "src" / "types" / "agent.ts").read_text(
            encoding="utf-8"
        )

        self.assertIn(
            "/api/provider-setup/eval/"
            "generate-resume-optimization-plan/prepare",
            self.client,
        )
        self.assertIn(
            "/api/provider-setup/eval/"
            "generate-resume-optimization-plan/run",
            self.client,
        )
        self.assertIn(
            "工具 Eval · `generate_resume_optimization_plan` Gap 合同 v2",
            self.page,
        )
        self.assertIn(
            "requirements、resume_structure、evidence、matches、gaps",
            self.page,
        )
        self.assertIn("模型不能输出简历句子", self.page)
        self.assertIn("providerOptimizationPlanEvalConfirmed", self.page)
        self.assertIn("第二步：执行优化方案工具 Eval 波次", self.page)
        self.assertIn("execution_enabled: true", types)
        self.assertIn("model_can_emit_resume_text: false", types)
        self.assertIn("model_can_decide_confirmation: false", types)
        self.assertIn(
            "confirm_model_emits_plan_codes_only: true",
            self.client,
        )
        self.assertIn(
            "confirm_deterministic_risk_confirmation_and_constraints: true",
            self.client,
        )
        self.assertIn(
            "confirm_user_decisions_and_agent_state_unchanged: true",
            self.client,
        )

    def test_targeted_resume_eval_is_confirmed_and_decision_bounded(
        self,
    ) -> None:
        root = pathlib.Path(__file__).resolve().parents[1]
        types = (root / "src" / "types" / "agent.ts").read_text(
            encoding="utf-8"
        )

        self.assertIn(
            "/api/provider-setup/eval/generate-targeted-resume/prepare",
            self.client,
        )
        self.assertIn(
            "/api/provider-setup/eval/generate-targeted-resume/run",
            self.client,
        )
        self.assertIn(
            "工具 Eval · `generate_targeted_resume` 真实模型 v1",
            self.page,
        )
        self.assertIn(
            "optimization_plan、available_facts、requirements、"
            "target_structure、preserve_constraints",
            self.page,
        )
        self.assertIn(
            "保留原文、拒绝和 Gap action 必须输出零操作",
            self.page,
        )
        self.assertIn("第二步：执行目标简历工具 Eval 波次", self.page)
        self.assertIn("execution_enabled: true", types)
        self.assertIn("model_can_write_resume_text: true", types)
        self.assertIn(
            "model_can_change_locked_decisions: false",
            types,
        )
        self.assertIn(
            "deterministic_source_decision_and_constraint_enforcement: true",
            types,
        )
        self.assertIn(
            "confirm_locked_user_decisions_and_agent_state_unchanged: true",
            self.client,
        )
        self.assertIn(
            "confirm_protected_and_gap_actions_not_executed: true",
            self.client,
        )

    def test_reviewer_eval_wave_is_two_phase_and_explicitly_confirmed(
        self,
    ) -> None:
        root = pathlib.Path(__file__).resolve().parents[1]
        types = (root / "src" / "types" / "agent.ts").read_text(
            encoding="utf-8"
        )

        self.assertIn(
            "/api/provider-setup/eval/"
            "review-resume-and-generate-defense-pack/prepare",
            self.client,
        )
        self.assertIn(
            "工具 Eval · `review_resume_and_generate_defense_pack` "
            "Reviewer Prompt v3",
            self.page,
        )
        self.assertIn("先由独立 Reviewer 检查最终简历", self.page)
        self.assertIn("才允许为其中 3–5 条已选 claim 生成答辩包", self.page)
        self.assertIn("生成者理由、自评分、生成历史、旧评审", self.page)
        self.assertIn(
            "review-resume-and-generate-defense-pack/run",
            self.client,
        )
        self.assertIn("providerReviewerEvalConfirmed", self.page)
        self.assertIn("第二步：执行独立评审与答辩包 Eval 波次", self.page)
        self.assertIn("本地代码根据高风险与范围元数据派生精确边界代码", self.page)
        self.assertIn("避免无关默认满分稀释失败", self.page)
        self.assertIn("笼统参与措辞若遗漏全部具体行动原子", self.page)
        self.assertIn("execution_enabled: boolean", types)
        self.assertIn(
            "wave_version: 'reviewer-defense-live-eval-v3'",
            types,
        )
        self.assertIn(
            "finalization_policy_version: "
            "'reviewer-defense-finalization-v2'",
            types,
        )
        self.assertIn(
            "confirm_exact_six_part_context_only: true",
            self.client,
        )
        self.assertIn(
            "confirm_defense_requires_exact_approved_review_binding: true",
            self.client,
        )
        self.assertIn(
            "model_can_set_final_eligibility: false",
            types,
        )
        self.assertIn(
            "defense_pack_requires_approved_exact_version: true",
            types,
        )


if __name__ == "__main__":
    unittest.main()

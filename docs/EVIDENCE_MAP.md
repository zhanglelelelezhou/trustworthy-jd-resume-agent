# 工程证据索引

本页把 README 中的关键主张映射到实现、测试和复现命令，帮助招聘者和技术面试官快速验证，而不必从数百个文件开始搜索。

## 一键验证

```powershell
python -m unittest discover -s tests
npm run build
```

当前本地基线：

```text
Python: 493 run, 492 passed, 1 skipped by design
Frontend: production build passed
```

公开仓库启用 GitHub Actions 后，同一组命令会在无个人凭证、无真实材料的 Windows Runner 上执行。

## 主张与证据

| 工程主张 | 主要实现 | 代表性测试 |
|---|---|---|
| 六步、九阶段、22 节点条件执行图 | `evals/six_step_execution.py`、`evals/six_step_plan.py` | `test_six_step_execution_envelope.py`、`test_single_case_executor_frontend_contract.py` |
| 九个工具拥有独立职责和结构化合同 | `agent_service/tools.py`、`agent_service/domain.py` | `test_tools.py`、`test_component_certification_audit.py` |
| Requirement → Evidence → Match 来源链 | `agent_service/domain.py`、`agent_service/gates.py` | `test_gates_and_commits.py`、`test_match_requirements_live_eval.py` |
| 评分由版本化确定性代码完成 | `agent_service/scoring.py` | `test_match_score_eval.py`、`test_resume_coverage_score_eval.py` |
| 每个模型工具使用最小 Context | `agent_service/privacy_gateway.py` 及各工具 Eval 模块 | `test_outbound_privacy_gateway.py`、`test_untrusted_input_boundaries.py` |
| 浏览器不能读取 Provider 密钥 | `agent_service/credential_store.py`、`agent_service/provider_setup.py` | `test_credential_vault.py`、`test_provider_setup_api.py` |
| 本地 API 只接受受信来源和认证请求 | `agent_service/security.py`、`agent_service/api.py` | `test_local_api_security.py`、`test_server_config.py` |
| 一次性令牌阻止重复或并发发送 | `agent_service/execution_control.py` | `test_execution_control.py`、`test_single_node_canary_execution.py` |
| 节点预算事务支持失败与崩溃恢复 | `agent_service/node_transaction.py`、`agent_service/eval_ledger.py` | `test_node_transaction.py`、`test_eval_ledger.py` |
| 状态制品和检查点使用加密及哈希绑定 | `agent_service/eval_state_artifact.py`、`agent_service/single_case_checkpoint_handoff.py` | `test_encrypted_persistence.py`、`test_single_case_checkpoint_handoff.py` |
| 模型语义与真实性分别评估 | `agent_service/*_eval.py`、`evals/catalog.py` | 九组 `*_live_eval.py` 与 `*_eval_preview.py` |
| Reviewer 与当前草稿、版本和来源绑定 | `agent_service/reviewer_eval.py`、`agent_service/application.py` | `test_review_flow.py`、`test_reviewer_live_eval.py` |

## 当前可信执行链证据

单案例执行链当前提交到第 5 节点：

| 节点 | 类型 | 主要实现与测试 |
|---:|---|---|
| 1. `extract_requirements` | 真实模型节点 | `single_node_canary*`、`test_single_node_canary_execution.py` |
| 2. `extract_evidence` | 真实模型节点 | `single_case_next_node_execution.py`、对应测试 |
| 3. `match_initial` | 真实模型节点 | `single_case_match_node_execution.py`、对应测试 |
| 4. `score_initial` | 本地确定性节点 | `single_case_score_node_execution.py`、对应测试 |
| 5. `questions_round_1` | 真实模型节点 | `single_case_questions_node_execution.py`、对应测试 |
| 6. `validate_round_1_answer_1` | 只读预检 | `single_case_first_answer_preflight.py`、对应测试 |

真实 Provider 的响应和本地费用账本不会提交到公开仓库；公开证据保留执行合同、确定性检查和脱敏后的结果指标。

## 如何正确解释这些证据

- 自动化测试证明确定性合同和已覆盖故障边界，不证明所有模型输入都一定正确；
- 合成 Eval 证明模型在当前 Gold 和阈值下通过，不代表真实用户效果；
- 九工具组件认证不等于 22 节点端到端已经完成；
- 第 6 节点预检通过不等于第 6 节点已执行；
- 当前版本是 Engineering Preview，真实材料与正式业务入口保持关闭。

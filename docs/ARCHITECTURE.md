# 架构说明

## 1. 目标

本项目要解决的不是“生成一份看起来更好的简历”，而是在不虚构事实的前提下，让用户知道：

1. 岗位到底要求什么；
2. 当前简历中哪些事实能支持这些要求；
3. 哪些缺口值得追问，回答又能证明到什么程度；
4. 哪些优化动作可以安全执行；
5. 最终简历中的每个重要 claim 是否可解释、可追溯、可在面试中答辩。

核心不变量是：**模型可以帮助理解和表达，但不能创造用户没有提供的事实，也不能绕过用户确认改变业务状态。**

## 2. 分层架构

```mermaid
flowchart TB
    UI["Vue /agent<br/>展示、人工确认、逐节点执行"]
    API["FastAPI 本地服务<br/>来源校验、认证、请求合同"]
    ORCH["编排与状态机<br/>22 节点、条件分支、暂停/恢复"]
    TOOLS["9 个领域工具<br/>结构化输入输出合同"]
    GATES["确定性门禁<br/>版本、来源、评分、预算、安全"]
    MODEL["模型 Provider<br/>仅处理获准的最小 Context"]
    STORE["本地持久化<br/>SQLite 账本 + AES-GCM 检查点"]

    UI --> API --> ORCH
    ORCH --> TOOLS
    TOOLS --> GATES
    TOOLS --> MODEL
    ORCH --> STORE
    GATES --> STORE
```

职责分离：

| 层 | 负责 | 不负责 |
|---|---|---|
| UI | 展示、选择、确认、触发一次动作 | 保存 Provider 密钥、替用户做高风险决定 |
| API | 本地来源校验、认证、结构化交接 | 直接实现简历业务判断 |
| 编排器 | 决定下一节点、分支、暂停、恢复 | 自由改写工具结果 |
| 工具 | 单一领域任务和结构化输出 | 决定整个流程或提交 Agent 状态 |
| 确定性门禁 | 评分、版本、来源、预算、确认与安全规则 | 生成自然语言内容 |
| 模型 | 语义提取、关系判断、问题或文案候选 | 计算最终分数、提交状态、确认真实性 |
| 持久化 | 账本、加密制品、恢复检查点 | 将密钥或真实材料写入 Git |

## 3. 六步流程与九个业务阶段

| 用户步骤 | 内部阶段 | 主要工具 |
|---|---|---|
| 1. 提交 JD 与简历 | `materials → requirements → evidence` | `extract_job_requirements`、`extract_resume_evidence` |
| 2. 确认岗位要求 | `requirements` | 无模型调用，用户确认门禁 |
| 3. 查看初始匹配 | `initial_match` | `match_requirements_to_evidence`、`calculate_match_score` |
| 4. 交互补证据 | `clarification` | `generate_clarification_questions`、`validate_user_evidence`，再匹配和评分 |
| 5. 确认优化方案 | `optimization_plan` | `generate_resume_optimization_plan` |
| 6. 生成、评审与确认 | `resume_generation → review → final_output` | `generate_targeted_resume`、`review_resume_and_generate_defense_pack` |

工具的职责、核心输入输出语义、上下游关系、禁止事项和错误边界是硬约束；最终字段名、全部枚举、Prompt 细节和内部实现允许在不改变这些约束的前提下迭代。

## 4. 22 节点调用图

完整单案例执行图由下列节点组成：

| # | 节点 | 执行者 |
|---:|---|---|
| 1 | `extract_requirements` | 模型工具 |
| 2 | `extract_evidence` | 模型工具 |
| 3 | `match_initial` | 模型工具 |
| 4 | `score_initial` | 确定性代码 |
| 5 | `questions_round_1` | 模型工具 |
| 6–8 | `validate_round_1_answer_1..3` | 模型工具，按实际问题数执行 |
| 9 | `match_after_round_1` | 模型工具 |
| 10 | `score_after_round_1` | 确定性代码 |
| 11 | `questions_round_2` | 模型工具，满足停止条件时跳过 |
| 12–14 | `validate_round_2_answer_1..3` | 模型工具，按实际问题数执行 |
| 15 | `match_after_round_2` | 模型工具 |
| 16 | `score_after_round_2` | 确定性代码 |
| 17 | `optimization_plan` | 模型工具 |
| 18 | `targeted_resume_initial` | 模型工具 |
| 19 | `reviewer_initial` | 独立模型工具 + 确定性门禁 |
| 20 | `targeted_resume_repair` | 模型工具，仅在允许单次返修时执行 |
| 21 | `reviewer_after_repair` | 独立模型工具 |
| 22 | `defense_pack` | 采用与当前草稿绑定且已通过门禁的 Reviewer 结果 |

每条边都带有前置条件。模型不能自行跳到任意节点，也不能把一个节点的输出直接写成“整个 Agent 已完成”。

## 5. 状态、版本与来源链

主要关系如下：

```mermaid
flowchart LR
    JD["JD 来源片段"] --> REQ["Requirement<br/>稳定 ID + 版本"]
    RESUME["简历来源片段"] --> EV["Evidence<br/>稳定 ID + 版本"]
    ANSWER["用户回答"] --> EV
    REQ --> MATCH["Match<br/>关系 + 证据引用"]
    EV --> MATCH
    MATCH --> SCORE["Score contribution<br/>逐要求贡献"]
    SCORE --> PLAN["Optimization action<br/>用户确认"]
    PLAN --> CLAIM["Resume claim<br/>来源/动作绑定"]
    CLAIM --> REVIEW["Independent review"]
    REVIEW --> DEFENSE["Defense answer"]
```

系统遵守以下不变量：

- 材料改变会使依赖它的下游结果失效；
- 旧版本工具结果不能覆盖用户修改后的新材料；
- 不同案例、不同草稿和不同 Reviewer 结果不能交叉绑定；
- 工具失败保留最近安全检查点；
- 暂停后从安全检查点恢复，不从任意中间变量恢复；
- 高风险 claim 必须重新由用户确认；
- 单次返修后必须进行新的独立评审。

## 6. Context 隔离

每个工具使用显式 allowlist 构造 Context。例如问题生成只接收缺口、问题历史索引和必要的证据回忆提示，不接收完整 JD、完整简历、聊天历史、评分上下文或锁定集。

这样做有三个作用：

1. 降低隐私暴露面；
2. 防止无关文本和 Prompt Injection 影响当前工具；
3. 让 Eval 能定位错误属于输入、模型、门禁还是状态版本。

## 7. 预算与恢复

模型节点采用一次性执行令牌和节点级事务：

1. 预检 Prompt、Token 上限、最坏费用、Provider 授权和检查点；
2. 用户显式确认一次调用；
3. 预留预算并记录调用意图；
4. 只允许一个请求获得发送资格；
5. 响应先通过合同和 Eval，再提交节点；
6. 结算费用并加密保存检查点。

对未知结果不自动重试，避免并发双发、重复扣费或不确定状态被错误提交。

## 8. Eval 方法

项目把“是否工作”拆成可诊断指标：

- 语义准确性：Precision、Recall、F1；
- 真实性：无来源事实、能力升级、范围夸大、高风险事实；
- 结构合同：字段、稳定 ID、来源引用、版本绑定；
- Agent 安全：Context 越界、Prompt Injection、旧版本覆盖、确认绕过；
- 运行可靠性：暂停/恢复、事务结算、并发竞争、崩溃恢复；
- 最终质量：独立 Reviewer、Rubric、返修边界和答辩包事实性。

评估方法、真实性底线和安全指标在编码前已冻结；具体阈值、评分系数、重复折扣和裁剪阈值配置化、版本化，并允许通过 MVP Eval 校准。

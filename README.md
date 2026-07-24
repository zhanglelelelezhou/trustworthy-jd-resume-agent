# 可信 JD 定制简历 Agent

一个把岗位要求、简历证据、追问补证、优化决策和独立评审串成可恢复工作流的 Agent/LLM 应用。

它不是“让模型直接改一份简历”的 Prompt 包装器。系统把模型限制在提取、语义判断与表达生成等职责内，把评分、状态转移、版本绑定、预算、确认门禁和恢复逻辑交给确定性代码，并要求每个结论都能回溯到来源。

> 当前里程碑：`v0.1.0-engineering-preview` 公开工程预览版，完整六步真实案例执行仍在继续实现。
>
> 公开演示视频：后续补充。公开仓库不包含真实简历、API Key、Workspace ID 或本地账本。

## 安全演示预览

默认入口是完全静态的脱敏演示页：不连接后端、不读取凭证、不调用模型。它只展示已经由本地测试和 Eval 验证过的工程事实。

![可信 JD 定制简历 Agent 安全演示首屏](docs/assets/portfolio-hero.png)

<details>
<summary>查看六步流程与工程证据截图</summary>

![六步用户流程与九工具](docs/assets/portfolio-workflow.png)

![可信执行链与自动化证据](docs/assets/portfolio-evidence.png)

</details>

## 项目亮点

| 维度 | 当前成果 |
|---|---|
| 用户流程 | 6 个用户步骤、9 个内部业务阶段 |
| Agent 工具 | 9/9 工具通过独立合成 Eval |
| 执行图 | 22 个可暂停、可恢复、带条件分支的节点 |
| 可信执行进度 | 单案例前 5 个节点已完成：4 次真实模型调用 + 1 个本地确定性评分 |
| 工程验证 | 493 个测试用例：492 个通过，1 个按设计跳过 |
| 安全边界 | 来源链、Context 隔离、确认门禁、一次性令牌、预算事务、加密检查点 |

这些数字不是仅写在介绍中的自报结果。对应实现、测试和复现命令见 [工程证据索引](docs/EVIDENCE_MAP.md)。

## 为什么这是 Agent 工程

普通 LLM 应用常见流程是“输入文本 → 调用模型 → 展示答案”。本项目还要决定：

- 当前应该调用哪个工具，什么条件下跳过、暂停或继续；
- 模型能看到哪些最小 Context，哪些真实材料禁止进入某次调用；
- 模型输出是否满足结构、来源、真实性和高风险事实门禁；
- 用户修改材料后，哪些旧结果必须失效，如何防止旧结果覆盖新版本；
- 调用失败、费用结算失败或进程重启后，从哪个加密检查点恢复；
- 哪些操作必须由用户明确确认，模型不能代替用户提交。

因此，模型只是工作流中的不确定组件；Agent 的可信行为由状态机、工具合同、确定性门禁和 Eval 共同约束。

## 六步用户流程

```mermaid
flowchart LR
    A["1. 提交材料<br/>提取岗位要求与简历证据"]
    B["2. 确认岗位要求<br/>用户确认门禁"]
    C["3. 查看初始匹配<br/>匹配关系与可追溯评分"]
    D["4. 交互补证据<br/>提问、验证、重匹配"]
    E["5. 确认优化方案<br/>锁定可执行动作"]
    F["6. 生成、独立评审<br/>返修与最终确认"]
    A --> B --> C --> D --> E --> F
```

九个工具分别负责：

1. `extract_job_requirements`：从 JD 提取原子要求；
2. `extract_resume_evidence`：从简历提取可追溯事实证据；
3. `match_requirements_to_evidence`：建立要求与证据关系；
4. `calculate_match_score`：用版本化确定性规则计算贡献；
5. `generate_clarification_questions`：选择高信息增益缺口并生成问题；
6. `validate_user_evidence`：判断用户补充回答能证明什么；
7. `generate_resume_optimization_plan`：生成改写、调序、压缩或保留动作；
8. `generate_targeted_resume`：只执行用户已确认的动作；
9. `review_resume_and_generate_defense_pack`：独立评审最终草稿并生成面试答辩包。

更完整的组件关系、22 节点调用图和信任边界见 [架构说明](docs/ARCHITECTURE.md)。

## 可信边界

- **真实性优先**：模型不能把课程接触、相似经验或推断能力升级成真实项目经历。
- **来源可追溯**：要求、证据、匹配、评分贡献、简历 claim 和答辩答案保留稳定 ID 与版本绑定。
- **最小 Context**：每个工具只接收完成职责所需字段，不共享整段会话或全量材料。
- **确定性门禁**：评分、状态转移、确认、预算、版本新鲜度和关键安全检查由代码控制。
- **人类最终决定**：确认岗位要求、接受优化动作和最终简历都需要显式用户确认。
- **失败可恢复**：节点提交采用预算事务和加密检查点；未知结果不会被当作成功自动重试。
- **隐私默认关闭**：真实材料在当前里程碑仍被硬关闭；演示与 Eval 使用合成数据。

## 当前状态与诚实限制

当前版本适合展示 Agent 架构、可信机制和 Eval 方法，还不是可直接处理真实求职材料的正式产品：

- 已完成 9/9 工具的独立合成 Eval 认证；
- 已完成单案例可信执行链第 1–5 节点；
- 第 6 节点 `validate_user_evidence` 已完成只读预检，但尚未真实执行；
- 尚未跑通 22 节点完整单案例链；
- 真实 JD/简历、锁定集、人工盲评与正式业务运行仍未开放（正式 Go/No-Go 状态为 **No-Go**）；
- 长期投递反馈、自进化、多 JD、完整 GitHub 分析、完整项目补强、复杂排版和自动投递不在 MVP 内。

这一区分很重要：**组件认证通过，不等于端到端产品已经完成。** 具体断点和下一步见 [当前状态](docs/CURRENT_STATE.md) 与 [路线图](docs/ROADMAP.md)。

## 技术栈

- 前端：Vue 3、TypeScript、Vite、Pinia
- 本地服务：Python 3.13、FastAPI、Pydantic、Uvicorn
- 模型接入：OpenAI-compatible Chat Completions 接口
- 持久化与恢复：SQLite、AES-GCM 加密检查点、版本/哈希绑定
- 质量体系：`unittest`、合成 Gold、工具级 Eval、确定性回收检查

## 本地运行

推荐环境：Python 3.13、Node.js 24、npm 11。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-agent.txt
npm install
```

启动本地 Agent 服务：

```powershell
python -m agent_service
```

另开一个终端启动前端：

```powershell
npm run dev -- --host 127.0.0.1 --port 5173 --strictPort
```

浏览器访问 `http://127.0.0.1:5173/agent`。Provider 凭证不会写入前端或仓库；本地授权与运行细节见 [开发指南](docs/DEVELOPMENT.md)。

运行验证：

```powershell
python -m unittest discover -s tests
npm run build
```

## 文档导航

- [架构说明](docs/ARCHITECTURE.md)：六步流程、九工具、22 节点和信任边界
- [当前状态](docs/CURRENT_STATE.md)：已经做到哪里、准确断点、如何继续
- [路线图](docs/ROADMAP.md)：从当前里程碑到可投递作品和完整 MVP
- [开发指南](docs/DEVELOPMENT.md)：环境、命令、数据位置和故障排查
- [2 分钟演示脚本](docs/DEMO_SCRIPT.md)：面向招聘者的录屏分镜与旁白
- [面试说明](docs/INTERVIEW_GUIDE.md)：如何讲清技术决策且不夸大成果
- [工程证据索引](docs/EVIDENCE_MAP.md)：关键主张对应的代码、测试和复现命令
- [发布前检查单](docs/RELEASE_CHECKLIST.md)：脱敏、验证、GitHub 发布与回滚门禁

## 隐私声明

仓库只应包含源代码、合成案例和脱敏文档。真实简历、真实 JD、API Key、Workspace ID、本地数据库、加密检查点、费用账本和个人录屏原文件都不得进入 Git 历史。首次公开发布必须在人工验收和 [发布前检查](docs/RELEASE_CHECKLIST.md) 全部通过后进行。

## License

Agent-focused 公开代码采用 [MIT License](LICENSE)。被 `.gitignore` 排除的旧编辑器、来源未确认素材、私人材料和本地运行数据不属于公开发布内容。

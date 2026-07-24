# 开发指南

## 1. 环境

推荐：

- Windows 10/11；
- Python 3.13；
- Node.js 24 与 npm 11；
- PowerShell；
- 支持 OpenAI-compatible Chat Completions 的 Provider（只有真实模型 Eval/执行需要）。

安装依赖：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-agent.txt
npm install
```

如果 PowerShell 禁止激活脚本，可在当前终端临时使用：

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

## 2. 启动

必须先进入项目根目录。看到 `package.json`、`agent_service` 和 `src` 才是正确位置：

```powershell
Set-Location <项目根目录>
Get-ChildItem package.json, agent_service, src
```

启动本地服务：

```powershell
python -m agent_service
```

默认只绑定回环地址 `127.0.0.1:8000`，不会监听局域网公网地址。

另开终端启动前端：

```powershell
npm run dev -- --host 127.0.0.1 --port 5173 --strictPort
```

打开：

```text
http://127.0.0.1:5173/agent
```

## 3. 当前机器的本地 Node 备用方式

如果 `npm` 未加入 PATH，但仓库本地仍有 `.tools` 中的 Node，可以在当前开发目录使用：

```powershell
$nodeDir = (Resolve-Path '.\.tools\node-v24.18.0-win-x64').Path
$env:PATH = "$nodeDir;$env:PATH"
& "$nodeDir\npm.cmd" run dev -- --host 127.0.0.1 --port 5173 --strictPort
```

`.tools` 是本地工具目录，已被 Git 忽略，公开仓库用户应自行安装 Node.js。

## 4. Provider 与凭证

Provider 配置通过 `/agent` 页面完成。原则：

- API Key 保存在 Windows Credential Manager；
- 页面和前端 API 不允许回读原值；
- Workspace ID、固定端点和授权状态需要匹配同一 Provider 合同；
- 正式调用前必须先通过不联网预检，再由用户签发一次性令牌；
- 令牌绑定节点、检查点、Prompt、模型、费用上限和调用意图，过期或页面报错后不得盲目重试。

不要把 Key 放进 `.env`、源代码、截图、测试夹具、Issue、README 或聊天记录。

## 5. 本地数据

正式运行数据不在仓库中，默认位于：

```text
%LOCALAPPDATA%\JDResumeAgent\
```

主要包括：

- `projects.sqlite3`：本地项目状态；
- `eval-ledger.sqlite3`：Eval 预算与费用账本；
- `eval-state-artifacts.sqlite3`：加密状态制品；
- 加密检查点和恢复所需的本地元数据。

这些文件不得进入 Git。删除或移动前要先停止本地服务，并确认是否仍需恢复当前可信执行链。

## 6. 验证

Python 全量回归：

```powershell
python -m unittest discover -s tests
```

前端类型检查与生产构建：

```powershell
npm run build
```

当前基线：

```text
Python: 493 run, 492 passed, 1 skipped by design
Frontend: build passed
```

修改状态机、工具合同、Context、预算或安全边界后，必须重新运行全量回归。只修改说明文档也要至少检查链接、敏感信息和 Git 变更列表。

## 7. 常见问题

### `No module named agent_service`

原因通常是终端不在项目根目录。先 `Set-Location` 到同时包含 `agent_service` 和 `package.json` 的目录，再运行命令。

### `npm` 无法识别

先安装 Node.js 并重开终端，或使用上面的仓库本地 Node 备用方式。`python` 环境和 `npm` 环境彼此独立。

### 按钮没有反应

先检查：

1. 服务和前端两个终端是否仍在运行；
2. 页面是否打开 `/agent`；
3. 是否需要先勾选人工确认框；
4. 上一个预检或令牌是否已经过期；
5. 浏览器开发者工具和服务终端是否有错误。

过期或失败后应重新生成预检，不能反复点击旧按钮。

### 真实调用失败或结果未知

不要立即重试。先读取本地账本和检查点，确认请求是否获得发送资格、Provider 是否已尝试、费用状态是什么，再决定是否允许生成新的调用意图。

## 8. Mentor 开发节奏

本项目后续仍按单切片推进：

1. 说明本步做什么；
2. 说明怎么实现；
3. 说明为什么这样设计；
4. 指出最值得掌握的 Agent 工程知识；
5. 完成实现和自动化验证；
6. 用户按具体步骤人工验收；
7. 用户明确“继续”后才进入下一切片。

当前下一切片见 [当前状态](CURRENT_STATE.md)。

# 发布前检查单

公开 GitHub 是不可逆扩散动作。即使之后删除文件，密钥和真实材料也可能仍留在 Git 历史、Fork、缓存或录屏中。因此只有本清单全部通过，并由用户人工验收后才能发布。

## 1. 内容边界

- [ ] README 中的完成数字与 [当前状态](CURRENT_STATE.md) 一致；
- [ ] 明确写出组件认证、端到端进度和 Agent No-Go；
- [ ] 没有把合成 Eval 写成真实用户效果；
- [ ] 没有声称真实材料、自动投递或延期能力已经可用；
- [ ] 文档链接、Mermaid 图和命令可读；
- [ ] 演示视频时长、字幕和旁白通过人工观看。

## 2. 禁止进入 Git 的内容

- [ ] `my-resume.pdf`；
- [ ] 任何真实简历、JD、聊天记录或个人联系方式；
- [ ] API Key、Token、Cookie、Workspace ID、完整个人端点；
- [ ] `.env*`、凭证导出、证书和私钥；
- [ ] SQLite 数据库、费用账本、加密检查点和运行日志；
- [ ] Windows 用户名、绝对本地路径和控制台个人信息；
- [ ] 内部 Agent 指令、完整设计会话和切片状态日志；
- [ ] 未脱敏的截图、视频、音轨和项目压缩包。
- [ ] 来源或再发布权不明确的模板、抓取素材和第三方视觉资源。

当前 `.gitignore` 已覆盖已知本地文件，但 `.gitignore` 不是安全证明。提交前仍需检查实际文件列表和历史。

## 2.1 许可证边界

- [x] Agent-focused 公开代码采用 MIT License；
- [x] `package.json` 与根目录 `LICENSE` 的许可证声明一致；
- [ ] 实际 Git 候选中不含被排除的旧编辑器和来源未确认素材；
- [ ] 第三方依赖仍遵守各自许可证，不能把项目的 MIT 声明解释为替代第三方许可。

## 3. 截图和视频脱敏

- [ ] Provider 卡片中的 Workspace 和端点已裁剪或遮挡；
- [ ] 浏览器书签、标签、下载栏和通知没有个人信息；
- [ ] 终端提示符没有 Windows 用户名；
- [ ] 页面只使用合成案例；
- [ ] 没有展示执行令牌、调用意图、检查点密文或账本主键；
- [ ] 遮挡使用不透明覆盖，不使用可逆模糊或半透明图层；
- [ ] 导出成片后逐帧快速复查，而不是只检查剪辑工程。

## 4. 本地验证

```powershell
python -m unittest discover -s tests
npm run build
```

- [ ] Python 结果不低于当前基线 `493 run / 492 passed / 1 skipped by design`；
- [ ] 前端生产构建通过；
- [ ] `/agent` 页面可打开；
- [ ] README 的启动命令在干净终端中验证；
- [ ] 公开演示不依赖个人数据库或真实凭证才能理解。

## 5. 初始化 Git 前检查

当前目录尚未形成有效 Git 历史，这是最安全的脱敏时机。

先只查看候选文件：

```powershell
rg --files --hidden -g '!.git/**' -g '!node_modules/**' -g '!dist/**' -g '!.tools/**'
```

检查敏感文件名：

```powershell
rg --files --hidden -g '!.git/**' -g '!node_modules/**' |
  Select-String -Pattern 'resume|cv|secret|credential|token|key|sqlite|database|ledger|checkpoint' -CaseSensitive:$false
```

- [ ] 人工确认每个命中文件都可公开；
- [ ] 忽略规则中的私有文件确实不在候选列表；
- [ ] 没有为了“方便”复制本地数据库或真实样例到仓库。
- [ ] 已审计旧编辑器、模板组件和视觉素材的来源；无法确认授权的内容从公开版本移除；
- [ ] 已决定公开完整应用还是 Agent-focused 作品分支。推荐后者，避免旧编辑器稀释 Agent 项目主题。

## 6. 首次提交后、发布前检查

首次本地提交只能在用户验收后创建。创建后检查：

```powershell
git status --short
git ls-files
git log --stat --oneline
```

再做只返回文件名的敏感模式扫描：

```powershell
git grep -IlEi '(api[_-]?key|access[_-]?token|authorization:|bearer[[:space:]]+[a-z0-9._-]{12,}|workspace[_-]?id)' -- .
```

命中字段名、测试假值或安全代码并不一定是泄密，但每一项必须人工打开核对；不要在聊天或 Issue 中粘贴疑似密钥原值。

- [ ] `git ls-files` 不含任何禁止文件；
- [ ] 敏感模式命中均为字段名、假值或安全逻辑；
- [ ] Git 历史从第一条提交开始就是干净的；
- [ ] 远程仓库先设为 Private 完成最终预览；
- [ ] 用户明确批准后才切换 Public；
- [ ] 发布版本与当前代码、测试数字和演示画面一致。

## 7. GitHub 页面验收

- [ ] 仓库名称和描述突出“可信 JD 定制简历 Agent”；
- [ ] README 首屏 15 秒内能看到定位、数字和诚实边界；
- [ ] Topics 建议：`llm`、`agent`、`context-engineering`、`evals`、`fastapi`、`vue`；
- [ ] About 区添加演示链接；
- [ ] Release/Tag 建议：`v0.1.0-engineering-preview`；
- [ ] 简历只引用已经公开且可访问的仓库/演示链接；
- [ ] 用退出登录或无痕窗口验证访问权限和所有链接。

## 8. Go/No-Go

只有以下条件同时满足才是 **Go**：

1. 自动化测试和构建通过；
2. 敏感文件、实际追踪文件和 Git 历史三重检查通过；
3. 演示逐帧脱敏通过；
4. README 没有夸大当前完成度；
5. 用户完成本地人工验收并明确说可以发布。

任一项不满足即 **No-Go**。No-Go 时保留本地成果，修正后重新走检查，不用删除远程历史来“补救”。

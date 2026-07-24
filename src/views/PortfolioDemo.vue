<script setup lang="ts">
const sixSteps = [
  ['01', '提交材料', '分别提取岗位原子要求与简历事实证据'],
  ['02', '确认要求', '用户确认岗位理解，模型不能替用户提交'],
  ['03', '初始匹配', '建立要求—证据关系并由代码计算贡献'],
  ['04', '交互补证', '只追问高信息增益缺口，回答需重新验证'],
  ['05', '确认方案', '用户逐项接受、修改、拒绝或保留优化动作'],
  ['06', '生成与评审', '执行已确认动作，独立 Reviewer 审查后再确认'],
]

const tools = [
  'extract_job_requirements',
  'extract_resume_evidence',
  'match_requirements_to_evidence',
  'calculate_match_score',
  'generate_clarification_questions',
  'validate_user_evidence',
  'generate_resume_optimization_plan',
  'generate_targeted_resume',
  'review_resume_and_generate_defense_pack',
]

const completedNodes = [
  ['1', 'extract_requirements', '真实模型'],
  ['2', 'extract_evidence', '真实模型'],
  ['3', 'match_initial', '真实模型'],
  ['4', 'score_initial', '确定性代码'],
  ['5', 'questions_round_1', '真实模型'],
]

const trustRules = [
  ['来源链', 'Requirement → Evidence → Match → Score → Claim 全程保留稳定 ID 与版本绑定'],
  ['最小 Context', '每个工具只接收完成当前职责所需的 allowlist 字段'],
  ['确定性门禁', '评分、状态转移、预算、版本新鲜度与用户确认由代码控制'],
  ['失败可恢复', '一次性令牌、节点事务和 AES-GCM 检查点处理重复点击、超时与崩溃'],
]
</script>

<template>
  <main class="portfolio-demo" data-demo-safe="true">
    <nav class="demo-nav" aria-label="演示导航">
      <a class="brand" href="#top">
        <span class="brand-mark">T</span>
        <span>Trustworthy Resume Agent</span>
      </a>
      <div class="nav-links">
        <a href="#workflow">六步流程</a>
        <a href="#evidence">工程证据</a>
        <router-link to="/agent">工程控制台</router-link>
      </div>
    </nav>

    <section id="top" class="hero">
      <div class="hero-copy">
        <span class="kicker">ENGINEERING PREVIEW · SAFE DEMO</span>
        <h1><span>让简历优化的每个结论</span><br><em>有来源 · 可解释 · 能恢复</em></h1>
        <p class="hero-summary">
          一个把岗位要求、简历证据、追问补证、优化决策和独立评审串成
          可恢复工作流的 Agent/LLM 应用。
        </p>
        <div class="hero-actions">
          <a class="primary-action" href="#workflow">查看六步工作流</a>
          <a class="secondary-action" href="#boundary">查看诚实边界</a>
        </div>
        <p class="safe-note">本页面为只读脱敏展示：不连接后端、不读取凭证、不调用模型。</p>
      </div>

      <div class="hero-proof" aria-label="当前工程成果">
        <article>
          <strong>9 / 9</strong>
          <span>工具通过独立合成 Eval</span>
        </article>
        <article>
          <strong>22</strong>
          <span>条件节点，可暂停与恢复</span>
        </article>
        <article>
          <strong>5 / 22</strong>
          <span>可信执行链已提交节点</span>
        </article>
        <article>
          <strong>493</strong>
          <span>自动化测试用例</span>
        </article>
      </div>
    </section>

    <section id="workflow" class="section-block">
      <div class="section-heading">
        <span>01 · WORKFLOW</span>
        <h2>六步用户流程，九个单一职责工具</h2>
        <p>模型负责理解与候选表达，确定性代码负责决定系统是否允许继续。</p>
      </div>

      <div class="step-grid">
        <article v-for="[number, title, description] in sixSteps" :key="number" class="step-card">
          <span>{{ number }}</span>
          <h3>{{ title }}</h3>
          <p>{{ description }}</p>
        </article>
      </div>

      <div class="tool-strip" aria-label="九个 Agent 工具">
        <code v-for="tool in tools" :key="tool">{{ tool }}</code>
      </div>
    </section>

    <section class="section-block trust-section">
      <div class="section-heading light">
        <span>02 · TRUST BOUNDARY</span>
        <h2>不是在 Prompt 里写一句“不要编造”</h2>
        <p>真实性来自数据关系、工具合同、Context 边界和本地门禁的共同约束。</p>
      </div>

      <div class="trust-flow" aria-label="来源链">
        <span>Requirement</span><i>→</i>
        <span>Evidence</span><i>→</i>
        <span>Match</span><i>→</i>
        <span>Score</span><i>→</i>
        <span>Plan</span><i>→</i>
        <span>Claim</span>
      </div>

      <div class="trust-grid">
        <article v-for="[title, description] in trustRules" :key="title">
          <h3>{{ title }}</h3>
          <p>{{ description }}</p>
        </article>
      </div>
    </section>

    <section id="evidence" class="section-block evidence-section">
      <div class="section-heading">
        <span>03 · VERIFIED EVIDENCE</span>
        <h2>把“做过”变成可核对的工程证据</h2>
        <p>组件认证和端到端进度分开陈述，避免用测试数字掩盖尚未完成的流程。</p>
      </div>

      <div class="evidence-layout">
        <div class="node-panel">
          <div class="panel-title">
            <div>
              <span>单案例可信执行链</span>
              <strong>前 5 个节点已提交</strong>
            </div>
            <b>4 次模型调用 + 1 次本地评分</b>
          </div>
          <ol>
            <li v-for="[number, name, executor] in completedNodes" :key="number">
              <span>{{ number }}</span>
              <code>{{ name }}</code>
              <small>{{ executor }}</small>
              <b>PASS</b>
            </li>
            <li class="next-node">
              <span>6</span>
              <code>validate_round_1_answer_1</code>
              <small>只读预检</small>
              <b>NEXT</b>
            </li>
          </ol>
        </div>

        <div class="metric-panel">
          <article>
            <span>工具认证</span>
            <strong>9 / 9</strong>
            <p>语义、来源、真实性和安全指标分别验收</p>
          </article>
          <article>
            <span>确定性回归</span>
            <strong>492 + 1</strong>
            <p>492 项通过，1 项按设计跳过</p>
          </article>
          <article>
            <span>自动重试</span>
            <strong>0</strong>
            <p>未知结果必须人工裁决，避免重复发送和扣费</p>
          </article>
        </div>
      </div>
    </section>

    <section id="boundary" class="section-block boundary-section">
      <div>
        <span class="kicker">CURRENT BOUNDARY</span>
        <h2>这是可验证的工程预览，<br>不是已经完成的正式产品。</h2>
      </div>
      <ul>
        <li><b>已完成：</b>九工具合成 Eval 认证、可信链前 5 节点、预算事务和恢复机制。</li>
        <li><b>正在进行：</b>第 6–22 节点的单案例合成端到端验证。</li>
        <li><b>仍未开放：</b>真实 JD/简历、人工盲评、锁定集和正式业务运行。</li>
      </ul>
    </section>

    <footer>
      <div>
        <strong>Trustworthy JD Resume Agent</strong>
        <span>Agent Workflow · Context Engineering · Evals · Deterministic Gates</span>
      </div>
      <router-link to="/agent">查看工程控制台 →</router-link>
    </footer>
  </main>
</template>

<style scoped>
.portfolio-demo {
  --ink: #10223f;
  --muted: #62718b;
  --line: #dbe3ef;
  --paper: #f5f8fc;
  --blue: #2356d8;
  --cyan: #16a8c7;
  min-height: 100vh;
  color: var(--ink);
  background:
    radial-gradient(circle at 88% 4%, rgba(35, 86, 216, 0.12), transparent 24rem),
    linear-gradient(180deg, #fbfdff 0%, #f4f7fb 100%);
}

.demo-nav {
  position: sticky;
  top: 0;
  z-index: 5;
  display: flex;
  justify-content: space-between;
  align-items: center;
  min-height: 68px;
  padding: 0 6vw;
  border-bottom: 1px solid rgba(219, 227, 239, 0.85);
  background: rgba(251, 253, 255, 0.9);
  backdrop-filter: blur(18px);
}

.brand, .nav-links { display: flex; align-items: center; gap: 18px; }
.brand { font-weight: 800; letter-spacing: -0.02em; }
.brand-mark {
  display: grid;
  width: 34px;
  height: 34px;
  place-items: center;
  border-radius: 10px;
  color: #fff;
  background: linear-gradient(135deg, var(--blue), var(--cyan));
}
.nav-links a { color: var(--muted); font-size: 13px; font-weight: 700; }
.nav-links a:hover { color: var(--blue); }

.hero {
  display: grid;
  grid-template-columns: minmax(0, 1.2fr) minmax(300px, 0.8fr);
  gap: 7vw;
  align-items: center;
  min-height: calc(100vh - 68px);
  padding: 9vh 8vw 11vh;
}
.kicker, .section-heading > span {
  color: var(--blue);
  font-size: 12px;
  font-weight: 900;
  letter-spacing: 0.16em;
}
.hero h1 {
  max-width: 820px;
  margin: 22px 0;
  font-size: clamp(40px, 4.45vw, 64px);
  line-height: 1.08;
  letter-spacing: -0.055em;
}
.hero h1 span, .hero h1 em { white-space: nowrap; }
.hero h1 em { color: var(--blue); font-style: normal; }
.hero-summary {
  max-width: 680px;
  color: var(--muted);
  font-size: 19px;
  line-height: 1.85;
}
.hero-actions { display: flex; gap: 12px; margin-top: 32px; }
.hero-actions a {
  padding: 12px 20px;
  border: 1px solid var(--line);
  border-radius: 9px;
  font-weight: 800;
}
.hero-actions .primary-action { color: #fff; border-color: var(--blue); background: var(--blue); }
.safe-note { margin-top: 18px; color: #728099; font-size: 12px; }

.hero-proof {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 12px;
  padding: 12px;
  border: 1px solid var(--line);
  border-radius: 24px;
  background: rgba(255, 255, 255, 0.75);
  box-shadow: 0 24px 70px rgba(41, 65, 108, 0.12);
}
.hero-proof article {
  display: grid;
  align-content: center;
  min-height: 155px;
  padding: 24px;
  border-radius: 16px;
  background: #fff;
}
.hero-proof strong { color: var(--blue); font-size: 42px; line-height: 1; }
.hero-proof span { margin-top: 12px; color: var(--muted); line-height: 1.5; }

.section-block { padding: 11vh 8vw; }
.section-heading { max-width: 760px; margin-bottom: 44px; }
.section-heading h2, .boundary-section h2 {
  margin: 12px 0;
  font-size: clamp(32px, 4vw, 52px);
  line-height: 1.15;
  letter-spacing: -0.045em;
}
.section-heading p { color: var(--muted); font-size: 17px; }
.step-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px; }
.step-card {
  min-height: 190px;
  padding: 26px;
  border: 1px solid var(--line);
  border-radius: 16px;
  background: rgba(255, 255, 255, 0.88);
}
.step-card > span { color: var(--blue); font-family: ui-monospace, monospace; font-weight: 900; }
.step-card h3 { margin: 26px 0 8px; font-size: 22px; }
.step-card p { color: var(--muted); line-height: 1.75; }
.tool-strip { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 24px; }
.tool-strip code {
  padding: 8px 11px;
  border: 1px solid #cbd8ed;
  border-radius: 8px;
  color: #274b86;
  background: #edf4ff;
  font-size: 12px;
}

.trust-section {
  color: #eef5ff;
  background:
    radial-gradient(circle at 12% 18%, rgba(22, 168, 199, 0.18), transparent 24rem),
    #10223f;
}
.section-heading.light > span { color: #65d9ee; }
.section-heading.light p { color: #aebed5; }
.trust-flow {
  display: flex;
  flex-wrap: wrap;
  gap: 12px;
  align-items: center;
  margin: 34px 0;
}
.trust-flow span {
  padding: 11px 15px;
  border: 1px solid rgba(144, 192, 235, 0.35);
  border-radius: 9px;
  background: rgba(255, 255, 255, 0.07);
  font-family: ui-monospace, monospace;
  font-weight: 800;
}
.trust-flow i { color: #65d9ee; font-style: normal; }
.trust-grid { display: grid; grid-template-columns: repeat(2, 1fr); gap: 14px; }
.trust-grid article {
  padding: 24px;
  border: 1px solid rgba(144, 192, 235, 0.22);
  border-radius: 14px;
  background: rgba(255, 255, 255, 0.055);
}
.trust-grid h3 { color: #65d9ee; }
.trust-grid p { margin-top: 9px; color: #bdc9da; line-height: 1.75; }

.evidence-layout { display: grid; grid-template-columns: 1.5fr 0.8fr; gap: 18px; }
.node-panel, .metric-panel article {
  border: 1px solid var(--line);
  border-radius: 16px;
  background: #fff;
  box-shadow: 0 18px 55px rgba(41, 65, 108, 0.08);
}
.node-panel { padding: 24px; }
.panel-title { display: flex; justify-content: space-between; gap: 20px; align-items: end; }
.panel-title div { display: grid; gap: 4px; }
.panel-title span { color: var(--muted); font-size: 12px; }
.panel-title strong { font-size: 22px; }
.panel-title > b { color: var(--blue); font-size: 12px; }
.node-panel ol { display: grid; gap: 8px; margin-top: 22px; list-style: none; }
.node-panel li {
  display: grid;
  grid-template-columns: 32px 1fr 100px 50px;
  gap: 10px;
  align-items: center;
  padding: 12px;
  border-radius: 9px;
  background: #f4faf7;
}
.node-panel li > span {
  display: grid;
  width: 28px;
  height: 28px;
  place-items: center;
  border-radius: 50%;
  color: #fff;
  background: #1c9a62;
}
.node-panel li small { color: var(--muted); }
.node-panel li b { color: #188556; font-size: 11px; }
.node-panel li.next-node { background: #fff8e9; }
.node-panel li.next-node > span { background: #d18a13; }
.node-panel li.next-node b { color: #a46500; }
.metric-panel { display: grid; gap: 12px; }
.metric-panel article { padding: 22px; }
.metric-panel span { color: var(--muted); font-size: 12px; }
.metric-panel strong { display: block; margin: 8px 0; color: var(--blue); font-size: 32px; }
.metric-panel p { color: var(--muted); line-height: 1.6; }

.boundary-section {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 6vw;
  align-items: center;
  border-top: 1px solid var(--line);
  background: #fff;
}
.boundary-section ul { display: grid; gap: 12px; list-style: none; }
.boundary-section li {
  padding: 16px 18px;
  border-left: 4px solid var(--blue);
  border-radius: 0 10px 10px 0;
  color: var(--muted);
  background: var(--paper);
}
.boundary-section b { color: var(--ink); }

footer {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 24px;
  padding: 34px 8vw;
  color: #c2cede;
  background: #0b1930;
}
footer div { display: grid; gap: 4px; }
footer strong { color: #fff; }
footer a { color: #65d9ee; font-weight: 800; }

@media (max-width: 860px) {
  .nav-links a:not(:last-child) { display: none; }
  .hero, .evidence-layout, .boundary-section { grid-template-columns: 1fr; }
  .hero { padding-top: 7vh; }
  .hero-proof { max-width: 620px; }
  .step-grid { grid-template-columns: 1fr 1fr; }
}

@media (max-width: 560px) {
  .demo-nav, .hero, .section-block, footer { padding-left: 20px; padding-right: 20px; }
  .brand > span:last-child { display: none; }
  .hero-proof, .step-grid, .trust-grid { grid-template-columns: 1fr; }
  .node-panel li { grid-template-columns: 28px 1fr; }
  .node-panel li small, .node-panel li b { grid-column: 2; }
}
</style>

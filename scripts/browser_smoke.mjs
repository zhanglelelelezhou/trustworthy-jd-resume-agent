import { writeFileSync } from 'node:fs'


const debugBase = process.argv[2] ?? 'http://127.0.0.1:9222'
const screenshotPath = process.argv[3]

async function findAgentPage() {
  const deadline = Date.now() + 10_000
  while (Date.now() < deadline) {
    try {
      const targets = await fetch(`${debugBase}/json/list`).then(response => response.json())
      const page = targets.find(
        target => target.type === 'page' && target.url.includes('127.0.0.1:5173'),
      )
      if (page) return page
    } catch {
      // The browser may still be starting.
    }
    await new Promise(resolve => setTimeout(resolve, 100))
  }
  throw new Error('未找到 Agent 浏览器页面。')
}

const page = await findAgentPage()
const socket = new WebSocket(page.webSocketDebuggerUrl)
await new Promise((resolve, reject) => {
  socket.addEventListener('open', resolve, { once: true })
  socket.addEventListener('error', () => reject(new Error('无法连接浏览器调试协议。')), {
    once: true,
  })
})

let sequence = 0
const pending = new Map()

socket.addEventListener('message', event => {
  const message = JSON.parse(event.data)
  if (!message.id || !pending.has(message.id)) return
  const { resolve, reject } = pending.get(message.id)
  pending.delete(message.id)
  if (message.error) reject(new Error(message.error.message))
  else resolve(message.result)
})

function send(method, params = {}) {
  const id = ++sequence
  return new Promise((resolve, reject) => {
    pending.set(id, { resolve, reject })
    socket.send(JSON.stringify({ id, method, params }))
  })
}

async function evaluate(expression) {
  const response = await send('Runtime.evaluate', {
    expression,
    awaitPromise: true,
    returnByValue: true,
  })
  if (response.exceptionDetails) {
    throw new Error(response.exceptionDetails.text ?? '浏览器表达式执行失败。')
  }
  return response.result.value
}

async function waitFor(expression, label) {
  const deadline = Date.now() + 10_000
  while (Date.now() < deadline) {
    if (await evaluate(expression)) return
    await new Promise(resolve => setTimeout(resolve, 100))
  }
  throw new Error(`等待页面状态超时：${label}`)
}

await send('Runtime.enable')
await send('Page.enable')

await waitFor(
  `document.body.innerText.includes('提交并提取岗位要求')`,
  '安全会话初始化',
)

await evaluate(`(async () => {
  const checkbox = document.querySelector('.acknowledgement input')
  if (!checkbox) throw new Error('找不到合成材料确认框')
  checkbox.click()
  await new Promise(resolve => setTimeout(resolve, 50))
  const button = [...document.querySelectorAll('button')].find(item =>
    item.textContent.includes('提交并提取岗位要求')
  )
  if (!button || button.disabled) throw new Error('材料提交按钮不可用')
  button.click()
})()`)

await waitFor(
  `document.body.innerText.includes('确认当前要求并计算初始匹配')`,
  '岗位要求提取',
)

await evaluate(`(() => {
  const button = [...document.querySelectorAll('button')].find(item =>
    item.textContent.includes('确认当前要求并计算初始匹配')
  )
  if (!button || button.disabled) throw new Error('岗位要求确认按钮不可用')
  button.click()
})()`)

await waitFor(
  `document.body.innerText.includes('评分贡献：基础分') &&
   document.body.innerText.includes('运行轨迹') &&
   document.body.innerText.includes('initial_match')`,
  '初始匹配展示',
)

const pageState = await evaluate(`(() => ({
  title: document.querySelector('h1')?.textContent?.trim(),
  stage: [...document.querySelectorAll('.session-state span')]
    .map(item => item.textContent.trim())
    .find(item => item.startsWith('阶段：')),
  hasScoreContribution: document.body.innerText.includes('评分贡献：基础分'),
  hasTrace: document.body.innerText.includes('运行轨迹'),
  hasSyntheticWarning: document.body.innerText.includes('请勿粘贴真实姓名'),
  errorVisible: Boolean(document.querySelector('.error-card')),
}))()`)

if (screenshotPath) {
  const screenshot = await send('Page.captureScreenshot', { format: 'png' })
  writeFileSync(screenshotPath, Buffer.from(screenshot.data, 'base64'))
}

socket.close()
process.stdout.write(`${JSON.stringify(pageState)}\n`)

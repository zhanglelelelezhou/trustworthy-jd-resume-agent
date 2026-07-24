import { mkdirSync, writeFileSync } from 'node:fs'
import { resolve } from 'node:path'


const debugBase = process.argv[2] ?? 'http://127.0.0.1:9222'
const outputDirectory = resolve(process.argv[3] ?? 'docs/assets')
const pageUrlFragment = process.argv[4] ?? '127.0.0.1:5173'
mkdirSync(outputDirectory, { recursive: true })

async function findDemoPage() {
  const deadline = Date.now() + 10_000
  while (Date.now() < deadline) {
    try {
      const targets = await fetch(`${debugBase}/json/list`).then(response => response.json())
      const page = targets.find(
        target =>
          target.type === 'page'
          && target.url.includes(pageUrlFragment)
          && target.url.includes('/demo'),
      )
      if (page) return page
    } catch {
      // Edge and Vite may still be starting.
    }
    await new Promise(resolveDelay => setTimeout(resolveDelay, 100))
  }
  throw new Error('未找到安全演示页面。')
}

const page = await findDemoPage()
const socket = new WebSocket(page.webSocketDebuggerUrl)
await new Promise((resolveOpen, rejectOpen) => {
  socket.addEventListener('open', resolveOpen, { once: true })
  socket.addEventListener(
    'error',
    () => rejectOpen(new Error('无法连接浏览器调试协议。')),
    { once: true },
  )
})

let sequence = 0
const pending = new Map()
const diagnostics = []

socket.addEventListener('message', event => {
  const message = JSON.parse(event.data)
  if (message.method === 'Runtime.exceptionThrown') {
    diagnostics.push(
      message.params?.exceptionDetails?.exception?.description
      ?? message.params?.exceptionDetails?.text
      ?? 'unknown runtime exception',
    )
  }
  if (message.method === 'Log.entryAdded') {
    diagnostics.push(message.params?.entry?.text ?? 'unknown browser log')
  }
  if (!message.id || !pending.has(message.id)) return
  const { resolve: resolvePending, reject } = pending.get(message.id)
  pending.delete(message.id)
  if (message.error) reject(new Error(message.error.message))
  else resolvePending(message.result)
})

function send(method, params = {}) {
  const id = ++sequence
  return new Promise((resolveSend, rejectSend) => {
    pending.set(id, { resolve: resolveSend, reject: rejectSend })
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
    await new Promise(resolveDelay => setTimeout(resolveDelay, 100))
  }
  const state = await evaluate(`(() => ({
    url: location.href,
    title: document.title,
    text: document.body?.innerText?.slice(0, 300) ?? '',
    html: document.body?.innerHTML?.slice(0, 300) ?? '',
  }))()`)
  throw new Error(
    `等待页面状态超时：${label}；页面状态：${JSON.stringify(state)}；`
    + `浏览器诊断：${JSON.stringify(diagnostics.slice(-5))}`,
  )
}

async function capture(name, expression) {
  await evaluate(expression)
  await new Promise(resolveDelay => setTimeout(resolveDelay, 180))
  const screenshot = await send('Page.captureScreenshot', {
    format: 'png',
    fromSurface: true,
    captureBeyondViewport: false,
  })
  writeFileSync(
    resolve(outputDirectory, name),
    Buffer.from(screenshot.data, 'base64'),
  )
}

try {
  await send('Runtime.enable')
  await send('Page.enable')
  await send('Log.enable')
  await send('Emulation.setDeviceMetricsOverride', {
    width: 1440,
    height: 900,
    deviceScaleFactor: 1,
    mobile: false,
  })
  await send('Page.reload', { ignoreCache: true })
  await waitFor(
    `document.querySelector('[data-demo-safe="true"]')
      && document.body.innerText.includes('不连接后端、不读取凭证、不调用模型')`,
    '安全演示边界',
  )
  await evaluate(`document.fonts?.ready ?? Promise.resolve()`)

  await capture('portfolio-hero.png', `window.scrollTo({ top: 0, behavior: 'instant' })`)
  await capture(
    'portfolio-workflow.png',
    `document.querySelector('#workflow').scrollIntoView({ block: 'start', behavior: 'instant' })`,
  )
  await capture(
    'portfolio-evidence.png',
    `document.querySelector('#evidence').scrollIntoView({ block: 'start', behavior: 'instant' })`,
  )

  const result = await evaluate(`(() => ({
    title: document.title,
    safeDemo: Boolean(document.querySelector('[data-demo-safe="true"]')),
    hasProviderPanel: Boolean(document.querySelector('.provider-setup-panel')),
    hasFormControls: Boolean(document.querySelector('input, textarea, select')),
    bodyMentionsWorkspace: /workspace id/i.test(document.body.innerText),
    bodyMentionsApiKey: /api key/i.test(document.body.innerText),
  }))()`)
  process.stdout.write(`${JSON.stringify(result)}\n`)
} finally {
  socket.close()
}

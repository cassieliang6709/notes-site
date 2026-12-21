// 语音收听：用浏览器自带的 Web Speech API 朗读正文，不需要服务器，也不增加站点体积。
// 逐节模式下只读当前小节，读完自动点「下一节」继续；代码、表格、公式不逐字念，只提示一句。
;(() => {
  if (window.__ttsBound) return
  window.__ttsBound = true
  const synth = window.speechSynthesis
  if (!synth || typeof SpeechSynthesisUtterance === "undefined") return

  const RATE_KEY = "notes.tts.rate"
  const RATES = [0.8, 1, 1.25, 1.5, 2]
  const readRate = () => { try { return Number(localStorage.getItem(RATE_KEY)) || 1 } catch { return 1 } }
  const el = (tag, attrs = {}, text) => {
    const e = document.createElement(tag)
    for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v)
    if (text !== undefined) e.textContent = text
    return e
  }

  // 系统里中文神经网络音色（Edge 的 Xiaoxiao、Chrome 的 Google 普通话）比 macOS 默认的 Tingting 自然，优先选
  let voice = null
  const pickVoice = () => {
    const zh = synth.getVoices().filter((v) => /^zh[-_](CN|Hans)/i.test(v.lang) || v.lang === "zh")
    const score = (v) => (/xiaoxiao|natural|online/i.test(v.name) ? 3 : /google/i.test(v.name) ? 2 : /tingting|婷婷/i.test(v.name) ? 1 : 0)
    voice = zh.sort((a, b) => score(b) - score(a))[0] || null
  }
  pickVoice()
  synth.addEventListener?.("voiceschanged", pickVoice)

  // 把一个块元素变成要念的文字；null 表示跳过
  function speakable(node) {
    if (node.matches(".course-reader-ui, .inline-quiz, .tts-ui, hr")) return null
    if (node.matches("pre, figure[data-rehype-pretty-code-figure]") || node.querySelector(":scope > pre")) return "这里有一段代码，可以看屏幕。"
    if (node.matches("table, .table-container")) return "这里有一张表格。"
    if (node.matches(".katex-display, .math-display") || (node.querySelector(".katex-display") && node.textContent.trim().length < 200 && node.tagName !== "P")) return "这里有一个公式。"
    const c = node.cloneNode(true)
    c.querySelectorAll(".katex").forEach((k) => k.replaceWith("（公式）"))
    c.querySelectorAll("sup, .footnote-ref, button, input").forEach((k) => k.remove())
    const t = c.textContent.replace(/\s+/g, " ").trim()
    return t || null
  }

  // 收集要念的块：列表按条目拆开，callout 按内部段落拆开，方便高亮和跳段
  function collect(root) {
    const out = []
    const visit = (n) => {
      if (n.offsetParent === null && !n.matches("h1")) return // 逐节模式下隐藏的小节
      if (n.matches("ul, ol")) return [...n.children].forEach((li) => { const t = speakable(li); if (t) out.push({ node: li, text: t }) })
      if (n.matches("blockquote, .callout") && n.children.length > 1) return [...n.children].forEach(visit)
      const t = speakable(n)
      // 代码块后面紧跟输出块时，提示只念一次
      if (t && !(out.length && out.at(-1).text === t && t.startsWith("这里有"))) out.push({ node: n, text: t })
    }
    ;[...root.children].forEach(visit)
    return out
  }

  // Chrome 的长句朗读到 ~15 秒会被截断，所以按句子切成小段
  const chunks = (text) => {
    const parts = text.match(/[^。！？；!?;]+[。！？；!?;]?/g) || [text]
    const out = []
    for (const p of parts) {
      if (out.length && (out.at(-1) + p).length < 120) out[out.length - 1] += p
      else out.push(p)
    }
    return out
  }

  let s = null // 播放状态
  let bar = null

  function stop() {
    if (s) { s.alive = false; s.blocks[s.i]?.node.classList.remove("tts-current") }
    synth.cancel()
    s = null
    bar?.remove()
    bar = null
  }

  function speakBlock() {
    if (!s || !s.alive) return
    s.blocks.forEach((b) => b.node.classList.remove("tts-current"))
    if (s.i >= s.blocks.length) return nextLesson()
    const b = s.blocks[s.i]
    b.node.classList.add("tts-current")
    b.node.scrollIntoView({ block: "center", behavior: "smooth" })
    const token = (s.token = {})
    const parts = chunks(b.text)
    let k = 0
    const say = () => {
      if (!s || !s.alive || s.token !== token) return
      if (k >= parts.length) { s.i++; return speakBlock() }
      const u = new SpeechSynthesisUtterance(parts[k++])
      u.lang = "zh-CN"
      if (voice) u.voice = voice
      u.rate = s.rate
      u.onend = say
      u.onerror = (e) => { if (e.error !== "interrupted" && e.error !== "canceled") say() }
      synth.speak(u)
    }
    say()
  }

  // 逐节模式读完一节：点阅读器的「下一节」，等它重新渲染后接着读
  function nextLesson() {
    const next = document.querySelector(".course-footer button:last-child")
    const lessonMode = document.querySelector("article.lesson-mode")
    if (lessonMode && next && !next.disabled) {
      next.click()
      requestAnimationFrame(() => { if (s) { s.blocks = collect(s.root); s.i = 0; speakBlock() } })
    } else {
      stop()
    }
  }

  function jump(delta) {
    if (!s) return
    synth.cancel()
    s.i = Math.max(0, Math.min(s.blocks.length - 1, s.i + delta))
    s.paused = false
    renderBar()
    speakBlock()
  }

  function renderBar() {
    if (!bar || !s) return
    bar.querySelector(".tts-play").textContent = s.paused ? "▶ 继续" : "⏸ 暂停"
  }

  function start(fromNode) {
    const root = document.querySelector("article .markdown-rendered")
    if (!root) return
    stop()
    const blocks = collect(root)
    if (!blocks.length) return
    let i = 0
    if (fromNode) { const j = blocks.findIndex((b) => b.node === fromNode || b.node.contains(fromNode)); if (j >= 0) i = j }
    else {
      // 从当前屏幕上第一个可见的块开始，而不是总从标题读起
      const j = blocks.findIndex((b) => b.node.getBoundingClientRect().bottom > 80)
      if (j >= 0) i = j
    }
    s = { root, blocks, i, rate: readRate(), paused: false, alive: true }

    bar = el("div", { class: "tts-ui", role: "region", "aria-label": "语音收听" })
    const bPrev = el("button", { type: "button", title: "上一段" }, "⏮")
    const bPlay = el("button", { type: "button", class: "tts-play" })
    const bNext = el("button", { type: "button", title: "下一段" }, "⏭")
    const rate = el("select", { "aria-label": "语速" })
    RATES.forEach((r) => rate.append(el("option", { value: String(r) }, `${r}×`)))
    rate.value = String(s.rate)
    const bClose = el("button", { type: "button", title: "停止" }, "✕")
    const hint = el("span", { class: "tts-voice" }, voice ? voice.name : "系统默认音色")
    bar.append(bPrev, bPlay, bNext, rate, hint, bClose)
    document.body.append(bar)

    bPrev.addEventListener("click", () => jump(-1))
    bNext.addEventListener("click", () => jump(1))
    bClose.addEventListener("click", stop)
    bPlay.addEventListener("click", () => {
      if (!s) return
      s.paused = !s.paused
      // Safari 的 pause/resume 不可靠：暂停时直接取消，继续时从本段开头重读
      if (s.paused) synth.cancel()
      else speakBlock()
      renderBar()
    })
    rate.addEventListener("change", () => {
      s.rate = Number(rate.value)
      try { localStorage.setItem(RATE_KEY, rate.value) } catch {}
      if (!s.paused) { synth.cancel(); speakBlock() }
    })
    renderBar()
    speakBlock()
  }

  // 在阅读器工具栏（没有阅读器的短页面就放在正文顶部）放一个「收听」按钮
  function mount() {
    stop()
    const root = document.querySelector("article .markdown-rendered")
    if (!root || root.querySelector(".tts-start")) return
    if (document.body.dataset.slug === "index") return
    const btn = el("button", { type: "button", class: "tts-start course-reader-ui-keep" }, "收听")
    btn.addEventListener("click", () => start())
    const toolbar = root.querySelector(".course-toolbar .course-modes")
    if (toolbar) toolbar.after(btn)
    else { const wrap = el("div", { class: "tts-ui-inline" }); wrap.append(btn); root.prepend(wrap) }
  }

  // 双击某一段：从这里开始读
  document.addEventListener("dblclick", (e) => {
    if (!s) return
    const node = e.target.closest?.("article .markdown-rendered > *, article .markdown-rendered li")
    if (node) { synth.cancel(); start(node) }
  })
  document.addEventListener("nav", mount)
  addEventListener("pagehide", () => synth.cancel())
  mount()
})()

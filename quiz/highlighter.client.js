// 局部高亮：选中正文文字 → 「高亮」；点击已有高亮 → 「取消高亮」。
// 移植自 NudgeCode 的 Highlighter.jsx / highlights.js：
// - 用 CSS Custom Highlight API（::highlight）上色，不改 DOM，所以不会和 Quartz 的 SPA morph 打架；
// - 存的是「选中文字 + 前后各 32 字上下文」（W3C TextQuoteSelector 思路），笔记小改后仍能找回位置；
// - 按页面路径存在 localStorage，只在这个浏览器里。
;(() => {
  if (window.__nudgeHighlightBound) return
  window.__nudgeHighlightBound = true
  const supported = typeof CSS !== "undefined" && "highlights" in CSS && typeof Highlight !== "undefined"
  if (!supported) return

  const NAME = "nudge-highlight"
  const KEY = "notes.highlights"
  const CONTEXT = 32

  const readAll = () => {
    try { return JSON.parse(localStorage.getItem(KEY)) || {} } catch { return {} }
  }
  const writeAll = (data) => {
    try { localStorage.setItem(KEY, JSON.stringify(data)) } catch { /* 存储满或被禁用：高亮只在本次浏览有效 */ }
  }
  const docKey = () => decodeURIComponent(location.pathname).replace(/\/$/, "") || "/"
  const load = () => readAll()[docKey()] || []
  const save = (list) => {
    const all = readAll()
    if (list.length) all[docKey()] = list
    else delete all[docKey()]
    writeAll(all)
  }
  const root = () => document.querySelector("article .markdown-rendered") || document.querySelector("article")

  // ---- 以下三段逻辑与 NudgeCode highlights.js 相同 ----
  function textIndex(r) {
    const nodes = []
    let text = ""
    const walker = document.createTreeWalker(r, NodeFilter.SHOW_TEXT)
    for (let n = walker.nextNode(); n; n = walker.nextNode()) {
      nodes.push({ node: n, start: text.length })
      text += n.data
    }
    return { nodes, text }
  }
  function offsetOf(index, container, offset) {
    if (container.nodeType !== Node.TEXT_NODE) {
      const probe = document.createRange()
      probe.setStart(container, offset)
      const hit = index.nodes.find(({ node }) => probe.comparePoint(node, 0) >= 0)
      return hit ? hit.start : index.text.length
    }
    const hit = index.nodes.find(({ node }) => node === container)
    return hit ? hit.start + offset : -1
  }
  function pointAt(index, pos) {
    for (let i = index.nodes.length - 1; i >= 0; i--) {
      const { node, start } = index.nodes[i]
      if (pos >= start) return { node, offset: Math.min(pos - start, node.data.length) }
    }
    return null
  }
  function quoteFromRange(r, range) {
    if (!r.contains(range.commonAncestorContainer)) return null
    const index = textIndex(r)
    const start = offsetOf(index, range.startContainer, range.startOffset)
    const end = offsetOf(index, range.endContainer, range.endOffset)
    if (start < 0 || end <= start) return null
    const exact = index.text.slice(start, end)
    if (!exact.trim()) return null
    return {
      exact,
      prefix: index.text.slice(Math.max(0, start - CONTEXT), start),
      suffix: index.text.slice(end, end + CONTEXT),
    }
  }
  function overlap(a, b, fromEnd) {
    let n = 0
    while (n < a.length && n < b.length) {
      const x = fromEnd ? a[a.length - 1 - n] : a[n]
      const y = fromEnd ? b[b.length - 1 - n] : b[n]
      if (x !== y) break
      n++
    }
    return n
  }
  function rangeFromQuote(r, quote) {
    const index = textIndex(r)
    let best = -1
    let bestScore = -1
    for (let at = index.text.indexOf(quote.exact); at !== -1; at = index.text.indexOf(quote.exact, at + 1)) {
      const before = index.text.slice(Math.max(0, at - quote.prefix.length), at)
      const after = index.text.slice(at + quote.exact.length, at + quote.exact.length + quote.suffix.length)
      const score = overlap(before, quote.prefix, true) + overlap(after, quote.suffix, false)
      if (score > bestScore) { best = at; bestScore = score }
    }
    if (best === -1) return null
    const a = pointAt(index, best)
    const b = pointAt(index, best + quote.exact.length)
    if (!a || !b) return null
    const range = document.createRange()
    range.setStart(a.node, a.offset)
    range.setEnd(b.node, b.offset)
    return range
  }
  // ---- 以上 ----

  let list = []
  let ranges = new Map() // id -> Range
  let menu = null

  const paint = () => {
    const r = root()
    ranges = new Map()
    if (r) for (const h of list) {
      const range = rangeFromQuote(r, h)
      if (range) ranges.set(h.id, range)
    }
    CSS.highlights.set(NAME, new Highlight(...ranges.values()))
  }
  const closeMenu = () => { menu?.remove(); menu = null }
  const openMenu = (x, y, label, swatch, onClick) => {
    closeMenu()
    menu = document.createElement("div")
    menu.className = "hl-menu"
    menu.setAttribute("role", "toolbar")
    menu.style.left = `${Math.max(80, Math.min(innerWidth - 80, x))}px`
    menu.style.top = `${Math.max(60, Math.min(innerHeight - 8, y))}px`
    const btn = document.createElement("button")
    btn.type = "button"
    btn.innerHTML = (swatch ? '<span class="hl-swatch" aria-hidden="true"></span>' : "") + label
    // mousedown 不抢焦点，否则点按钮时选区先没了
    btn.addEventListener("mousedown", (e) => e.preventDefault())
    btn.addEventListener("click", onClick)
    menu.appendChild(btn)
    document.body.appendChild(menu)
  }
  const update = (next) => { list = next; save(list); paint(); closeMenu() }
  const newId = () => Date.now().toString(36) + Math.random().toString(36).slice(2, 7)
  const caretRange = (x, y) => {
    if (document.caretRangeFromPoint) return document.caretRangeFromPoint(x, y)
    const pos = document.caretPositionFromPoint?.(x, y)
    if (!pos) return null
    const r = document.createRange()
    r.setStart(pos.offsetNode, pos.offset)
    return r
  }

  // 收藏页用：记下高亮所在的 h2（id + 标题）和页面标题，才能跳回那一节
  const context = (r, range) => {
    const h2 = [...r.querySelectorAll(":scope > h2")]
      .filter((h) => h.compareDocumentPosition(range.startContainer) & Node.DOCUMENT_POSITION_FOLLOWING)
      .at(-1)
    return {
      section: h2?.id || "",
      sectionTitle: h2 ? h2.textContent.replace(/^#\s*/, "").trim() : "",
      pageTitle: (document.querySelector(".article-title")?.textContent || document.title).trim(),
    }
  }
  // 网址带 ?hl=<id>（从收藏页跳过来）：等逐节阅读切好小节，再滚到这条高亮
  const focusFromUrl = () => {
    const id = new URLSearchParams(location.search).get("hl")
    if (!id) return
    setTimeout(() => {
      const range = ranges.get(id)
      if (!range) return
      const rect = range.getBoundingClientRect()
      if (!rect.height) return
      // 跳转落点直接定位，不走 CSS 的平滑滚动
      scrollTo({ top: scrollY + rect.top - innerHeight / 3, behavior: "instant" })
    }, 0)
  }

  document.addEventListener("mouseup", (e) => {
    if (e.target.closest?.(".hl-menu")) return
    const r = root()
    if (!r || !r.contains(e.target) || e.target.closest?.("#saved-root")) return closeMenu()
    // 选择题、按钮、代码块里的点击不触发高亮菜单
    if (e.target.closest?.(".inline-quiz, button, select, input")) return closeMenu()
    const sel = getSelection()
    if (sel && !sel.isCollapsed && sel.rangeCount) {
      const range = sel.getRangeAt(0)
      const quote = quoteFromRange(r, range)
      if (!quote) return closeMenu()
      const rect = range.getBoundingClientRect()
      return openMenu(rect.left + rect.width / 2, rect.top, "高亮", true, () => {
        update([...list, { id: newId(), ...quote, ...context(r, range), created: Date.now() }])
        getSelection()?.removeAllRanges()
      })
    }
    const at = caretRange(e.clientX, e.clientY)
    const hit = at && [...ranges.entries()].find(([, rg]) => rg.comparePoint(at.startContainer, at.startOffset) === 0)
    if (hit) return openMenu(e.clientX, e.clientY - 8, "取消高亮", false, () => update(list.filter((h) => h.id !== hit[0])))
    closeMenu()
  })
  addEventListener("scroll", closeMenu, { passive: true })
  // SPA 跳转后正文换了：重新读这一页的高亮并重画；逐节学习切换小节时也会派发 nav-lesson
  document.addEventListener("nav", () => { closeMenu(); list = load(); paint(); focusFromUrl() })
  document.addEventListener("lesson-change", paint)
  list = load()
  paint()
  focusFromUrl()
})()

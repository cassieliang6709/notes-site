// 逐节学习：把正文按 `## ` 切成小节，一次只显示一节（移植自 NudgeCode 的 CourseReader）。
// 只在浏览器端改 DOM（加 data-lesson 标记 + 一个 class），HTML 本身仍是完整全文，搜索引擎和「阅读全文」不受影响。
// Quartz 的 SPA 跳转会用 micromorph 把正文 morph 成新页面，注入的节点和属性会被清掉，所以每次 nav 都重建。
;(() => {
  if (window.__lessonReaderBound) return
  window.__lessonReaderBound = true

  const PREFIX = "notes.reader:"
  const MODE_KEY = "notes.reader.mode"
  const MIN_LESSONS = 3
  const BOOKMARKS = "notes.bookmarks"
  const SAVED_PAGE = "/收藏"

  const read = (k, fallback) => { try { return JSON.parse(localStorage.getItem(k)) ?? fallback } catch { return fallback } }
  const write = (k, v) => { try { localStorage.setItem(k, JSON.stringify(v)); return true } catch { return false } }
  // 与 NudgeCode 相同的 FNV-1a 指纹：小节内容改了，「已读」自动失效
  const fingerprint = (value) => {
    let hash = 2166136261
    for (const ch of value) hash = Math.imul(hash ^ ch.charCodeAt(0), 16777619)
    return (hash >>> 0).toString(36)
  }
  const el = (tag, attrs = {}, text) => {
    const e = document.createElement(tag)
    for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v)
    if (text !== undefined) e.textContent = text
    return e
  }

  let state = null // 当前页面的阅读器状态

  // 收藏本节：[{ page, section, sectionTitle, pageTitle, created }]，收藏页（saved.client.js）读同一个 key
  const page = () => decodeURIComponent(location.pathname).replace(/\/$/, "") || "/"
  const readBookmarks = () => { const v = read(BOOKMARKS, []); return Array.isArray(v) ? v : [] }
  const isMarked = (id) => readBookmarks().some((b) => b.page === page() && b.section === id)

  function teardown(root) {
    root.querySelectorAll(".course-reader-ui").forEach((n) => n.remove())
    root.querySelectorAll("[data-lesson]").forEach((n) => { n.removeAttribute("data-lesson"); n.classList.remove("lesson-current") })
    root.closest("article")?.classList.remove("lesson-mode")
  }

  function build() {
    const root = document.querySelector("article .markdown-rendered")
    state = null
    if (!root) return
    teardown(root)
    const kids = [...root.children]
    const heads = kids.filter((k) => k.tagName === "H2")
    if (heads.length < MIN_LESSONS) return

    // 第一个 h2 之前的内容（标题、前置知识、要点）始终显示，相当于 NudgeCode 的「学习目标」卡片
    const lessons = []
    let cur = null
    for (const k of kids) {
      if (k.tagName === "H2") {
        cur = { id: k.id || `lesson-${lessons.length}`, title: k.textContent.replace(/^#\s*/, "").trim(), nodes: [] }
        lessons.push(cur)
      }
      if (cur) { k.setAttribute("data-lesson", String(lessons.length - 1)); cur.nodes.push(k) }
    }
    lessons.forEach((l) => { l.fp = fingerprint(l.nodes.map((n) => n.textContent).join("")) })

    const key = PREFIX + decodeURIComponent(location.pathname)
    const record = read(key, {})
    const done = record.done && typeof record.done === "object" ? record.done : {}

    // ---- 顶部：模式切换 + 进度 + 小节选择 ----
    const top = el("div", { class: "course-reader-ui course-top" })
    const toolbar = el("div", { class: "course-toolbar" })
    const modes = el("div", { class: "course-modes", role: "group", "aria-label": "阅读方式" })
    const bLesson = el("button", { type: "button" }, "逐节学习")
    const bFull = el("button", { type: "button" }, "阅读全文")
    modes.append(bLesson, bFull)
    const count = el("span")
    const savedLink = el("a", { class: "course-saved-link", href: SAVED_PAGE }, "我的收藏")
    const right = el("span", { class: "course-toolbar-right" })
    right.append(count, savedLink)
    toolbar.append(modes, right)
    const progress = el("progress", { class: "course-progress", "aria-label": "阅读进度，不代表掌握程度" })
    const select = el("select", { class: "course-select", "aria-label": "选择小节" })
    const eyebrowRow = el("div", { class: "course-eyebrow-row" })
    const eyebrow = el("p", { class: "course-eyebrow" })
    const bMark = el("button", { type: "button", class: "course-bookmark" })
    eyebrowRow.append(eyebrow, bMark)
    top.append(toolbar, progress, select, eyebrowRow)
    heads[0].before(top)

    // ---- 底部：上一节 / 标记读完 / 下一节 ----
    const footer = el("div", { class: "course-reader-ui course-footer" })
    const bPrev = el("button", { type: "button" }, "上一节")
    const bDone = el("button", { type: "button" })
    const bNext = el("button", { type: "button" }, "下一节")
    footer.append(bPrev, bDone, bNext)
    const note = el("p", { class: "course-reader-ui course-note" }, "阅读进度和高亮保存在此浏览器。")
    lessons[lessons.length - 1].nodes.at(-1).after(footer, note)

    const article = root.closest("article")
    const s = {
      root, lessons, key, done, top, footer,
      index: Math.max(0, lessons.findIndex((l) => l.id === record.current)),
      mode: read(MODE_KEY, "lesson"),
    }
    state = s

    const render = () => {
      const lesson = s.lessons[s.index]
      const lessonMode = s.mode === "lesson"
      article.classList.toggle("lesson-mode", lessonMode)
      s.lessons.forEach((l, i) => l.nodes.forEach((n) => n.classList.toggle("lesson-current", i === s.index)))
      bLesson.setAttribute("aria-pressed", String(lessonMode))
      bFull.setAttribute("aria-pressed", String(!lessonMode))
      const completed = s.lessons.filter((l) => s.done[l.id] === l.fp).length
      count.textContent = `已读 ${completed} / ${s.lessons.length} 节`
      progress.max = s.lessons.length
      progress.value = completed
      select.replaceChildren(...s.lessons.map((l, i) =>
        el("option", { value: String(i) }, `${s.done[l.id] === l.fp ? "✓ " : ""}${/^\d+[.、．]/.test(l.title) ? "" : `${i + 1}. `}${l.title}`)))
      select.value = String(s.index)
      select.hidden = !lessonMode
      eyebrowRow.hidden = !lessonMode
      eyebrow.textContent = `第 ${s.index + 1} 节 / 共 ${s.lessons.length} 节`
      const marked = isMarked(lesson.id)
      bMark.setAttribute("aria-pressed", String(marked))
      bMark.textContent = marked ? "★ 已收藏" : "☆ 收藏本节"
      footer.hidden = !lessonMode
      const isDone = s.done[lesson.id] === lesson.fp
      bDone.setAttribute("aria-pressed", String(isDone))
      bDone.textContent = isDone ? "✓ 已读完（可撤销）" : "标记本节读完"
      bPrev.disabled = s.index === 0
      bNext.disabled = s.index === s.lessons.length - 1
      document.dispatchEvent(new CustomEvent("lesson-change"))
    }
    const persist = () => write(s.key, { current: s.lessons[s.index].id, done: s.done })
    s.go = (i, scroll = true) => {
      if (i < 0 || i >= s.lessons.length) return
      s.index = i
      persist()
      render()
      if (scroll && s.mode === "lesson") s.top.scrollIntoView({ block: "start" })
    }

    bLesson.addEventListener("click", () => { s.mode = "lesson"; write(MODE_KEY, s.mode); render() })
    bFull.addEventListener("click", () => { s.mode = "full"; write(MODE_KEY, s.mode); render() })
    select.addEventListener("change", () => s.go(Number(select.value)))
    bPrev.addEventListener("click", () => s.go(s.index - 1))
    bNext.addEventListener("click", () => s.go(s.index + 1))
    bMark.addEventListener("click", () => {
      const l = s.lessons[s.index]
      const rest = readBookmarks().filter((b) => !(b.page === page() && b.section === l.id))
      if (!isMarked(l.id)) {
        rest.unshift({
          page: page(), section: l.id, sectionTitle: l.title, created: Date.now(),
          pageTitle: (document.querySelector(".article-title")?.textContent || document.title).trim(),
        })
      }
      write(BOOKMARKS, rest)
      render()
    })
    bDone.addEventListener("click", () => {
      const l = s.lessons[s.index]
      s.done = { ...s.done, [l.id]: s.done[l.id] === l.fp ? null : l.fp }
      persist()
      render()
    })

    render()
    // Quartz 在 nav 之前就按全文布局滚到了锚点，切节后位置已经不对，要重新滚（收藏页跳过来时也走这里）
    if (location.hash) {
      const id = decodeURIComponent(location.hash.slice(1))
      if (reveal(id)) document.getElementById(id)?.scrollIntoView({ block: "start", behavior: "instant" })
    }
  }

  // 锚点（右栏目录、页内链接、搜索结果）指向隐藏小节时，先切到那一节，再交给浏览器滚动
  function reveal(id) {
    if (!state || !id) return false
    const target = document.getElementById(id)
    if (!target || !state.root.contains(target)) return false
    const holder = target.closest("[data-lesson]")
    if (!holder) return false
    const i = Number(holder.getAttribute("data-lesson"))
    if (i !== state.index) state.go(i, false)
    return true
  }
  document.addEventListener("click", (e) => {
    const a = e.target.closest?.('a[href^="#"]')
    if (!a || !state || state.mode !== "lesson") return
    let id = ""
    try { id = decodeURIComponent(a.getAttribute("href").slice(1)) } catch { return }
    if (reveal(id)) requestAnimationFrame(() => document.getElementById(id)?.scrollIntoView({ block: "start" }))
  }, true)
  addEventListener("hashchange", () => { try { reveal(decodeURIComponent(location.hash.slice(1))) } catch {} })
  document.addEventListener("nav", build)
  build()
})()

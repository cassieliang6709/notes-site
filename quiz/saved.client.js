// 收藏页（content/收藏.md 里的 <div id="saved-root">）：列出「收藏本节」和高亮，点击跳回原位，可删除。
// 数据都在 localStorage：notes.bookmarks 由 reader.client.js 写，notes.highlights 由 highlighter.client.js 写。
;(() => {
  if (window.__savedPageBound) return
  window.__savedPageBound = true

  const BOOKMARKS = "notes.bookmarks"
  const HIGHLIGHTS = "notes.highlights"

  const read = (k, fallback) => { try { return JSON.parse(localStorage.getItem(k)) ?? fallback } catch { return fallback } }
  const write = (k, v) => { try { localStorage.setItem(k, JSON.stringify(v)) } catch {} }
  const el = (tag, attrs = {}, text) => {
    const e = document.createElement(tag)
    for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v)
    if (text !== undefined) e.textContent = text
    return e
  }
  // 存的是解码后的路径（/03-算法/二分查找），拼回链接时要重新编码
  const href = (page, query, hash) =>
    encodeURI(page) + (query ? `?hl=${encodeURIComponent(query)}` : "") + (hash ? `#${encodeURIComponent(hash)}` : "")
  const fallbackTitle = (page) => page.split("/").pop().replace(/-/g, " ") || "首页"
  const date = (t) => (t ? new Date(t).toLocaleDateString("zh-CN", { month: "numeric", day: "numeric" }) : "")

  function item(link, main, meta, onDelete) {
    const li = el("li", { class: "saved-item" })
    const a = el("a", { class: "saved-link", href: link })
    a.append(main)
    if (meta) a.append(el("span", { class: "saved-meta" }, meta))
    const del = el("button", { type: "button", class: "saved-delete", "aria-label": "删除" }, "删除")
    del.addEventListener("click", onDelete)
    li.append(a, del)
    return li
  }

  function section(title, items, empty) {
    const box = el("section", { class: "saved-section" })
    box.append(el("h2", {}, `${title}（${items.length}）`))
    if (!items.length) box.append(el("p", { class: "saved-empty" }, empty))
    else { const ul = el("ul", { class: "saved-list" }); ul.append(...items); box.append(ul) }
    return box
  }

  function render() {
    const root = document.getElementById("saved-root")
    if (!root) return

    const bookmarks = read(BOOKMARKS, [])
    const marks = (Array.isArray(bookmarks) ? bookmarks : [])
      .slice()
      .sort((a, b) => (b.created || 0) - (a.created || 0))
      .map((b) => item(
        href(b.page, null, b.section),
        el("span", { class: "saved-title" }, b.sectionTitle || b.section),
        [b.pageTitle || fallbackTitle(b.page), date(b.created)].filter(Boolean).join(" · "),
        () => {
          write(BOOKMARKS, read(BOOKMARKS, []).filter((x) => !(x.page === b.page && x.section === b.section)))
          render()
        },
      ))

    const all = read(HIGHLIGHTS, {})
    const hls = Object.entries(all && typeof all === "object" ? all : {})
      .flatMap(([page, list]) => (Array.isArray(list) ? list : []).map((h) => ({ ...h, page })))
      .sort((a, b) => (b.created || 0) - (a.created || 0))
      .map((h) => item(
        // 旧高亮没有小节信息：只打开页面开头
        h.section ? href(h.page, h.id, h.section) : href(h.page),
        el("span", { class: "saved-quote" }, h.exact),
        [h.pageTitle || fallbackTitle(h.page), h.sectionTitle, date(h.created)].filter(Boolean).join(" · "),
        () => {
          const data = read(HIGHLIGHTS, {})
          const rest = (data[h.page] || []).filter((x) => x.id !== h.id)
          if (rest.length) data[h.page] = rest
          else delete data[h.page]
          write(HIGHLIGHTS, data)
          render()
        },
      ))

    root.replaceChildren(
      section("收藏的小节", marks, "还没有收藏。逐节学习时点「☆ 收藏本节」。"),
      section("高亮", hls, "还没有高亮。在正文里选中文字，点「高亮」。"),
      el("p", { class: "saved-note" }, "收藏和高亮保存在此浏览器，换设备或清除网站数据后不会保留。"),
    )
  }

  document.addEventListener("nav", render)
  render()
})()

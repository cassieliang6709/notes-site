// 正文里的 SVG 原理图按 720px 画。手机上它会缩到栏宽，图里的小字看不清：
// 点一下缩小了的图，就在全屏层里按原尺寸打开，可以左右滑动、双指缩放。
;(() => {
  if (window.__diagramZoomBound) return
  window.__diagramZoomBound = true

  let layer = null
  let bodyOverflow = ""

  function close() {
    if (!layer) return
    layer.remove()
    layer = null
    document.body.style.overflow = bodyOverflow
    document.removeEventListener("keydown", onKey)
  }
  function onKey(e) {
    if (e.key === "Escape") close()
  }

  function open(img) {
    layer = document.createElement("div")
    layer.className = "diagram-zoom"
    layer.setAttribute("role", "dialog")
    layer.setAttribute("aria-modal", "true")
    layer.setAttribute("aria-label", img.alt)
    const btn = document.createElement("button")
    btn.type = "button"
    btn.className = "diagram-zoom-close"
    btn.setAttribute("aria-label", "关闭")
    btn.textContent = "×"
    const scroll = document.createElement("div")
    scroll.className = "diagram-zoom-scroll"
    const big = document.createElement("img")
    big.src = img.currentSrc || img.src
    big.alt = img.alt
    big.addEventListener("click", (e) => e.stopPropagation())
    scroll.append(big)
    layer.append(btn, scroll)
    layer.addEventListener("click", close)
    bodyOverflow = document.body.style.overflow
    document.body.style.overflow = "hidden"
    document.body.append(layer)
    document.addEventListener("keydown", onKey)
    btn.focus()
  }

  document.addEventListener("click", (e) => {
    const img = e.target.closest?.("article img[src$='.svg']")
    if (!img || layer || img.clientWidth >= img.naturalWidth) return
    open(img)
  })
  // 单页跳转到别的笔记时，把还开着的放大层关掉
  document.addEventListener("nav", close)
})()

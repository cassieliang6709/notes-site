// 左栏 explorer 插件加载时对当前项调用 scrollIntoView，浏览器会连带把整个窗口往下滚，
// 一打开文章，标题就被顶出屏幕。这里改成只滚左栏自己的滚动容器，窗口不动。
;(() => {
  if (window.__explorerScrollPatched) return
  window.__explorerScrollPatched = true

  const original = Element.prototype.scrollIntoView
  const scrollable = (node) =>
    node.scrollHeight > node.clientHeight && /(auto|scroll)/.test(getComputedStyle(node).overflowY)

  Element.prototype.scrollIntoView = function (arg) {
    if (!this.closest?.(".explorer")) return original.call(this, arg)
    let box = this.parentElement
    while (box && box !== document.body && !scrollable(box)) box = box.parentElement
    if (!box || box === document.body) return
    const item = this.getBoundingClientRect()
    const frame = box.getBoundingClientRect()
    if (item.top < frame.top || item.bottom > frame.bottom) box.scrollTop += item.top - frame.top - frame.height / 3
  }
})()

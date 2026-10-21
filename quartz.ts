import { componentRegistry } from "./quartz/components/registry"
import { loadQuartzConfig, loadQuartzLayout } from "./quartz/plugins/loader/config-loader"
import { InlineQuiz } from "./quiz/quiz"

// 侧边栏顺序按学习路径排，而不是按标题字母序；这两个函数会被 toString() 后送到浏览器执行，必须自包含
// 组件选项要通过 registry 覆盖：.quartz/plugins 里导出的 Explorer 是直通导出，调用它不会影响 layout 里的实例
const explorerOverrides = {
  // 不能在函数里定义具名的内部函数：esbuild 会插入 __name()，而浏览器端没有这个 helper
  sortFn: (a: any, b: any) => {
    const order = ["自学路线", "课程笔记", "python-基础", "ai-infra-前置知识",
      "00-ai-方向总览", "cs336", "概念速记", "vllm", "生产级-rag", "minimind", "动手学深度学习", "llm-训练全链路"]
    const sa = (a.slugSegment || "").toLowerCase()
    const sb = (b.slugSegment || "").toLowerCase()
    let ra = order.findIndex((p) => sa.startsWith(p))
    let rb = order.findIndex((p) => sb.startsWith(p))
    if (ra < 0) ra = order.length
    if (rb < 0) rb = order.length
    if (ra !== rb) return ra - rb
    return sa.localeCompare(sb, undefined, { numeric: true, sensitivity: "base" })
  },
  mapFn: (node: any) => {
    // 文件夹名里的排序编号（"01 CS 基础"）只用于排序，不显示
    if (node.isFolder) node.displayName = node.displayName.replace(/^\d+\s*(·\s*)?/, "")
  },
}
// 键是 quartz.config.yaml 里的 source 原样（npm 源不会被截成短名）
componentRegistry.setOptionOverrides("@quartz-community/explorer", explorerOverrides as any)

const config = await loadQuartzConfig()
// 本地插件：```quiz 代码块 → 可作答的单选 / 多选题。remark 阶段就替换掉，赶在语法高亮（rehype）之前
config.plugins.transformers.push(InlineQuiz() as any)
export default config
export const layout = await loadQuartzLayout()

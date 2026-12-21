// 行内单选 / 多选题：把 ```quiz 代码块渲染成可作答的题目卡片（交互方式参考 NudgeCode 的 InlineExercise）。
//
// 写法（Obsidian 里显示为普通代码块，网站上变成题目）：
//   ```quiz
//   多选：哪些操作会触发 GPU 同步？      ← 「单选：」/「多选：」前缀可省，省略时按正确项个数判断
//   - [x] tensor.item()
//   - [ ] torch.add
//   > 解析：item() 要把结果拷回 CPU……  ← 以 > 开头的行是解析，可多行
//   ```
import { readFileSync } from "fs"
import { join } from "path"
import { visit } from "unist-util-visit"

type H = { type: "element"; tagName: string; properties: Record<string, unknown>; children: any[] }
const el = (tagName: string, properties: Record<string, unknown>, children: any[]): H => ({
  type: "element",
  tagName,
  properties,
  children,
})
const text = (value: string) => ({ type: "text", value })

// 选项和解析里只支持 `code` 和 **加粗**：题目要短，够用就行，也避免再跑一遍 markdown 管线
function inline(src: string): any[] {
  const out: any[] = []
  const re = /`([^`]+)`|\*\*([^*]+)\*\*/g
  let last = 0
  for (let m; (m = re.exec(src)); ) {
    if (m.index > last) out.push(text(src.slice(last, m.index)))
    out.push(m[1] !== undefined ? el("code", {}, [text(m[1])]) : el("strong", {}, [text(m[2])]))
    last = re.lastIndex
  }
  if (last < src.length) out.push(text(src.slice(last)))
  return out
}

export function parseQuiz(src: string) {
  let prompt = ""
  let forced: "single" | "multi" | null = null
  const options: { text: string; correct: boolean }[] = []
  const explain: string[] = []
  for (const raw of src.split("\n")) {
    const line = raw.trim()
    if (!line) continue
    const opt = line.match(/^- \[([ xX])\]\s*(.*)$/)
    if (opt) options.push({ text: opt[2], correct: opt[1] !== " " })
    else if (line.startsWith(">")) explain.push(line.replace(/^>\s?/, "").replace(/^解析[:：]\s*/, ""))
    else {
      const m = line.match(/^(单选|多选)[:：]\s*(.*)$/)
      if (m) {
        forced = m[1] === "多选" ? "multi" : "single"
        prompt += m[2]
      } else prompt += (prompt ? " " : "") + line
    }
  }
  const nCorrect = options.filter((o) => o.correct).length
  const type = forced ?? (nCorrect > 1 ? "multi" : "single")
  return { prompt, options, explain, type, valid: options.length >= 2 && nCorrect >= 1 }
}

let counter = 0
function render(src: string): H {
  const q = parseQuiz(src)
  if (!q.valid) {
    return el("pre", {}, [el("code", {}, [text("⚠️ quiz 格式错误：至少两个选项、至少一个 [x]\n" + src)])])
  }
  const name = `quiz-${counter++}`
  const answer = q.options.flatMap((o, i) => (o.correct ? [i] : [])).join(",")
  return el("section", { className: ["inline-quiz"], dataType: q.type, dataAnswer: answer }, [
    el("div", { className: ["inline-quiz-top"] }, [
      el("span", { className: ["inline-quiz-title"] }, [text("停一下，检查理解")]),
      el("span", { className: ["inline-quiz-kind"] }, [text(q.type === "multi" ? "多选" : "单选")]),
    ]),
    el("p", { className: ["inline-quiz-prompt"] }, inline(q.prompt)),
    el(
      "div",
      { className: ["inline-quiz-options"] },
      q.options.map((o, i) =>
        el("label", { className: ["inline-quiz-option"], dataIndex: String(i) }, [
          el("input", { type: q.type === "multi" ? "checkbox" : "radio", name, value: String(i) }, []),
          el("span", {}, inline(o.text)),
        ]),
      ),
    ),
    el("div", { className: ["inline-quiz-feedback"], hidden: true, role: "status" }, [
      el("strong", { className: ["inline-quiz-verdict"] }, []),
      ...q.explain.map((p) => el("p", {}, inline(p))),
    ]),
    el("div", { className: ["inline-quiz-actions"] }, [
      el("button", { type: "button", className: ["inline-quiz-check"], disabled: true }, [text("检查答案")]),
    ]),
  ])
}

function remarkQuiz() {
  return (tree: any) => {
    visit(tree, "code", (node: any, index: number | undefined, parent: any) => {
      if (node.lang !== "quiz" || !parent || index === undefined) return
      const hast = render(node.value)
      parent.children[index] = { type: "quizBlock", data: { hName: hast.tagName, hProperties: hast.properties, hChildren: hast.children } }
    })
  }
}

// quartz.ts 会被打包进 .quartz-cache，import.meta.url 不指向源码目录；quartz 总是在项目根目录运行
const here = join(process.cwd(), "quiz")

export const InlineQuiz = () => ({
  name: "InlineQuiz",
  markdownPlugins() {
    return [remarkQuiz]
  },
  externalResources() {
    return {
      css: [
        { content: readFileSync(join(here, "quiz.css"), "utf-8"), inline: true },
        { content: readFileSync(join(here, "site.css"), "utf-8"), inline: true },
        { content: readFileSync(join(here, "saved.css"), "utf-8"), inline: true },
      ],
      js: [
        // 默认浅色：没手动选过主题时不跟随系统深色，放在 <head> 里执行，首帧不闪黑
        {
          script: `if (!localStorage.getItem("theme")) document.documentElement.setAttribute("saved-theme", "light")`,
          contentType: "inline" as const,
          loadTime: "beforeDOMReady" as const,
        },
        ...["explorer-scroll.client.js", "quiz.client.js", "highlighter.client.js", "reader.client.js", "tts.client.js", "saved.client.js", "zoom.client.js"].map((f) => ({
          script: readFileSync(join(here, f), "utf-8"),
          contentType: "inline" as const,
          loadTime: "afterDOMReady" as const,
        })),
      ],
    }
  },
})

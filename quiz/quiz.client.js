// 事件委托挂在 document 上：Quartz 的 SPA 跳转会替换正文，但 document 不变，所以只绑定一次
;(() => {
  if (window.__inlineQuizBound) return
  window.__inlineQuizBound = true

  const selected = (quiz) =>
    [...quiz.querySelectorAll("input:checked")].map((i) => Number(i.value))

  // SPA 跳转时 micromorph 会复用结构相同的 DOM 节点：input.checked 这种 property 会从上一页带过来，
  // 而按钮的 disabled 属性被重置，导致"选中了却点不了检查"。每次 nav 都把题目恢复到初始状态
  const reset = (quiz) => {
    quiz.classList.remove("is-checked")
    quiz.querySelectorAll("input").forEach((i) => ((i.checked = false), (i.disabled = false)))
    quiz.querySelectorAll(".inline-quiz-option").forEach((o) => o.classList.remove("is-answer", "is-wrong"))
    const fb = quiz.querySelector(".inline-quiz-feedback")
    fb.hidden = true
    fb.classList.remove("is-correct", "is-incorrect")
    const btn = quiz.querySelector(".inline-quiz-check")
    btn.textContent = "检查答案"
    btn.disabled = true
  }
  document.addEventListener("nav", () => document.querySelectorAll(".inline-quiz").forEach(reset))

  document.addEventListener("change", (e) => {
    const quiz = e.target.closest?.(".inline-quiz")
    if (!quiz) return
    quiz.querySelector(".inline-quiz-check").disabled = selected(quiz).length === 0
  })

  document.addEventListener("click", (e) => {
    const btn = e.target.closest?.(".inline-quiz-check")
    if (!btn) return
    const quiz = btn.closest(".inline-quiz")
    const fb = quiz.querySelector(".inline-quiz-feedback")
    const opts = [...quiz.querySelectorAll(".inline-quiz-option")]

    if (quiz.classList.contains("is-checked")) {
      reset(quiz) // 重新作答
      return
    }

    const answer = quiz.dataset.answer.split(",").map(Number)
    const pick = selected(quiz)
    const missing = answer.filter((i) => !pick.includes(i))
    const wrong = pick.filter((i) => !answer.includes(i))
    const ok = !missing.length && !wrong.length

    opts.forEach((o, i) => {
      if (answer.includes(i)) o.classList.add("is-answer")
      else if (pick.includes(i)) o.classList.add("is-wrong")
    })
    quiz.querySelectorAll("input").forEach((i) => (i.disabled = true))
    quiz.classList.add("is-checked")

    const verdict = fb.querySelector(".inline-quiz-verdict")
    verdict.textContent = ok
      ? "答对了"
      : quiz.dataset.type === "multi" && !wrong.length
        ? `还漏了 ${missing.length} 个正确选项`
        : "再想想：绿色的是正确选项"
    fb.classList.add(ok ? "is-correct" : "is-incorrect")
    fb.hidden = false
    btn.textContent = "重新作答"
  })
})()

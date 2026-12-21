"""生成首页：所有页面按学习路径竖着列出来（像 Notion 侧边栏），每篇一行 + frontmatter 里的 description。"""
import os, re, sys

CONTENT = sys.argv[1]
# 与 quartz.ts 里侧边栏 sortFn 的顺序保持一致
ORDER = ["自学路线", "课程笔记", "Python 基础", "AI Infra 前置知识",
         "00 AI 方向总览", "CS336", "概念速记", "vLLM", "生产级 RAG", "MiniMind", "动手学深度学习", "LLM 训练全链路"]
SECTIONS = [("01 CS 基础", "CS 基础"), ("03 AI & LLM", "AI & LLM")]
if os.environ.get("KB"):  # 第三轮按知识组织：每个顶层目录是一节（跳过静态图目录 assets）
    SECTIONS = [(d, re.sub(r"^\d+\s*", "", d)) for d in sorted(os.listdir(CONTENT)) if os.path.isdir(os.path.join(CONTENT, d)) and d != "assets"]


def rank(name):
    for i, p in enumerate(ORDER):
        if name.lower().startswith(p.lower()):
            return i
    return len(ORDER)


def natural(s):
    return [int(x) if x.isdigit() else x.lower() for x in re.split(r"(\d+)", s)]


def meta(path):
    t = open(path, encoding="utf-8").read()
    fm = t[4:t.index("\n---", 4)] if t.startswith("---\n") else ""
    get = lambda k: (re.search(rf"(?m)^{k}:\s*(.+)$", fm) or [None, ""])[1].strip().strip("\"'")
    return get("title") or os.path.basename(path)[:-3], get("description")


def line(rel, depth):
    title, desc = meta(os.path.join(CONTENT, rel))
    link = f"[[{rel[:-3]}|{title}]]"
    return "  " * depth + f"- {link}" + (f" — {desc}" if desc else "")


def walk(rel_dir, depth, out):
    entries = sorted(os.listdir(os.path.join(CONTENT, rel_dir)), key=lambda n: (rank(n), natural(n)))
    for n in entries:
        rel = os.path.join(rel_dir, n)
        if os.path.isdir(os.path.join(CONTENT, rel)):
            label = re.sub(r"^\d+\s*", "", n)
            out.append("  " * depth + f"- **{label}**")
            walk(rel, depth + 1, out)
        elif n.endswith(".md"):
            out.append(line(rel, depth))


out = ["---", "title: CS 与 LLM 学习知识库", "---", "",
       "面向计算机与 AI Infra 学习者的公开中文知识库：从 CS 基础课程，到大语言模型的训练与推理系统。每篇配有可运行代码、静态原理图与交互选择题。算法刷题与双语实战教程见 [NudgeCode](https://nudgecode.liangyue.site)，个人主页与博客见 [liangyue.site](https://liangyue.site)。", "",
       ("**从哪里开始**：先看 [[00 · 学习路线|学习路线]]，它把每门课对应到下面的笔记。每个概念只在一篇里讲透，其他地方用链接指过去。收藏的小节和高亮见 [[收藏|我的收藏]]。" if os.environ.get("KB") else "**从哪里开始**：刚学编程 → Python 基础、CS50；想系统学 CS → CS 自学路线；想读 AI 框架源码 → AI Infra 前置知识；想了解大模型 → AI 方向总览、CS336。"), ""]
for d, name in SECTIONS:
    if os.path.isdir(os.path.join(CONTENT, d)):
        out += [f"## {name}", ""]
        walk(d, 0, out)
        out.append("")
open(os.path.join(CONTENT, "index.md"), "w", encoding="utf-8").write("\n".join(out))
print(f"🗂  首页目录：{sum(1 for l in out if l.lstrip().startswith('- [['))} 篇")

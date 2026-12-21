#!/bin/bash
# 第三轮：kb/ 是唯一来源（按知识组织的 44 篇）。整个 kb/0*/ 发布，SITEMAP/STYLE3 不发布。
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
CONTENT="$ROOT/content"
find "$CONTENT" -mindepth 1 -delete 2>/dev/null || true
mkdir -p "$CONTENT"
for d in "$ROOT"/kb/0*; do cp -R "$d" "$CONTENT/"; done
if [ -d "$ROOT/kb/assets" ]; then cp -R "$ROOT/kb/assets" "$CONTENT/assets"; fi
# 笔记里用短名 [[推理系统]]，文件名是「11 · 推理系统」：改写成文件名，Quartz 才能直接解析
/usr/bin/python3 - "$CONTENT" <<'PY'
import os, re, sys
c = sys.argv[1]; m = {}
for r, _, fs in os.walk(c):
    for f in fs:
        if f.endswith(".md"):
            m[re.sub(r"^\d+ · ", "", f[:-3])] = f[:-3]
# 没写显示文字的链接补上短名，否则页面上会显示「11 · 推理系统」这样的编号
pat = re.compile(r"\[\[([^\]\|#\\]+)(#[^\]\|\\]*)?(\\?\|[^\]]*)?\]\]")
def fix(x, sep="|"):
    k = x.group(1).strip()
    if k not in m: return x.group(0)
    return "[[" + m[k] + (x.group(2) or "") + (x.group(3) or sep + k) + "]]"
for r, _, fs in os.walk(c):
    for f in fs:
        if f.endswith(".md"):
            p = os.path.join(r, f); t = open(p, encoding="utf-8").read()
            # 表格行里的竖线要转义成 \\|，否则会把表格切断
            n = "\n".join(pat.sub(lambda x: fix(x, "\\|" if l.lstrip().startswith("|") else "|"), l) for l in t.split("\n"))
            # Quartz 已经用 frontmatter 的 title 渲染页面标题，正文里同名的 H1 会重复，删掉
            fm = re.match(r"---\n(.*?)\n---\n", n, re.S)
            tm = fm and re.search(r"^title:\s*(.+?)\s*$", fm.group(1), re.M)
            if tm:
                body = n[fm.end():]
                h1 = re.search(r"^# (.+?)\s*$\n?", body, re.M)
                if h1 and h1.group(1) == tm.group(1).strip("\"'"):
                    n = n[:fm.end()] + body[:h1.start()] + body[h1.end():].lstrip("\n")
            if n != t: open(p, "w", encoding="utf-8").write(n)
PY
echo "✅ 同步完成：$(find "$CONTENT" -name '*.md' | wc -l | tr -d ' ') 篇"
# 收藏页：内容由 quiz/saved.client.js 从 localStorage 渲染，不是知识内容，所以不放进 kb/
cat > "$CONTENT/收藏.md" <<'MD'
---
title: 我的收藏
description: 收藏的小节和高亮，保存在此浏览器
---

<div id="saved-root"></div>
MD
/usr/bin/python3 "$ROOT/unlink_private.py" "$CONTENT"
KB=1 /usr/bin/python3 "$ROOT/gen_index.py" "$CONTENT"

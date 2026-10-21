"""把指向未公开笔记的 [[wikilink]] 换成纯文本。

Quartz 对找不到目标的 wikilink 仍会生成可点的链接（点开 404），
而且链接文字会暴露私人笔记的标题结构，所以在同步后统一降级。
"""
import os
import re
import sys

content = sys.argv[1]
published_paths, published_names = set(), set()
for r, _, fs in os.walk(content):
    for f in fs:
        if f.endswith(".md"):
            rel = os.path.relpath(os.path.join(r, f), content)[:-3]
            published_paths.add(rel)
            published_names.add(os.path.basename(rel))
            # alias 也算可解析的目标（如 CS336 A1 书面题）
            head = open(os.path.join(r, f), encoding="utf-8").read(2000)
            m = re.search(r"(?ms)^aliases:\s*\n((?:\s+-.*\n)+)", head)
            if m:
                published_names.update(x.strip()[1:].strip() for x in m.group(1).splitlines())

# 非嵌入的 wikilink；表格里的竖线写成 \|
LINK = re.compile(r"(?<!!)\[\[([^\]\|#\\]*)(#[^\]\|\\]*)?(?:\\?\|([^\]]*))?\]\]")


def resolves(target):
    target = target.strip()
    if not target:  # [[#标题]] 是页内链接
        return True
    if "/" in target:
        return target in published_paths
    return target in published_names


def repl(m):
    target, anchor, alias = m.group(1), m.group(2), m.group(3)
    if resolves(target):
        return m.group(0)
    return alias if alias else (target.split("/")[-1] or (anchor or "")[1:])


changed = 0
for r, _, fs in os.walk(content):
    for f in fs:
        if not f.endswith(".md"):
            continue
        p = os.path.join(r, f)
        out, in_code = [], False
        lines = open(p, encoding="utf-8").read().split("\n")
        for line in lines:
            if line.lstrip().startswith("```"):
                in_code = not in_code
            out.append(line if in_code else LINK.sub(repl, line))
        new = "\n".join(out)
        if new != "\n".join(lines):
            open(p, "w", encoding="utf-8").write(new)
            changed += 1
print(f"🔗 降级未公开链接：{changed} 个文件")

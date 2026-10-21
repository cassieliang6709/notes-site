#!/bin/bash
# 按 publish.txt 白名单把 rewrite/ 里的公开版笔记同步到 content/。
# content/ 每次全量重建，这样从白名单删掉的笔记也会从网站消失。
set -euo pipefail

# 源目录：rewrite/ 是公开版笔记的唯一来源（已改写成面向新生）；不再直接读 vault
SRC="${SRC:-$(cd "$(dirname "$0")" && pwd)/rewrite}"
ROOT="$(cd "$(dirname "$0")" && pwd)"
CONTENT="$ROOT/content"

# index.md 由 gen_index.py 在最后重新生成
find "$CONTENT" -mindepth 1 ! -name index.md -delete 2>/dev/null || true
mkdir -p "$CONTENT"

while IFS= read -r line; do
  [[ -z "$line" || "$line" == \#* ]] && continue
  src="$SRC/$line"
  if [[ ! -e "$src" ]]; then
    echo "⚠️  不存在，跳过：$line" >&2
    continue
  fi
  mkdir -p "$CONTENT/$(dirname "$line")"
  # rsync 只拷 .md 和图片，避免把 AGENTS.md 之外的杂项（.DS_Store 等）带上去
  rsync -a --include='*/' --include='*.md' --include='*.png' --include='*.jpg' \
        --include='*.jpeg' --include='*.svg' --include='*.gif' --exclude='*' \
        "$src" "$CONTENT/$(dirname "$line")/"
done < "$ROOT/publish.txt"

# 网站上改名：A1 书面题 → 作业笔记；旧名作为 alias，vault 里的旧 wikilink 照样能跳过来
A1_DIR="$CONTENT/05 Learning/03 AI & LLM/CS336"
if [[ -f "$A1_DIR/CS336 A1 书面题.md" ]]; then
  /usr/bin/python3 - "$A1_DIR/CS336 A1 书面题.md" "$A1_DIR/CS336 A1 作业笔记.md" <<'PY'
import re, sys
src, dst = sys.argv[1], sys.argv[2]
t = open(src, encoding="utf-8").read()
t = t.replace("CS336 A1 书面题", "CS336 A1 作业笔记")
if t.startswith("---\n"):
    end = t.index("\n---", 4)
    fm, body = t[4:end], t[end:]
    fm = re.sub(r"(?m)^title:.*$", "title: CS336 A1 作业笔记", fm) if re.search(r"(?m)^title:", fm) else "title: CS336 A1 作业笔记\n" + fm
    if not re.search(r"(?m)^aliases:", fm):
        fm += "\naliases:\n  - CS336 A1 书面题"
    t = "---\n" + fm + body
else:
    t = "---\ntitle: CS336 A1 作业笔记\naliases:\n  - CS336 A1 书面题\n---\n" + t
open(dst, "w", encoding="utf-8").write(t)
PY
  rm "$A1_DIR/CS336 A1 书面题.md"
  # alias 只接得住短名链接；vault 里大多是全路径 [[05 Learning/.../CS336 A1 书面题]]，得改写目标
  find "$CONTENT" -name '*.md' -print0 | xargs -0 /usr/bin/python3 -c '
import sys
for p in sys.argv[1:]:
    t = open(p, encoding="utf-8").read()
    n = t.replace("CS336/CS336 A1 书面题", "CS336/CS336 A1 作业笔记").replace("[[CS336 A1 书面题", "[[CS336 A1 作业笔记")
    if n != t:
        open(p, "w", encoding="utf-8").write(n)
'
fi

# 网站上去掉最外层的「05 Learning」：它只是 vault 里的分区，对读者是多余的一层
if [[ -d "$CONTENT/05 Learning" ]]; then
  for d in "$CONTENT/05 Learning"/*; do mv "$d" "$CONTENT/"; done
  rmdir "$CONTENT/05 Learning"
  find "$CONTENT" -name '*.md' -print0 | xargs -0 /usr/bin/python3 -c '
import sys
for p in sys.argv[1:]:
    t = open(p, encoding="utf-8").read()
    n = t.replace("[[05 Learning/", "[[")
    if n != t:
        open(p, "w", encoding="utf-8").write(n)
'
fi

echo "✅ 同步完成：$(find "$CONTENT" -name '*.md' | wc -l | tr -d ' ') 篇"

/usr/bin/python3 "$ROOT/unlink_private.py" "$CONTENT"
/usr/bin/python3 "$ROOT/gen_index.py" "$CONTENT"

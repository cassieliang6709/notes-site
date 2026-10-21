"""对比 vault 备份（改写前）和 rewrite/（改写后）：知识量有没有缩水、个人内容有没有残留。"""
import os, re, sys
BK = os.path.expanduser("~/03_Archives/vault-备份-2026-10-21-公开化改写前")
RW = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rewrite")
PERSONAL = re.compile(r"我(?!们)|Cassie|Claudian|面试|求职|简历|offer|- \[[ x]\]|当前进度|入职后|MindBridge|TiinyOS|Agent Harness|CorpCheck|1day|10 月计划|2026-0[89]-\d\d")

def stats(t):
    return dict(code=t.count("```") // 2, math=len(re.findall(r"\$", t)), h2=len(re.findall(r"(?m)^## ", t)),
                links=len(re.findall(r"\[\[", t)), size=len(t))

print(f"{'file':60s} {'size%':>6s} {'code':>9s} {'math':>11s} {'personal':>8s}")
for r, _, fs in os.walk(os.path.join(BK, "05 Learning")):
    for f in sorted(fs):
        if not f.endswith(".md"): continue
        rel = os.path.relpath(os.path.join(r, f), BK)
        a = open(os.path.join(BK, rel), encoding="utf-8").read()
        p = os.path.join(RW, rel)
        if not os.path.exists(p): print("MISSING", rel); continue
        b = open(p, encoding="utf-8").read()
        sa, sb = stats(a), stats(b)
        hits = PERSONAL.findall(b)
        flag = "⚠️ " if sb["code"] < sa["code"] or sb["math"] < sa["math"] * 0.9 or sb["size"] < sa["size"] * 0.6 or hits else "  "
        print(f"{flag}{rel[12:58]:58s} {100*sb['size']//max(sa['size'],1):5d}% {sa['code']:>4d}→{sb['code']:<4d} {sa['math']:>5d}→{sb['math']:<5d} {len(hits):>5d} {' '.join(sorted(set(hits)))[:60]}")

"""检查所有 ```quiz 块的格式：选项数、正确项数、单选 / 多选是否与正确项个数一致、不支持的语法。"""
import os, re, sys
root = sys.argv[1]
BLOCK = re.compile(r"^```quiz\n(.*?)^```", re.S | re.M)
total = bad = 0
for r, _, fs in os.walk(root):
    for f in fs:
        if not f.endswith(".md") or f in ("QUIZ.md", "STYLE.md"): continue
        p = os.path.join(r, f); t = open(p, encoding="utf-8").read()
        for m in BLOCK.finditer(t):
            total += 1; body = m.group(1); errs = []
            opts = re.findall(r"(?m)^- \[([ xX])\]", body)
            nc = sum(o != " " for o in opts)
            head = next((l.strip() for l in body.splitlines() if l.strip()), "")
            if len(opts) < 2: errs.append("选项少于 2")
            if nc < 1: errs.append("没有正确项")
            if head.startswith("单选") and nc != 1: errs.append(f"单选但有 {nc} 个正确项")
            if head.startswith("多选") and nc < 2: errs.append("多选但正确项少于 2")
            if re.search(r"\$[^`\s?]", body.replace("`$", "")): errs.append("含 $（不支持公式）")
            if re.search(r"\[\[[^\d\[\]-]", body): errs.append("含 wikilink")
            if not re.search(r"(?m)^>", body): errs.append("没有解析")
            if errs:
                bad += 1
                line = t[:m.start()].count("\n") + 1
                print(f"{os.path.relpath(p, root)}:{line}: {'；'.join(errs)}")
print(f"quiz 共 {total} 道，有问题 {bad} 道")

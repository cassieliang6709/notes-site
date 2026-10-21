import os
import tempfile

path = os.path.join(tempfile.mkdtemp(), "data.txt")
with open(path, "w") as f:
    f.write("a\nb\nc\n")

# 坑 1：生成器表达式只在被消费时才读文件，此时 with 已经把文件关了
with open(path) as f:
    lines = (line.strip() for line in f)
try:
    print(list(lines))
except ValueError as e:
    print("ValueError:", e)

# 坑 2：生成器函数里漏出的 StopIteration 会被改写成 RuntimeError（PEP 479）
def first_of_each(groups):
    for g in groups:
        yield next(iter(g))     # 遇到空组时 next 抛 StopIteration
try:
    print(list(first_of_each([[1], [], [3]])))
except RuntimeError as e:
    print("RuntimeError:", e, "| 原因:", type(e.__cause__).__name__)

# 坑 3：迭代器传给多个消费者，后面的拿到的是剩下的
it = iter([3, 1, 2])
print("max:", max(it), "| 再 sorted:", sorted(it))

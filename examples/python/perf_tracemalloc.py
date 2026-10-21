"""tracemalloc：内存花在哪一行、峰值多少、两次快照之间涨了什么。"""
import tracemalloc

import numpy as np


def kib(n):
    return f"{n / 1024:9.1f} KiB"


# 从这里开始记录每次分配的调用栈（保留 5 层帧）；start 之前分配的内存看不到
tracemalloc.start(5)

# 1) 峰值 vs 当前：临时 list 用完就释放，current 回落，但 peak 记住了最高点
tracemalloc.reset_peak()
total = sum([x * 2 for x in range(1_000_000)])  # 先建出完整 list 再求和
cur, peak = tracemalloc.get_traced_memory()
print(f"list 推导式求和   current {kib(cur)}  peak {kib(peak)}")

tracemalloc.reset_peak()
total = sum(x * 2 for x in range(1_000_000))  # 生成器一次只产出一个元素
cur, peak = tracemalloc.get_traced_memory()
print(f"生成器表达式求和 current {kib(cur)}  peak {kib(peak)}")

# 2) statistics('lineno')：按源码行汇总"现在还活着"的内存
names = [f"user-{i}" for i in range(200_000)]
arr = np.ones(1_000_000)  # numpy 把数据缓冲区的分配报告给 tracemalloc，所以也能看到
snap = tracemalloc.take_snapshot()
print("--- top 3（按行）---")
top = snap.statistics("lineno")[:3]
for stat in top:
    print(stat)
# lineno 只按最内层那一帧归类，np.ones 的内存记在 numpy 自己的源码行上；按 traceback 看是谁调用的
print("--- numpy 那条的调用栈 ---")
np_stat = next(s for s in snap.statistics("traceback") if "numpy" in s.traceback[-1].filename)
for line in np_stat.traceback.format():
    print(line)

# 3) compare_to：两次快照相减，找"一直在涨"的地方（典型泄漏：只进不出的缓存）
cache = {}


def handle(req_id):
    cache[req_id] = bytes(1000)  # 每个请求都留一份，从不清理（不写 b"x" * 1000：那是编译期常量，不会每次分配）


before = tracemalloc.take_snapshot()
for i in range(5000):
    handle(i)
after = tracemalloc.take_snapshot()
print("--- compare_to top 3 ---")
for stat in after.compare_to(before, "lineno")[:3]:
    print(stat)

tracemalloc.stop()

"""perf_counter 单次计时 vs timeit 多次重复：单次数字为什么不可信。"""
import statistics
import time
import timeit

data = list(range(100_000))


def work():
    return sum(x * x for x in data)


# 单次计时：perf_counter 是单调、高精度时钟，适合测时间间隔；time.time() 会被系统校时改动
for i in range(5):
    t0 = time.perf_counter()
    work()
    print(f"第 {i + 1} 次单测   {(time.perf_counter() - t0) * 1e3:6.2f} ms")

# repeat=7 组，每组跑 number=20 次再平均：一组内的多次调用摊薄了计时器本身的开销
runs = timeit.repeat(work, repeat=7, number=20)
per_call = [r / 20 * 1e3 for r in runs]
print("timeit 每组均值 (ms):", " ".join(f"{t:.2f}" for t in per_call))
print(f"min    {min(per_call):.2f} ms")
print(f"median {statistics.median(per_call):.2f} ms")
print(f"max    {max(per_call):.2f} ms")

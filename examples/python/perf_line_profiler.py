"""line_profiler：cProfile 说热点在 unique_users，到底是哪一行？
运行：kernprof -l -v perf_line_profiler.py
"""
import random

try:
    profile  # kernprof -l 运行时会把 profile 装饰器注入 builtins
except NameError:
    def profile(f):  # 直接 python 运行时退化成什么都不做，脚本照样能跑
        return f


def load_records(n):
    rng = random.Random(0)
    return [{"user": rng.randrange(5000), "score": rng.random()} for _ in range(n)]


@profile
def unique_users(records):
    seen = []
    count = 0
    for r in records:
        user = r["user"]
        if user not in seen:  # 怀疑对象：list 的 in 是线性扫描
            seen.append(user)
        count += 1
    return seen


if __name__ == "__main__":
    unique_users(load_records(50_000))

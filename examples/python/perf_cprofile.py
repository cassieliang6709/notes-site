"""用 cProfile 找热点：一个"看起来都差不多"的小程序，慢在哪里？"""
import cProfile
import pstats
import random


def load_records(n):
    rng = random.Random(0)
    return [{"user": rng.randrange(5000), "score": rng.random()} for _ in range(n)]


def unique_users(records):
    seen = []  # 用 list 做"是否见过"的判断，每次 in 都是线性扫描
    for r in records:
        if r["user"] not in seen:
            seen.append(r["user"])
    return seen


def mean_score(records):
    return sum(r["score"] for r in records) / len(records)


def main():
    records = load_records(50_000)
    users = unique_users(records)
    avg = mean_score(records)
    return len(users), avg


if __name__ == "__main__":
    profiler = cProfile.Profile()
    profiler.enable()
    main()
    profiler.disable()
    # 按 cumulative 排序看"谁的调用链最贵"，只打印前 8 行，避免被标准库内部函数淹没
    pstats.Stats(profiler).strip_dirs().sort_stats("cumulative").print_stats(8)

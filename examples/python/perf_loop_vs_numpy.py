"""纯 Python 循环 vs numpy 向量化：计算 N 个二维点到原点的平均距离。"""
import math
import statistics
import timeit

import numpy as np

N = 1_000_000
rng = np.random.default_rng(0)
xs_np = rng.random(N)
ys_np = rng.random(N)
xs, ys = xs_np.tolist(), ys_np.tolist()  # 纯 Python 版本用 list，公平起见不让它碰 numpy 标量


def py_loop():
    total = 0.0
    for x, y in zip(xs, ys):
        total += math.sqrt(x * x + y * y)  # 每次迭代都要解释字节码、装箱 float 对象
    return total / N


def np_vec():
    return float(np.sqrt(xs_np * xs_np + ys_np * ys_np).mean())  # 整个循环在 C 里跑完


assert abs(py_loop() - np_vec()) < 1e-9  # 先确认两个版本算的是同一件事，再比速度


def best_of(fn):
    # 取中位数而不是最小值：这里想要"典型耗时"，并且已经用 repeat 吸收了偶发抖动
    return statistics.median(timeit.repeat(fn, repeat=5, number=3)) / 3


t_py, t_np = best_of(py_loop), best_of(np_vec)
print(f"纯 Python 循环  {t_py * 1e3:8.2f} ms")
print(f"numpy 向量化    {t_np * 1e3:8.2f} ms")
print(f"倍数            {t_py / t_np:8.1f}x")

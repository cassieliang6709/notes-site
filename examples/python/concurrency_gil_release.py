"""会释放 GIL 的 C 扩展：hashlib 和 numpy 在线程里也能并行。"""
import hashlib
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

JOBS = 4
data = b"x" * 100_000_000  # hashlib 对大于 2KB 的输入会在计算期间释放 GIL
arr = np.random.default_rng(0).random(1_000_000)  # 8 MB，尽量留在缓存里，避免测成内存带宽


def sha(_):
    return hashlib.sha256(data).hexdigest()


def np_work(_):
    # 每个线程用自己的输出缓冲区：避免反复申请大数组（申请内存的开销会掩盖并行效果）
    out = np.empty_like(arr)
    for _ in range(20):
        np.sin(arr, out=out)  # ufunc 的 C 循环执行期间 numpy 会释放 GIL
    return float(out[0])


def bench(label, fn):
    fn(0)  # 预热：第一次调用会碰到页面分配、缓存冷启动，不算进结果
    t0 = time.perf_counter()
    [fn(i) for i in range(JOBS)]
    serial = time.perf_counter() - t0
    with ThreadPoolExecutor(JOBS) as ex:
        list(ex.map(fn, range(JOBS)))  # 线程池同样预热一次
        t0 = time.perf_counter()
        list(ex.map(fn, range(JOBS)))
        threaded = time.perf_counter() - t0
    print(f"{label:<8} 串行 {serial:5.2f} s   4 线程 {threaded:5.2f} s   加速 {serial / threaded:.1f}x")


bench("sha256", sha)
bench("numpy", np_work)

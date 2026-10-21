"""CPU 密集任务：串行 vs 4 线程 vs 4 进程。"""
import time
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor


def count_down(n: int) -> int:
    # 纯 Python 字节码循环，执行期间一直持有 GIL，没有任何 I/O 可以让出
    while n > 0:
        n -= 1
    return n


N = 20_000_000
JOBS = 4


def run(label, fn):
    t0 = time.perf_counter()
    fn()
    print(f"{label:<10} {time.perf_counter() - t0:6.2f} s")


if __name__ == "__main__":  # 进程池在 macOS 上用 spawn 启动子进程，子进程会重新 import 本文件，没有这个保护会无限递归创建进程
    run("串行", lambda: [count_down(N) for _ in range(JOBS)])
    with ThreadPoolExecutor(JOBS) as ex:
        run("4 线程", lambda: list(ex.map(count_down, [N] * JOBS)))
    with ProcessPoolExecutor(JOBS) as ex:
        list(ex.map(count_down, [1] * JOBS))  # 先把子进程拉起来，避免把进程启动时间算进去
        run("4 进程", lambda: list(ex.map(count_down, [N] * JOBS)))

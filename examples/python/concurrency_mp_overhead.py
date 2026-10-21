"""multiprocessing 的数据搬运成本：参数和返回值都要 pickle 后跨进程传输。"""
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np


def tiny_work(a):
    # 计算本身几乎不花时间，耗时主要在把 a 序列化、传过去、再反序列化
    return a[0]


if __name__ == "__main__":
    big = np.zeros(50_000_000)  # 400 MB 的 float64
    with ProcessPoolExecutor(1) as ex:
        ex.submit(tiny_work, np.zeros(1)).result()  # 预热，排除进程启动时间

        t0 = time.perf_counter()
        tiny_work(big)
        print(f"本进程直接调用      {time.perf_counter() - t0:.6f} s")

        t0 = time.perf_counter()
        ex.submit(tiny_work, big).result()
        print(f"交给子进程（400MB） {time.perf_counter() - t0:.6f} s")

"""进程启动方式 fork / spawn / forkserver：子进程看到什么、启动多久、fork 遇到线程会怎样。"""
import multiprocessing as mp
import os
import threading
import time
import warnings

# 模块顶层代码在每次 import 时执行：记下是哪个进程 import 的本文件，子进程里就能看出它是否重新 import 过
IMPORTED_BY = os.getpid()

CONFIG = {"lr": 0.1}
lock = threading.Lock()


def show_config(tag):
    again = "重新 import 过" if IMPORTED_BY == os.getpid() else "沿用父进程的内存"
    print(f"  [{tag}] 子进程 pid={os.getpid()}：本模块{again}，CONFIG={CONFIG}")


def noop():
    pass


def try_lock():
    # fork 只复制调用 fork 的那个线程；持锁的线程在子进程里不存在，没人会释放这把锁
    ok = lock.acquire(timeout=1)
    print(f"  [fork 子进程] 拿锁{'成功' if ok else '超时：锁被一个已不存在的线程永久占着'}")


def hold_lock():
    with lock:
        time.sleep(2)


if __name__ == "__main__":  # spawn 子进程 import 本文件时 __name__ 是 "__mp_main__"，下面不会再执行，避免递归创建进程
    print("父进程 pid:", os.getpid(), " 默认启动方式:", mp.get_start_method())
    CONFIG["lr"] = 0.001  # 父进程运行时修改的状态，fork 会带过去，spawn 只能看到 import 时的初始值

    for method in ["fork", "spawn", "forkserver"]:
        print(f"--- {method} ---")
        ctx = mp.get_context(method)
        p = ctx.Process(target=show_config, args=(method,))
        p.start(); p.join()

    print("--- 启动 + 结束一个空进程的耗时（10 次平均）---")
    for method in ["fork", "spawn", "forkserver"]:
        ctx = mp.get_context(method)
        ctx.Process(target=noop).start()  # forkserver 第一次要先拉起 server 进程，不算进去
        t0 = time.perf_counter()
        for _ in range(10):
            p = ctx.Process(target=noop); p.start(); p.join()
        print(f"  {method:<10} {(time.perf_counter() - t0) / 10 * 1e3:6.1f} ms")

    print("--- 有线程持锁时 fork ---")
    t = threading.Thread(target=hold_lock); t.start()
    time.sleep(0.1)  # 确保后台线程已经拿到锁
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        p = mp.get_context("fork").Process(target=try_lock); p.start(); p.join()
    for x in w:
        print("  警告:", x.category.__name__, str(x.message))
    t.join()

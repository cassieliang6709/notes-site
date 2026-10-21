"""I/O 密集任务（用 sleep 模拟等待网络）：串行 vs 线程 vs asyncio。"""
import asyncio
import time
from concurrent.futures import ThreadPoolExecutor

TASKS = 10
WAIT = 0.5  # 假装每个请求要等 0.5 s 的网络响应


def fetch_blocking(i):
    time.sleep(WAIT)  # 阻塞式等待会释放 GIL，所以别的线程能趁机运行
    return i


async def fetch_async(i):
    await asyncio.sleep(WAIT)  # 把控制权交还事件循环，循环趁这段时间去推进别的协程
    return i


async def main_async():
    return await asyncio.gather(*(fetch_async(i) for i in range(TASKS)))


def run(label, fn):
    t0 = time.perf_counter()
    fn()
    print(f"{label:<10} {time.perf_counter() - t0:5.2f} s")


run("串行", lambda: [fetch_blocking(i) for i in range(TASKS)])
with ThreadPoolExecutor(TASKS) as ex:
    run("10 线程", lambda: list(ex.map(fetch_blocking, range(TASKS))))
run("asyncio", lambda: asyncio.run(main_async()))

"""concurrent.futures：submit / Future / as_completed / map 的行为差异。"""
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

T0 = time.perf_counter()


def fetch(name, delay):
    time.sleep(delay)  # 模拟等网络；sleep 释放 GIL，所以线程池里的任务能重叠
    if name == "c":
        raise ValueError(f"{name} 请求失败")
    return f"{name}:{delay}s"


def now():
    return f"[{time.perf_counter() - T0:4.1f}s]"


jobs = [("a", 0.3), ("b", 0.1), ("c", 0.2)]

with ThreadPoolExecutor(max_workers=3) as ex:
    # submit 立即返回 Future：任务已经交给线程池在后台跑，结果以后再取
    fut = ex.submit(fetch, "a", 0.3)
    print(now(), "submit 后立即返回:", fut, "done =", fut.done())
    r = fut.result()  # 阻塞直到任务结束
    print(now(), "result() 返回:", r)

    print("--- as_completed：谁先完成先拿谁 ---")
    futures = {ex.submit(fetch, n, d): n for n, d in jobs}
    for f in as_completed(futures):
        try:
            print(now(), futures[f], "->", f.result())  # 子任务里的异常在 result() 时重新抛出
        except ValueError as e:
            print(now(), futures[f], "-> 异常:", e)

    print("--- map：按提交顺序返回 ---")
    try:
        for r in ex.map(fetch, ["a", "b"], [0.3, 0.1]):
            print(now(), r)  # b 先完成，但要等 a 出来才轮到它
    except ValueError as e:
        print(e)

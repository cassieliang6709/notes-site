"""asyncio：await 协程 vs create_task、gather、取消与超时。"""
import asyncio
import time

T0 = time.perf_counter()


def log(*a):
    print(f"[{time.perf_counter() - T0:4.2f}s]", *a)


async def job(name, delay):
    await asyncio.sleep(delay)
    return name


async def fail(delay):
    await asyncio.sleep(delay)
    raise RuntimeError("fail 出错")


async def slow_with_cleanup():
    try:
        await asyncio.sleep(10)
    except asyncio.CancelledError:
        log("slow: 收到 CancelledError，做清理")
        raise  # 吞掉 CancelledError 会让调用方以为任务正常结束，必须重新抛出
    finally:
        log("slow: finally 执行")


async def main():
    global T0
    log("1) 逐个 await 协程：串行")
    await job("a", 0.2)
    await job("b", 0.2)
    log("   结束")

    T0 = time.perf_counter()
    log("2) create_task 先调度，再 await：并发")
    ta = asyncio.create_task(job("a", 0.2))  # 创建即进入事件循环排队，不用等 await 才开始
    tb = asyncio.create_task(job("b", 0.2))
    log("   ", await ta, await tb)

    T0 = time.perf_counter()
    log("3) gather：并发跑多个，结果按传入顺序")
    log("   ", await asyncio.gather(job("slow", 0.3), job("fast", 0.1)))

    log("4) gather 遇到异常")
    try:
        await asyncio.gather(job("x", 0.1), fail(0.05))
    except RuntimeError as e:
        log("    默认：第一个异常直接抛给调用方:", e)
    res = await asyncio.gather(job("x", 0.1), fail(0.05), return_exceptions=True)
    log("    return_exceptions=True:", res)

    T0 = time.perf_counter()
    log("5) task.cancel()")
    t = asyncio.create_task(slow_with_cleanup())
    await asyncio.sleep(0.1)
    t.cancel()  # 只是请求取消：在任务下一次停在 await 时注入 CancelledError
    try:
        await t
    except asyncio.CancelledError:
        log("   main: await 被取消的任务也会抛 CancelledError, cancelled() =", t.cancelled())

    T0 = time.perf_counter()
    log("6) wait_for 超时")
    try:
        await asyncio.wait_for(slow_with_cleanup(), timeout=0.2)
    except TimeoutError:  # 3.11 起 asyncio.TimeoutError 就是内置 TimeoutError
        log("   main: TimeoutError，内部任务已被取消")


asyncio.run(main())

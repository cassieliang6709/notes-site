"""在协程里调用阻塞函数会卡住整个事件循环。"""
import asyncio
import time

T0 = time.perf_counter()


def log(msg):
    print(f"[{time.perf_counter() - T0:4.1f}s] {msg}")


async def heartbeat():
    # 正常情况下每 0.25 s 打一次；如果间隔明显变大，说明循环被别人霸占了
    for _ in range(6):
        log("heartbeat")
        await asyncio.sleep(0.25)


async def bad_handler():
    log("bad: 开始 time.sleep(1)")
    time.sleep(1)  # 同步阻塞，不经过事件循环，期间任何协程都无法运行
    log("bad: 结束")


async def good_handler():
    log("good: 开始 to_thread(time.sleep, 1)")
    await asyncio.to_thread(time.sleep, 1)  # 阻塞调用丢到线程池，循环只等一个 future
    log("good: 结束")


async def main(handler):
    await asyncio.gather(heartbeat(), handler())


print("--- 阻塞版本 ---")
asyncio.run(main(bad_handler))
T0 = time.perf_counter()
print("--- to_thread 版本 ---")
asyncio.run(main(good_handler))

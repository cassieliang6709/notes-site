"""race condition 的真实复现：读-改-写不是原子操作，threading.Lock 修复它。"""
import sys
import threading

N_THREADS = 4
N_ITERS = 100_000
counter = 0
lock = threading.Lock()


def increment(x):
    # 真实代码里读和写之间常夹着函数调用（查表、日志、计算）；CPython 会在函数入口检查是否该切线程
    return x + 1


def unsafe_add():
    global counter
    for _ in range(N_ITERS):
        tmp = counter        # 读
        tmp = increment(tmp) # 改
        counter = tmp        # 写：如果读和写之间切到别的线程，别人的 +1 会被这次写覆盖


def safe_add():
    global counter
    for _ in range(N_ITERS):
        with lock:           # 同一时刻只有一个线程能执行读-改-写，别的线程在这里排队
            tmp = counter
            tmp = increment(tmp)
            counter = tmp


def run(target):
    global counter
    counter = 0
    ts = [threading.Thread(target=target) for _ in range(N_THREADS)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    return counter


# 默认每 5 ms 才可能切换线程，race 窗口很少被撞上；调小切换间隔让问题稳定复现
# 传 --default 则保持默认间隔，用来对比
if "--default" not in sys.argv:
    sys.setswitchinterval(1e-6)
expected = N_THREADS * N_ITERS
for i in range(3):
    print(f"无锁 第{i + 1}次: {run(unsafe_add):>7}  (期望 {expected})")
print(f"加锁:        {run(safe_add):>7}  (期望 {expected})")

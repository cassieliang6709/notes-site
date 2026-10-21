"""queue.Queue 实现生产者-消费者：队列内部自带锁，线程之间不用自己加锁传数据。"""
import queue
import threading
import time

STOP = object()  # 哨兵：告诉消费者"不会再有数据了"，比轮询 empty() 可靠
q = queue.Queue(maxsize=2)  # 有界队列：生产者太快时 put 会阻塞，形成背压，内存不会无限涨
T0 = time.perf_counter()


def log(*a):
    print(f"[{time.perf_counter() - T0:4.2f}s]", *a)


def producer():
    for i in range(5):
        q.put(i)  # 队列满时阻塞在这里
        log(f"生产 {i}  (队列长度 {q.qsize()})")
    for _ in range(2):
        q.put(STOP)  # 每个消费者一个哨兵


def consumer(name):
    while True:
        item = q.get()  # 队列空时阻塞，不占 CPU
        if item is STOP:
            q.task_done()
            break
        time.sleep(0.2)  # 模拟处理比生产慢
        log(f"{name} 处理 {item}")
        q.task_done()


threads = [threading.Thread(target=producer)] + [
    threading.Thread(target=consumer, args=(f"消费者{k}",)) for k in range(2)
]
for t in threads:
    t.start()
q.join()  # 等到每个 put 进去的元素都被 task_done 确认
log("全部处理完")

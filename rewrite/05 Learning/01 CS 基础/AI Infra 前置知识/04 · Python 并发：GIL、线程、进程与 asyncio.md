---
title: Python 并发：GIL、线程、进程与 asyncio
description: GIL、线程与锁、进程池与启动方式、asyncio 任务与取消
tags:
  - 学习/计算机基础
  - Python
  - 并发
  - AI-Infra
updated: 2026-10-22
---

# Python 并发：GIL、线程、进程与 asyncio

> **前置知识**：[[05 Learning/01 CS 基础/AI Infra 前置知识/01 · Python 名字、对象与引用|名字、对象与引用]]；协程建立在生成器之上，见 [[05 Learning/01 CS 基础/AI Infra 前置知识/02 · Python 迭代器与生成器|迭代器与生成器]]；进程与线程的区别；更底层的锁、条件变量、CAS 见 [[05 Learning/01 CS 基础/多线程与线程同步｜美团文章阅读笔记|多线程与线程同步]]。

> [!abstract] 要点
> - CPython 的 **GIL** 让同一时刻只有一个线程执行 Python 字节码：纯 Python 的 CPU 密集代码开多线程不会变快；等 I/O 和 `hashlib` / numpy / torch 这类 C 扩展计算时 GIL 会释放，线程能并行。
> - GIL 不保证线程安全：`读-改-写` 之间随时可能切线程，共享可变状态要用 `threading.Lock`，线程间传数据优先用 `queue.Queue`。
> - `multiprocessing` / `ProcessPoolExecutor` 每个进程有独立 GIL，能真正并行，代价是进程启动和 pickle 搬运数据；macOS / Windows 默认 spawn，入口必须写 `if __name__ == "__main__":`；fork 和线程、CUDA 混用会死锁或报错。
> - `asyncio` 是单线程协作式调度：只在 `await` 处切换，协程里一个阻塞调用会卡住整个事件循环；`create_task` / `gather` 让协程并发，`cancel` / `wait_for` 通过注入 `CancelledError` 取消。

下文数字均在 Apple M3（4 性能核 + 4 能效核）、macOS、Python 3.12 上真实测得；计时类数字每次运行都有波动，换机器也会不同，看量级即可。完整脚本在 `examples/python/`。

## 并发 vs 并行

**并发**（concurrency）是多个任务交错推进，**并行**（parallelism）是同一时刻真的同时执行。一个厨师轮流照看三口锅是并发；三个厨师各管一口锅是并行。并行需要多个 CPU 核心，并发在一个核心上也能做到。

选手段之前先问任务把时间花在哪：

- **CPU 密集**（CPU-bound）：时间花在计算上，如纯 Python 循环、文本解析。要变快只能靠并行。
- **I/O 密集**（I/O-bound）：大部分时间在等 HTTP 响应、磁盘。等待时 CPU 空闲，靠并发把等待重叠起来即可。

分不清时先测，方法见 [[05 Learning/01 CS 基础/AI Infra 前置知识/05 · Python 性能分析：先测量再优化|性能分析]]。

## GIL 限制了什么

**GIL**（Global Interpreter Lock，全局解释器锁）是 CPython 解释器里的一把互斥锁，线程必须持有它才能执行字节码。

**为什么要有它**：CPython 用引用计数管理内存，每个对象的计数在每次赋值、传参时都要加减。如果多个线程同时改同一个计数，计数会出错，对象可能被提前释放。给每个对象加细粒度锁太慢，CPython 选择用一把全局锁保护整个解释器状态，单线程性能好、C 扩展也好写。代价是多线程跑纯 Python 只能轮流执行。

**怎么切换**：持有 GIL 的线程不会一直霸占。别的线程等 GIL 超过**切换间隔**（`sys.getswitchinterval()`，默认 0.005 秒）后会发出请求，持有者在下一个检查点（循环回跳、函数调用入口等）释放 GIL，由操作系统决定下一个拿到锁的线程。所以线程之间是**抢占式**的：你的代码在哪一行被打断，自己无法控制。

3.13 起 CPython 提供去掉 GIL 的 free-threaded 构建（可执行文件名带 `t`，如 `python3.13t`），默认构建仍有 GIL。

例子（`concurrency_cpu_bound.py`）：4 份纯 Python 倒计数，串行 / 4 线程 / 4 进程：

```python
def count_down(n):
    while n > 0:   # 纯字节码循环，全程持有 GIL
        n -= 1

with ThreadPoolExecutor(4) as ex:  list(ex.map(count_down, [N] * 4))
with ProcessPoolExecutor(4) as ex: list(ex.map(count_down, [N] * 4))
```

```text
串行           1.69 s
4 线程         1.82 s
4 进程         0.62 s
```

4 线程和串行差不多，甚至略慢（线程间要交接 GIL）。4 进程快了约 2.7 倍，没到 4 倍，部分原因是 M3 有一半是较慢的能效核。

```quiz
单选：纯 Python 的数值累加循环，在 8 核机器上开 8 个线程各跑一份，总耗时大约怎样？
- [ ] 约为串行的 1/8，8 个核同时工作
- [x] 和串行差不多，同一时刻只有一个线程能执行字节码
- [ ] 约为串行的 1/2，GIL 允许两个线程同时运行
- [ ] 直接报错，CPython 不允许多线程
> 8 个线程只是轮流跑，总计算量不变，耗时和串行接近，还可能因切换略慢。
> 线程可以创建，也没有"两个线程"的上限；要多核加速得换多进程，或交给会释放 GIL 的 C 扩展。
```

## GIL 没限制什么

GIL 只管"执行字节码"。两种情况线程会让出它：

1. **阻塞 I/O**：`time.sleep`、socket、文件读写在进入系统调用前释放 GIL，返回后再抢回来。
2. **C 扩展**：C 代码在不碰 Python 对象的计算期间可以主动释放（C API 里的 `Py_BEGIN_ALLOW_THREADS`）。`hashlib` 对较大输入会这样做；numpy 的多数 ufunc（逐元素运算，如 `np.sin`）也会；PyTorch 算子的计算全在 C++/CUDA 里，同理。

例子（`concurrency_gil_release.py`）：4 份 `sha256` 和 4 份 `np.sin`，串行 vs 4 线程：

```python
def sha(_):      return hashlib.sha256(data).hexdigest()   # data 是 100 MB 的 bytes
def np_work(_):
    out = np.empty_like(arr)          # 每个线程自备输出缓冲，避免反复申请大数组
    for _ in range(20):
        np.sin(arr, out=out)
```

```text
sha256   串行  0.24 s   4 线程  0.08 s   加速 3.0x
numpy    串行  0.51 s   4 线程  0.20 s   加速 2.5x
```

这次线程真的并行了。同理，PyTorch 发起一个大矩阵乘法后，Python 层几乎不占 GIL。

```quiz
多选：下面哪些工作放进多个线程里，可能获得接近多核的加速？
- [x] 多个线程分别对大块 bytes 调用 `hashlib.sha256`
- [x] 多个线程分别对大数组调用 numpy 的 `np.sin(arr, out=buf)`
- [ ] 多个线程分别跑纯 Python 的 `while n > 0: n -= 1`
- [ ] 多个线程分别对一个 Python list 做 `for x in lst: total += x`
> hashlib 和 numpy ufunc 在 C 里计算并释放 GIL，多个线程能同时在不同核上跑。
> 后两个都是纯 Python 字节码，必须持有 GIL，只能轮流执行。
```

## threading：适合 I/O 密集

`threading.Thread(target=f, args=...)` 创建线程，`start()` 开始运行，`join()` 等它结束。同一进程的线程共享全部内存（全局变量、对象），所以传数据不用拷贝，但也因此需要同步（见下两节）。

线程在 `sleep` 或等网络时释放 GIL，于是 10 个线程可以同时"等"。例子（`concurrency_io_bound.py`）：10 个任务，每个模拟等待 0.5 s：

```text
串行          5.08 s
10 线程       0.51 s
asyncio     0.50 s
```

线程和 asyncio 都让 10 次等待重叠，总耗时约等于一次等待。

## 锁：GIL 不等于线程安全

**race condition**（竞态条件）：多个线程访问同一份可变数据，结果取决于线程切换的时机。GIL 只保证单条字节码执行时解释器内部不乱，不保证你的多步操作不被打断。

典型例子是 `读-改-写`：线程 A 读到 `counter = 5`，还没写回就被切走；线程 B 也读到 5，写回 6；A 恢复后也写回 6。两次 +1 只生效一次。

例子（`concurrency_race_lock.py`）：4 个线程各做 10 万次 +1，读和写之间夹一个函数调用（真实代码里常见：查表、日志、计算）：

```python
def increment(x):
    return x + 1       # CPython 在函数入口检查是否该切线程，读和写之间因此出现切换点

def unsafe_add():
    global counter
    for _ in range(N_ITERS):
        tmp = counter
        tmp = increment(tmp)
        counter = tmp  # 读和写之间被切走的话，别的线程的 +1 会被覆盖

def safe_add():
    global counter
    for _ in range(N_ITERS):
        with lock:     # lock = threading.Lock()；同一时刻只有一个线程执行读-改-写
            tmp = counter
            tmp = increment(tmp)
            counter = tmp

if "--default" not in sys.argv:  # 加 --default 则保持默认间隔，用来对比
    sys.setswitchinterval(1e-6)  # 调小切换间隔，让问题稳定复现
```

```text
无锁 第1次:  263360  (期望 400000)
无锁 第2次:  275815  (期望 400000)
无锁 第3次:  114297  (期望 400000)
加锁:         400000  (期望 400000)
```

无锁版本每次结果都不一样，丢了一大半。加 `--default` 参数运行（不调切换间隔，用默认的 5 ms），一次运行的 3 轮得到 396571、362733、314698：问题照样在，只是丢得更少、更随机，有时还会碰巧正确，测试很难抓到。

**`threading.Lock` 怎么工作**：`acquire()` 拿锁，锁已被别人持有就阻塞等待；`release()` 释放，唤醒一个等待者。`with lock:` 保证退出代码块（包括抛异常）时一定释放。被锁保护的这段代码叫**临界区**（critical section）。

常见坑：

- **以为 `+=` 是原子的**。我把上面的 `increment(tmp)` 换回 `tmp + 1` 后 3 次都得到 400000，但这只是 3.12 恰好不在这几条字节码之间检查切换，属于实现细节；换版本、换 free-threaded 构建、操作换成 `dict` 里的值，都可能出错。共享可变状态一律加锁。
- **死锁**：线程 1 持有锁 A 等锁 B，线程 2 持有锁 B 等锁 A，两边永远等下去。规避办法是所有线程按同一顺序拿锁，或用 `lock.acquire(timeout=...)` 设超时。
- **同一线程重复拿 `Lock` 会把自己锁死**。需要可重入（函数递归、方法互相调用都要拿同一把锁）时用 `threading.RLock`。
- 临界区要短：锁里做 I/O 或长计算，其他线程全在排队，等于退回串行。

```quiz
单选：4 个线程各执行 10 万次 `tmp = counter; tmp = f(tmp); counter = tmp`，没有加锁。结果最可能怎样？
- [ ] 一定是 40 万，GIL 保证同一时刻只有一个线程执行
- [x] 经常小于 40 万，且每次运行结果不同
- [ ] 一定大于 40 万，因为有重复计数
- [ ] 程序会抛出异常，CPython 检测到并发写入
> GIL 只保证单条字节码不被打断，读和写之间仍可能切到别的线程，别人的 +1 被这次写回覆盖，所以只会少不会多，且取决于切换时机。
> CPython 不会检测这类数据竞争，也不会报错；结果小于期望值是静默发生的。
```

## queue.Queue：生产者-消费者

**生产者-消费者**模式：一些线程产出任务或数据（生产者），另一些线程取出来处理（消费者），中间用队列解耦，两边速度不同也没关系。

`queue.Queue` 是线程安全的 FIFO 队列，内部用锁和条件变量实现，线程之间传数据不用自己加锁：

- `put(item)`：放入；队列设了 `maxsize` 且已满时**阻塞**，直到有空位。这形成**背压**（backpressure）：生产太快会被拖慢，内存不会无限涨。
- `get()`：取出；队列空时阻塞，不占 CPU。
- `task_done()` + `join()`：消费者每处理完一个元素调一次 `task_done()`；`q.join()` 阻塞到所有放进去的元素都被确认。
- 结束信号：放一个**哨兵**对象（sentinel），消费者取到它就退出。每个消费者需要一个。

例子（`concurrency_queue.py`）：1 个生产者、2 个消费者、`maxsize=2`，处理一个元素要 0.2 s：

```python
STOP = object()
q = queue.Queue(maxsize=2)

def producer():
    for i in range(5):
        q.put(i)              # 队列满时阻塞在这里
    for _ in range(2):
        q.put(STOP)           # 每个消费者一个哨兵

def consumer(name):
    while True:
        item = q.get()
        if item is STOP:
            q.task_done(); break
        time.sleep(0.2)       # 处理比生产慢
        q.task_done()
```

```text
[0.00s] 生产 0  (队列长度 1)
[0.00s] 生产 1  (队列长度 2)
[0.00s] 生产 2  (队列长度 2)
[0.01s] 生产 3  (队列长度 2)
[0.21s] 消费者1 处理 1
[0.21s] 生产 4  (队列长度 2)
[0.21s] 消费者0 处理 0
[0.41s] 消费者1 处理 2
[0.42s] 消费者0 处理 3
[0.62s] 消费者1 处理 4
[0.62s] 全部处理完
```

0、1 被两个消费者立刻取走，2、3 填满队列，生产 4 被阻塞到 0.21 s 有消费者腾出位置才放进去。

常见坑：用 `while not q.empty(): q.get()` 判断结束。`empty()` 返回后、`get()` 之前别的线程可能已经取走或放入元素，结果不可靠；用哨兵或 `get(timeout=...)`。

进程之间用 `multiprocessing.Queue`（数据会 pickle 后经管道传输），asyncio 里用 `asyncio.Queue`（`await q.get()`），接口相同。

```quiz
单选：`queue.Queue(maxsize=2)` 已经放了 2 个元素，生产者再调用 `q.put(x)` 会怎样？
- [ ] 抛出 `queue.Full` 异常
- [ ] 丢弃最早的元素，放入 x
- [x] 阻塞，直到某个消费者 `get()` 腾出位置
- [ ] 忽略 maxsize，队列长度变成 3
> 默认的 `put` 是阻塞调用，队列满时等到有空位，这就是有界队列提供的背压。
> 只有 `put(x, block=False)` 或超时到期才会抛 `queue.Full`；Queue 不会丢元素，也不会超出 maxsize。
```

## concurrent.futures：线程池与进程池

手动创建、`join` 线程很繁琐，且每个任务一个线程开销大。`concurrent.futures` 提供**池**（pool）：预先创建固定数量的 worker，任务排队交给空闲 worker 执行。`ThreadPoolExecutor` 和 `ProcessPoolExecutor` 接口完全相同，换一个类名就能在线程和进程之间切换。

- **`submit(fn, *args)`**：立刻返回一个 **`Future`**。Future 是"将来会有的结果"的占位对象：`done()` 查是否完成，`result(timeout=None)` 阻塞到完成并返回值，`exception()` 取异常，`cancel()` 取消还没开始的任务。
- **`as_completed(futures)`**：哪个先完成先产出哪个，适合"有结果就处理"。
- **`map(fn, iterable)`**：结果按**提交顺序**返回，前面的慢任务会挡住后面已完成的。
- `with` 块结束时调用 `shutdown(wait=True)`，等所有任务结束。
- worker 里抛出的异常不会直接打印，而是存进 Future，在 `result()` 时重新抛出。

例子（`concurrency_futures.py`）：a、b、c 分别耗时 0.3、0.1、0.2 s，c 会抛异常：

```python
with ThreadPoolExecutor(max_workers=3) as ex:
    fut = ex.submit(fetch, "a", 0.3)
    print(fut, fut.done())
    r = fut.result()                       # 阻塞直到任务结束

    futures = {ex.submit(fetch, n, d): n for n, d in jobs}
    for f in as_completed(futures):
        try:
            print(futures[f], f.result())  # 子任务的异常在这里重新抛出
        except ValueError as e:
            print(futures[f], "异常:", e)

    for r in ex.map(fetch, ["a", "b"], [0.3, 0.1]):
        print(r)
```

```text
[ 0.0s] submit 后立即返回: <Future at 0x100b1b6b0 state=running> done = False
[ 0.3s] result() 返回: a:0.3s
--- as_completed：谁先完成先拿谁 ---
[ 0.4s] b -> b:0.1s
[ 0.6s] c -> 异常: c 请求失败
[ 0.6s] a -> a:0.3s
--- map：按提交顺序返回 ---
[ 0.9s] a:0.3s
[ 0.9s] b:0.1s
```

`as_completed` 按 b、c、a 的完成顺序产出；`map` 里 b 早在 0.7 s 就算完了，但要等 a 在 0.9 s 出来后才轮到它。

常见坑：

- 只 `submit` 不取 `result()`，任务里的异常就被静默吞掉。
- `map` 遇到第一个异常就在迭代时抛出，后面的结果拿不到；需要逐个处理异常时用 `submit` + `as_completed`。
- `ProcessPoolExecutor` 的函数和参数必须能 pickle：lambda 和函数内部定义的函数不行，要写成模块顶层函数。
- `max_workers` 默认值：线程池是 `min(32, CPU 数 + 4)`，进程池是 CPU 数。

```quiz
单选：用 `ex.map(fetch, urls)` 下载 10 个 URL，第 1 个最慢（5 s），其余各 0.1 s。下面哪种说法正确？
- [ ] map 会先产出那 9 个快的结果，最后产出第 1 个
- [x] 遍历 map 的结果时，要等第 1 个完成后才能拿到任何结果
- [ ] map 是串行执行的，总耗时约 5.9 s
- [ ] map 会因为第 1 个太慢而自动取消它
> `map` 的结果按提交顺序返回，第 1 个没完成之前，后面已完成的结果也拿不到；想先处理快的用 `as_completed`。
> 任务本身仍在池里并发执行，总耗时约 5 s 而不是相加；map 不会自动取消任何任务。
```

## multiprocessing：绕开 GIL，但要搬数据

每个子进程有独立的解释器、独立的内存和独立的 GIL，所以 CPU 密集任务能真正并行。代价有两项：

- **启动成本**：创建进程、（spawn 方式下）启动新解释器并重新 import 主模块，见下一节。
- **序列化成本**：进程间不共享 Python 对象，参数和返回值要用 **pickle**（Python 的对象序列化格式）编码、经管道传输、再解码。

例子（`concurrency_mp_overhead.py`）：几乎不计算的函数，传入 400 MB 数组：

```text
本进程直接调用      0.000009 s
交给子进程（400MB） 0.779429 s
```

0.78 s 几乎全花在搬数据上。所以 multiprocessing 适合"传入数据少、算得久"的任务；数据很大时可用共享内存（`multiprocessing.shared_memory`），或只传文件路径让子进程自己读。

```quiz
单选：把 2 GB 数组交给 `ProcessPoolExecutor` 的子进程，子进程只求一次和就返回。最可能怎样？
- [ ] 明显变快，子进程有自己的 GIL
- [x] 很可能比本进程直接求和更慢，时间大多花在 pickle 和传输上
- [ ] 和本进程一样快，父子进程共享内存
- [ ] 无法运行，numpy 数组不能 pickle
> 求和很快，而 2 GB 数据要序列化、传输、反序列化，开销远大于计算；正文 400 MB 的例子就花了约 0.78 s。
> 独立 GIL 只在计算量大时才划算；普通进程池不共享父进程的对象；numpy 数组可以 pickle。
```

### 启动方式：fork、spawn、forkserver

子进程怎么来，决定了它启动多快、能看到父进程的什么：

| 方式 | 怎么创建子进程 | 子进程看到的状态 | 默认平台 |
| --- | --- | --- | --- |
| **fork** | 调用 `os.fork()`，复制父进程的整个地址空间（写时复制） | 父进程此刻的全部内存：全局变量、已 import 的模块、打开的文件 | Linux（3.14 之前） |
| **spawn** | 启动全新的 Python 解释器，重新 import 主模块，再 pickle 传入要运行的函数和参数 | 只有 import 时执行出来的状态 | macOS（3.8 起）、Windows（只有这一种） |
| **forkserver** | 先启动一个干净的单线程 server 进程，之后每个子进程由它 fork 出来 | 同 spawn：重新 import 主模块 | Linux 等 POSIX（3.14 起） |

macOS 在 3.8 改用 spawn，原因是 macOS 系统库可能自己启动线程，fork 之后子进程容易崩溃。3.14 起 fork 不再是任何平台的默认值，需要时得显式 `mp.get_context("fork")` 或 `mp.set_start_method("fork")`。

例子（`concurrency_start_methods.py`）：父进程运行时把 `CONFIG["lr"]` 从 0.1 改成 0.001，再用三种方式各起一个子进程；模块顶层记下 `IMPORTED_BY = os.getpid()`，子进程据此判断本模块是不是自己重新 import 的：

```text
父进程 pid: 86645  默认启动方式: spawn
--- fork ---
  [fork] 子进程 pid=86647：本模块沿用父进程的内存，CONFIG={'lr': 0.001}
--- spawn ---
  [spawn] 子进程 pid=86649：本模块重新 import 过，CONFIG={'lr': 0.1}
--- forkserver ---
  [forkserver] 子进程 pid=86715：本模块重新 import 过，CONFIG={'lr': 0.1}
--- 启动 + 结束一个空进程的耗时（10 次平均）---
  fork          7.7 ms
  spawn       100.6 ms
  forkserver   11.3 ms
```

fork 的子进程带着父进程运行时的修改；spawn 和 forkserver 的子进程重新 import，只看到初始值 0.1。所以**不要依赖"在父进程里改全局变量，子进程能看到"**，要传给子进程的东西通过参数传。启动耗时上 spawn 慢一个数量级，因为每次都要启动解释器、import 模块（模块 import 了 torch 这类大库时会更慢）。

**为什么 spawn 需要 `if __name__ == "__main__":`**：spawn 子进程会 import 主模块，此时它的 `__name__` 是 `"__mp_main__"` 而不是 `"__main__"`。模块顶层的代码会在子进程里再执行一遍；如果创建进程池的代码也在顶层，子进程就会试图再创建进程。Python 会检测到并报错。反例（`concurrency_no_main_guard.py`）在顶层直接写 `with ProcessPoolExecutor(2) as ex:`，运行后报错（摘录）：

```text
RuntimeError: 
        An attempt has been made to start a new process before the
        current process has finished its bootstrapping phase.

        This probably means that you are not using fork to start your
        child processes and you have forgotten to use the proper idiom
        in the main module:

            if __name__ == '__main__':
                freeze_support()
                ...
...
concurrent.futures.process.BrokenProcessPool: A process in the process pool was terminated abruptly while the future was running or pending.
```

同理，worker 要执行的函数必须定义在模块顶层，子进程 import 后才能按名字找到；在交互式解释器里定义的函数用不了 spawn 进程池。

**为什么 fork 和线程混用危险**：`fork()` 只复制调用它的那一个线程，其他线程在子进程里不存在，但它们持有的锁的状态被原样复制了。如果 fork 时某个线程正持有一把锁（比如 logging 模块的锁、malloc 内部的锁），子进程里这把锁永远处于"已锁"状态，没有人会释放。脚本最后一段：后台线程持锁 2 秒，期间 fork 一个子进程去拿同一把锁：

```text
--- 有线程持锁时 fork ---
  [fork 子进程] 拿锁超时：锁被一个已不存在的线程永久占着
  警告: DeprecationWarning This process (pid=86645) is multi-threaded, use of fork() may lead to deadlocks in the child.
```

子进程用了 `timeout=1` 才没卡死；真实代码里通常没有超时，表现为子进程莫名挂住。3.12 起 Python 检测到多线程进程调用 fork 时发出这个 `DeprecationWarning`。

**为什么 fork 和 CUDA 混用危险**：CUDA 运行时初始化后会创建内部线程和 GPU 上下文，这些状态不能被 fork 复制。父进程已经用过 CUDA（比如把模型放上 GPU）后再 fork，子进程里一调用 CUDA 就会报错，PyTorch 给出的错误是 `Cannot re-initialize CUDA in forked subprocess`，并提示改用 spawn。需要在子进程里用 GPU 时，用 `torch.multiprocessing.set_start_method("spawn")` 或 `mp.get_context("spawn")`。本机没有 CUDA，这一条没有实际运行。

```quiz
多选：在 Linux、Python 3.12 上，父进程先用 4 个线程加载数据、把模型放到 GPU，然后用默认方式创建进程池。可能出现哪些问题？
- [x] 子进程卡死，因为 fork 时别的线程持有的锁被复制成永远锁住
- [x] 子进程里调用 CUDA 报错，CUDA 上下文不能跨 fork 继承
- [x] Python 发出 `DeprecationWarning`，提示多线程进程中使用 fork 可能死锁
- [ ] 子进程看不到父进程 import 过的模块，必须重新 import
> 3.12 的 Linux 默认是 fork：只复制当前线程，别的线程持有的锁、CUDA 运行时状态都会出问题，3.12 起还会发出警告。
> fork 恰恰是复制整个地址空间，已 import 的模块子进程直接可用；重新 import 是 spawn 和 forkserver 的行为。
```

### 联系：DataLoader 的 `num_workers`

PyTorch `DataLoader(num_workers=4)` 启动的是 4 个 **worker 进程**而不是线程：解码图片、分词、数据增强大多是 Python 代码，属于 CPU 密集，用线程会被 GIL 卡住。worker 产出的 tensor 经共享内存交给主进程，减少 pickle 拷贝。`num_workers` 也不是越大越好，每个 worker 都有启动时间和内存开销。macOS 上 worker 用 spawn 启动，所以训练脚本同样要有 `if __name__ == "__main__":`，Dataset 类要定义在模块顶层。

## asyncio：协作式调度与事件循环

**协程**（coroutine）是 `async def` 定义的函数，调用它得到一个可暂停、可恢复的对象，而不是立即执行。**事件循环**（event loop）是单线程的调度器，轮流推进一堆协程。`asyncio.run(main())` 创建事件循环、运行 `main` 直到结束。

**`await x` 的意思是："我要等 x，先把控制权交还给事件循环。"** 循环趁机推进别的协程，x 完成后再回来。切换只发生在 `await` 处，协程自己决定何时让出，所以叫**协作式**调度（cooperative）；线程则是**抢占式**的，随时可能被打断。因此单线程 asyncio 里，两个 `await` 之间的代码不会被别的协程插进来，不需要锁；但跨越 `await` 的读-改-写仍可能交错。

后果是：**协程里只要调用一个不经过 `await` 的阻塞函数，整个事件循环就停住**。例子（`concurrency_asyncio_blocking.py`）：每 0.25 s 打一次心跳的协程，与一个要等 1 s 的处理函数并发：

```python
async def bad_handler():
    time.sleep(1)                           # 同步阻塞，事件循环被卡住
async def good_handler():
    await asyncio.to_thread(time.sleep, 1)  # 阻塞调用丢到线程里，循环继续调度
```

```text
--- 阻塞版本 ---
[ 0.0s] heartbeat
[ 0.0s] bad: 开始 time.sleep(1)
[ 1.0s] bad: 结束
[ 1.0s] heartbeat
[ 1.3s] heartbeat
...
--- to_thread 版本 ---
[ 0.0s] heartbeat
[ 0.0s] good: 开始 to_thread(time.sleep, 1)
[ 0.3s] heartbeat
[ 0.5s] heartbeat
[ 0.8s] heartbeat
[ 1.0s] heartbeat
[ 1.0s] good: 结束
```

阻塞版本里心跳停了整整 1 秒，换成 `asyncio.to_thread` 后照常。同理，async 代码里要用 `asyncio.sleep` 而不是 `time.sleep`，用异步 HTTP 客户端而不是同步的 `requests`。

```quiz
单选：asyncio 程序里某个协程调用了同步的 `requests.get(url)`，耗时 2 秒。这期间其他协程会怎样？
- [ ] 照常运行，asyncio 会自动把阻塞调用切换走
- [ ] 照常运行，`requests.get` 等网络时会释放 GIL
- [x] 全部暂停，事件循环唯一的线程被这次调用占住
- [ ] 全部被取消
> 事件循环只在 `await` 处切换。同步调用不经过 `await`，唯一的线程被占住，所有协程都要等它返回。
> 释放 GIL 只帮得到其他线程，而协程都在同一个线程上；asyncio 不会自动识别阻塞调用；协程也不会被取消，只是被耽误。
```

### Task 与 gather：让协程真正并发

直接 `await coro()` 是"调用并等它结束"，两行 `await` 就是串行。要并发，得先把协程交给事件循环调度：

- **`asyncio.create_task(coro)`**：把协程包装成 **Task** 并立即放进事件循环排队，当前协程下一次 `await` 让出时它就开始跑。Task 是 Future 的子类，可以 `await task` 取结果、`task.cancel()` 取消。
- **`asyncio.gather(*aws)`**：并发运行多个协程（内部为每个创建 Task），全部完成后按**传入顺序**返回结果列表。
  - 默认任一个抛异常，这个异常立即传给 `await gather(...)` 的调用方，但**其他任务不会被取消**，会继续在后台跑。
  - `return_exceptions=True` 时异常作为结果放进列表，不往外抛。

例子（`concurrency_asyncio_tasks.py` 前 4 段）：

```python
await job("a", 0.2); await job("b", 0.2)          # 1) 串行

ta = asyncio.create_task(job("a", 0.2))           # 2) 先调度，再等
tb = asyncio.create_task(job("b", 0.2))
await ta, await tb

await asyncio.gather(job("slow", 0.3), job("fast", 0.1))                   # 3)
await asyncio.gather(job("x", 0.1), fail(0.05))                            # 4) 抛 RuntimeError
await asyncio.gather(job("x", 0.1), fail(0.05), return_exceptions=True)
```

```text
[0.00s] 1) 逐个 await 协程：串行
[0.41s]    结束
[0.00s] 2) create_task 先调度，再 await：并发
[0.20s]     a b
[0.00s] 3) gather：并发跑多个，结果按传入顺序
[0.31s]     ['slow', 'fast']
[0.31s] 4) gather 遇到异常
[0.37s]     默认：第一个异常直接抛给调用方: fail 出错
[0.48s]     return_exceptions=True: ['x', RuntimeError('fail 出错')]
```

两次 0.2 s 的 `await` 串行花了 0.41 s；先 `create_task` 再 `await` 只花 0.20 s。gather 结果按传入顺序 `['slow', 'fast']`，不是完成顺序。

常见坑：

- **忘了 `await`**：写 `job("a", 0.2)` 不加 `await` 只创建了协程对象，函数体根本没运行，Python 会警告 `coroutine ... was never awaited`。
- **`create_task` 后不保存引用**：事件循环只持有 Task 的弱引用，没人引用的 Task 可能在运行中途被垃圾回收。要保存到变量或集合里。
- 需要"一个失败就取消其余"时，用 3.11 起的 `asyncio.TaskGroup`（`async with asyncio.TaskGroup() as tg: tg.create_task(...)`），它会在任一任务失败时取消同组其他任务。

```quiz
单选：下面代码总耗时约多少？`async def main(): await asyncio.sleep(1); await asyncio.sleep(1)`
- [ ] 约 1 秒，asyncio 会让两个 sleep 并发
- [x] 约 2 秒，逐个 await 就是等前一个结束再开始下一个
- [ ] 约 0 秒，asyncio.sleep 不会真的等待
- [ ] 报错，同一个协程里不能 await 两次
> `await` 会等这个协程结束才往下走，两行就是串行；要并发得用 `asyncio.gather` 或先 `create_task` 再 await。
> asyncio.sleep 确实会等待，只是等待期间让出事件循环；一个协程里可以 await 任意多次。
```

### 取消与超时：cancel、CancelledError、wait_for

**取消**是 asyncio 停止一个任务的方式：

1. `task.cancel()` 只是**请求**取消，立即返回。
2. 任务下一次停在 `await` 时，事件循环在那里向它**抛出 `asyncio.CancelledError`**。
3. 任务可以 `try/except/finally` 做清理（关连接、释放资源），然后**必须把 `CancelledError` 重新抛出**。
4. 等待这个任务的人 `await task` 也会收到 `CancelledError`；`task.cancelled()` 返回 True。

**超时**建立在取消之上：`asyncio.wait_for(aw, timeout)` 到时间后取消内部任务，等它清理完，再向调用方抛 `TimeoutError`（3.11 起 `asyncio.TimeoutError` 就是内置的 `TimeoutError`）。3.11 起也可以写 `async with asyncio.timeout(秒数):`。

例子（`concurrency_asyncio_tasks.py` 后 2 段）：

```python
async def slow_with_cleanup():
    try:
        await asyncio.sleep(10)
    except asyncio.CancelledError:
        log("slow: 收到 CancelledError，做清理")
        raise              # 吞掉它，调用方会以为任务正常结束
    finally:
        log("slow: finally 执行")

t = asyncio.create_task(slow_with_cleanup())
await asyncio.sleep(0.1)
t.cancel()
try:
    await t
except asyncio.CancelledError:
    ...

try:
    await asyncio.wait_for(slow_with_cleanup(), timeout=0.2)
except TimeoutError:
    ...
```

```text
[0.00s] 5) task.cancel()
[0.12s] slow: 收到 CancelledError，做清理
[0.12s] slow: finally 执行
[0.13s]    main: await 被取消的任务也会抛 CancelledError, cancelled() = True
[0.00s] 6) wait_for 超时
[0.20s] slow: 收到 CancelledError，做清理
[0.20s] slow: finally 执行
[0.20s]    main: TimeoutError，内部任务已被取消
```

常见坑：

- **取消只能在 `await` 处生效**。任务正卡在 `time.sleep` 或一段纯计算里时，`cancel()` 要等它跑到下一个 `await` 才起作用；`asyncio.to_thread` 里的线程本身也停不下来，取消的只是"等它"的那个协程。
- **吞掉 `CancelledError`**：`except Exception` 不会捕获它（3.8 起它继承自 `BaseException`），但裸 `except:` 或 `except BaseException` 会，吞掉后取消和超时都失效。
- 客户端断开连接时，Web 框架通常会取消处理这个请求的协程，所以请求处理代码里的清理逻辑要放在 `finally`。

```quiz
多选：对一个正在 `await asyncio.sleep(10)` 的 Task 调用 `task.cancel()`，下面哪些说法正确？
- [x] Task 会在 `await asyncio.sleep(10)` 这一行收到 `asyncio.CancelledError`
- [x] Task 里的 `finally` 块会执行，可以在那里释放资源
- [ ] `cancel()` 会阻塞，直到 Task 完全结束才返回
- [ ] 如果 Task 用 `except Exception:` 捕获异常，就会把取消吞掉
> 取消通过在任务当前停住的 `await` 处抛出 `CancelledError` 实现，异常沿调用栈向上传播，`finally` 照常执行。
> `cancel()` 只是发出请求并立即返回，要 `await task` 才能等它结束；`CancelledError` 继承自 `BaseException`，`except Exception` 捕获不到它。
```

### 联系：为什么 API server 用 asyncio

FastAPI 和 vLLM 的 OpenAI 兼容 API server 都跑在 asyncio 事件循环上（通过 uvicorn）。LLM 服务的负载是成百上千个连接同时挂着，每个连接大部分时间在等下一个 token，典型的 I/O 密集。每连接一个线程，栈和切换开销随连接数增长；每连接一个协程只是一个小对象，一个线程能管成千上万个。

GPU 计算不在事件循环里做。vLLM 把调度和模型执行交给单独的引擎（新版本放在独立进程中），API server 只负责收请求、`await` 结果、流式返回 token：等待交给 asyncio，计算交给别的进程或释放 GIL 的 C++/CUDA 代码。FastAPI 里写成普通 `def` 的路由会被放进线程池执行，也是为了不阻塞事件循环。

## 怎么选

| 任务 | 推荐 |
| --- | --- |
| 大量网络请求、长连接 | asyncio |
| 少量 I/O，或调用不支持 async 的库 | threading / `ThreadPoolExecutor` |
| 纯 Python 的 CPU 密集计算 | multiprocessing / `ProcessPoolExecutor` |
| numpy / torch 等 C 扩展的大计算 | 线程，或靠库自身的多线程 |
| 线程之间传数据 | `queue.Queue`，而不是共享变量 + 锁 |

## 自测题

> [!question]- multiprocessing 的两项主要成本是什么？什么样的任务适合它？
> 进程启动成本（spawn 要启动新解释器、重新 import 主模块），以及参数和返回值的 pickle 与跨进程传输。适合传入数据少、计算久的 CPU 密集任务。

> [!question]- `await` 做了什么？为什么协程里不能直接调用 `time.sleep`？
> `await` 让当前协程把控制权交还事件循环，循环去推进别的协程。`time.sleep` 不经过事件循环，占住唯一的线程，所有协程都停住。应改用 `await asyncio.sleep(...)`，或用 `asyncio.to_thread` 把阻塞函数放进线程。

> [!question]- 为什么 DataLoader 的 `num_workers` 用多进程而不是多线程？
> 图片解码、分词、数据增强多是 Python 代码，CPU 密集，多线程会被 GIL 限制成轮流执行。多进程各有独立 GIL 能真正并行，产出的 tensor 经共享内存交给主进程，降低搬运成本。

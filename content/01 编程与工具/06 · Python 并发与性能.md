---
title: Python 开多线程为什么没变快，并发到底该选线程、进程还是协程？
aliases: [Python 并发与性能]
description: GIL 如何限制多线程，线程进程协程怎么选，先量再优化
tags: [Python, 并发, 性能分析, GIL, asyncio]
source: Python 官方文档（threading、multiprocessing、asyncio、profile）, py-spy 与 line_profiler 文档, David Beazley "Understanding the Python GIL"
updated: 2026-12-21
---

TL;DR：Python 多线程跑纯计算不会变快，因为解释器里有一把全局锁，同一时刻只放一个线程执行 Python 代码；要并行计算就开多个进程，要等网络和磁盘就用线程或协程。

1. 这把锁叫 GIL（全局解释器锁）。线程执行 Python 代码前必须拿到它，所以 4 个线程跑纯计算，总耗时和串行差不多；线程在等网络、等磁盘时会放开它，调用 numpy 这类 C 库做大计算时也会放开，这两种情况多线程才有用。
2. 进程各带一个解释器和一把自己的锁，纯计算能真并行，代价是启动慢，参数和结果要序列化后在进程之间复制。协程是单个线程里的任务切换，只在 await 处让出，一个线程能同时挂着上千个等待中的连接。
3. 有 GIL 不等于线程安全：一次加一的读、改、写三步中间仍会被切到别的线程，共享变量必须加锁。
4. 选并发之前先量一遍时间花在哪。一个 list 查找换成 set 就快 30 多倍，比任何并发都划算。

> 前置：[[06 · 并发与同步|并发与同步]]、[[05 · Python 对象模型|Python 对象模型]]、[[04 · 迭代器生成器与解释器|迭代器生成器与解释器]]

## 线程为何没变快

1990 年代初，Python 要支持多线程，先撞上了引用计数。解释器给每个对象记着有多少个名字指向它，每次赋值、传参、返回都要加减这个计数，归零就释放（名字和对象的关系见 [[05 · Python 对象模型|Python 对象模型]]）。两个线程同时对一个计数做加一，就是 [[06 · 并发与同步|并发与同步]] 里的经典竞态，计数会算错，对象可能在还有人用的时候被释放。

当时有两条路：

1. 给每个对象配一把细粒度锁。单线程程序也要为海量的加锁、解锁付出代价。
2. 用一把大锁护住整个解释器。线程必须持有这把锁才能执行字节码。

→ CPython 选了第二条。单线程不受拖累，C 扩展也好写，这把锁就是 **GIL**（Global Interpreter Lock）。当时机器只有一个核，没人觉得它是问题；十几年后多核普及，它成了瓶颈。

下面把一个纯 Python 的倒计数跑 4 份，分别用串行、4 个线程、4 个进程：

```python
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor

N = 10_000_000
def count_down(n):
    while n > 0:      # 纯字节码循环，没有任何 I/O 或 C 扩展调用
        n -= 1

# 串行：[count_down(N) for _ in range(4)]
with ThreadPoolExecutor(4) as ex:  list(ex.map(count_down, [N] * 4))
with ProcessPoolExecutor(4) as ex:
    list(ex.map(count_down, [10] * 4))   # 先热身，把 4 个子进程启动起来
    list(ex.map(count_down, [N] * 4))
```

```text
串行       1.05 s
4 线程     1.05 s
4 进程     0.37 s
```

线程一点没帮上忙，进程快了约 2.8 倍。这台机器是 Apple M3，4 个性能核加 4 个能效核，没到 4 倍，一部分原因是能效核更慢。

4 个线程把同样多的字节码轮流做完，总量不变。GIL 也不会被一个线程永远霸占：别的线程等锁超过**切换间隔**（`sys.getswitchinterval()`，默认 0.005 s）后会发出请求，持有者在下一个检查点（循环回跳、函数调用入口）放手，再由操作系统决定谁拿到。Python 2 按每 100 条字节码换手，3.2 起改成按时间。

线程之间因此是抢占式的：代码会在哪两行之间被切走，写代码的人控制不了，这一点到讲锁时会咬人。

进程能绕过去，因为每个子进程是一个独立的解释器，有自己的内存和自己的 GIL，4 把锁互不相干。3.13 起 CPython 还提供去掉 GIL 的 free-threaded 构建（可执行文件名带 `t`，如 `python3.13t`），默认构建仍然有 GIL。

```quiz
单选：在 8 核机器上，用 8 个线程各跑一份纯 Python 的数值累加循环，总耗时最可能是？
- [ ] 约为串行的 1/8，8 个核同时工作
- [x] 和串行差不多，同一时刻只有一个线程在执行字节码
- [ ] 约为串行的 1/2，GIL 允许两个线程同时持有
- [ ] 直接报错，CPython 不允许创建多个线程
> GIL 每个进程只有一把，纯字节码的线程只能轮流执行，总计算量不变，耗时接近串行。
> GIL 没有「两个线程」之类的配额，就是互斥；线程也可以正常创建，只是不能并行执行字节码。
```

## 锁何时松手

GIL 只管执行字节码，线程在两种情况下会主动让出它。

1. 阻塞 I/O：`time.sleep`、socket 读写、文件读写在进入系统调用前释放 GIL，返回后再抢回来，等待期间别的线程照常跑。
2. C 扩展：C 代码在不碰 Python 对象的计算期间可以释放 GIL（C API 里的 `Py_BEGIN_ALLOW_THREADS`）。`hashlib` 对较大输入会这样做，numpy 的多数逐元素运算也会，PyTorch 算子的计算全在 C++ 和 CUDA 里，同理。

10 个任务各等 0.5 s（模拟网络请求），分别用串行、线程池和 asyncio：

```text
串行       5.04 s
10 线程    0.51 s
asyncio    0.50 s
```

10 次等待被叠在一起，总耗时约等于一次等待。`asyncio` 那一行后面再讲。

对 100 MB 的 bytes 做 4 次 `sha256`：

```text
sha 串行   0.31 s
sha 4线程  0.07 s
```

这次 4 个线程同时在算，快了 4 倍多。准确的说法是：Python 线程不能并行执行字节码，但能并行等待和并行跑 C 代码。训练脚本的主线程发起大矩阵乘法后几乎不占 GIL，numpy 和 torch 程序里线程常常够用，原因就在这里。

```quiz
多选：下面哪些工作放进多个线程里，可能得到明显的多核加速？
- [x] 每个线程对一大块 bytes 调用 `hashlib.sha256`
- [x] 每个线程对大数组调用 numpy 的 `np.sin(arr, out=buf)`
- [ ] 每个线程跑 `while n > 0: n -= 1`
- [ ] 每个线程遍历一个 Python list 做 `total += x`
> hashlib 和 numpy ufunc 在 C 代码里计算，计算期间释放 GIL，多个线程可以同时占用多个核。
> 后两个都是纯 Python 字节码，执行时必须持有 GIL，只能轮流，所以和串行差不多。
```

## 线程安全

既然同一时刻只有一个线程执行字节码，共享变量是不是就不用加锁了？GIL 保证的是解释器内部数据结构不乱，比如引用计数不会算错，它不保证你的多步操作不被打断。

[[06 · 并发与同步|并发与同步]] 讲过读、改、写的机制：线程 A 读到 5，还没写回就被切走；线程 B 也读到 5，写回 6；A 回来也写回 6，两次加一只算了一次。在 Python 里复现它：

```python
import sys, threading

counter = 0
lock = threading.Lock()

def increment(x):
    return x + 1      # 函数入口是 GIL 的检查点，读和写之间因此可能被切走

def unsafe():
    global counter
    for _ in range(100_000):
        tmp = counter
        tmp = increment(tmp)
        counter = tmp

def safe():
    global counter
    for _ in range(100_000):
        with lock:    # 退出 with 时一定释放，包括抛异常的情况
            tmp = counter
            tmp = increment(tmp)
            counter = tmp

sys.setswitchinterval(1e-6)   # 把切换间隔调到极小，让问题稳定复现
# 每种各开 4 个线程运行，期望 400000
```

```text
无锁 第1次: 207148
无锁 第2次: 199754
无锁 第3次: 207167
加锁:       400000
```

丢了一半，而且每次不一样。不调切换间隔、用默认的 5 ms 再跑 3 轮，多数轮次碰巧得到 400000，偶尔出现 300000 或 386970。bug 照样在，只是变得偶发，测试大概率是绿的，线上某天突然算错。

用锁的几条规矩：

1. 用 `with lock:`，不手写 `acquire()` 和 `release()`。中间抛异常时手写版本会漏掉释放，其他线程永远等下去。
2. 不依赖某条语句恰好是原子的。把 `increment(tmp)` 换回 `tmp + 1`，多数 CPython 版本上常常碰巧正确，这取决于解释器在哪几条字节码之间检查切换，属于实现细节，换版本或换 free-threaded 构建就可能失效。
3. 同一线程重复获取 `Lock` 会锁死自己。方法之间互相调用、都要拿同一把锁时，改用可重入的 `threading.RLock`。
4. 临界区要短。锁里做 I/O 或长计算，别的线程全在排队，等于退回串行。
5. 线程之间传数据优先用 `queue.Queue`。它内部已经用锁和条件变量实现了线程安全的生产者-消费者队列，`maxsize` 还提供背压：队列满时 `put` 阻塞，生产太快会被拖慢，不会撑爆内存。

死锁、条件变量、信号量这些通用机制属于 [[06 · 并发与同步|并发与同步]]，`threading` 模块把它们原样提供出来。

```quiz
单选：4 个线程各执行 10 万次 `tmp = counter; tmp = f(tmp); counter = tmp`，不加锁。结果最可能是？
- [ ] 一定是 40 万，因为 GIL 保证同一时刻只有一个线程运行
- [x] 经常小于 40 万，且每次运行结果不同
- [ ] 经常大于 40 万，因为有的 +1 被重复执行
- [ ] 抛出异常，CPython 会检测到并发写同一个全局变量
> GIL 只保证单条字节码执行时不被打断，读和写之间仍可能切到别的线程，别人的 +1 被这次写回覆盖。
> 覆盖只会丢失更新，不会多加；CPython 也不检测这类数据竞争，结果是静默变少。
```

## 进程的搬家费

CPU 密集就换进程，代价有两项。

1. 启动成本：macOS 和 Windows 默认用 spawn 启动子进程，先起一个全新的解释器，重新 import 主模块，再把要运行的函数和参数传过去。Linux 在 3.14 之前默认用 fork，直接复制父进程的地址空间，快得多（fork 的机制见 [[04 · 进程异常与信号|进程异常与信号]]）。
2. 序列化成本：进程之间不共享 Python 对象，参数和返回值都要用 pickle 编码，经管道传过去再解码。

spawn 会重新 import 主模块，所以创建进程池的代码必须放进 `if __name__ == "__main__":`，否则子进程 import 时又去创建进程，Python 会抛 `RuntimeError`。worker 函数也必须定义在模块顶层，子进程才能按名字找到它。

序列化的账用一个几乎不计算的函数就能看清：传入 400 MB 的数组，函数只返回长度。

```text
本进程直接调用 1.3 微秒
交给子进程 1.07 s
```

同一段代码多跑几次，交给子进程的耗时在 1.07 到 1.94 s 之间抖动，时间几乎全花在搬数据上。multiprocessing 适合输入小、算得久的任务；数据大时用 `multiprocessing.shared_memory`，或只传文件路径，让子进程自己去读。

fork 还有两个陷阱：

1. fork 只复制调用它的那一个线程，别的线程持有的锁却被原样复制。fork 时恰好有线程拿着某把锁（logging 的锁、malloc 内部的锁），子进程里这把锁永远是已锁状态，子进程莫名挂住。3.12 起在多线程进程里调用 fork 会发 `DeprecationWarning`。
2. 父进程初始化过 CUDA 之后再 fork，子进程一用 GPU 就报 `Cannot re-initialize CUDA in forked subprocess`，要改用 spawn。

PyTorch 的 `DataLoader(num_workers=4)` 是这些取舍的产物：图片解码、分词、数据增强大多是 Python 代码，属于 CPU 密集，所以用 4 个 worker 进程而不是线程；产出的 tensor 经共享内存交回主进程，绕开 pickle 拷贝。

```quiz
单选：把一个 2 GB 的数组交给 `ProcessPoolExecutor` 的子进程，子进程只求一次和就返回。最可能的结果是？
- [ ] 明显变快，子进程有自己的 GIL
- [x] 多半比在本进程直接求和更慢，时间主要花在 pickle 和传输上
- [ ] 和本进程一样快，父子进程共享这块内存
- [ ] 无法运行，numpy 数组不能被 pickle
> 求和本身很快，而 2 GB 数据要序列化、传输、反序列化，开销远大于计算，正文里 400 MB 就要 1 秒以上。
> 独立 GIL 只在计算量够大时才划算；普通进程池不会共享父进程的对象；numpy 数组可以 pickle。
```

## 协程与事件循环

对 I/O 密集，线程已经够快了，为什么还要 asyncio？一个 LLM API server 同时挂着几千个连接，每个大部分时间在等下一个 token。每个连接一个线程，栈内存和切换开销随连接数上涨；每个连接一个协程，只是一个小对象，一个线程能管上万个。

**协程**是 `async def` 定义的函数，调用它只得到一个可暂停、可恢复的对象，它建立在生成器的暂停机制之上（见 [[04 · 迭代器生成器与解释器|迭代器生成器与解释器]]）。**事件循环**是单线程的调度器，轮流推进一堆协程。

`await x` 的意思是：我要等 x，先把控制权交还给循环，循环趁机去推进别的协程。切换只发生在 `await` 处，协程自己决定何时让出，所以叫协作式调度。两个 `await` 之间的代码不会被别的协程插入，单线程 asyncio 里大多数共享状态不需要锁；跨越 `await` 的读、改、写仍然会交错。

代价是协程里只要调用一个不经过 `await` 的阻塞函数，唯一的线程就被占住，整个循环停摆。一个每 0.25 s 打一次心跳的协程，和一个要睡 1 s 的任务并发：

```python
async def bad():
    time.sleep(1)                           # 同步阻塞，事件循环卡死
async def good():
    await asyncio.to_thread(time.sleep, 1)  # 阻塞调用丢进线程，循环照常调度
```

```text
--- 阻塞 ---
[0.00s] heartbeat
[0.00s] bad 开始 time.sleep(1)
[1.01s] bad 结束
[1.01s] heartbeat
[1.26s] heartbeat
[1.51s] heartbeat
[1.76s] heartbeat
--- to_thread ---
[0.00s] heartbeat
[0.00s] good 开始 to_thread
[0.25s] heartbeat
[0.50s] heartbeat
[0.75s] heartbeat
[1.00s] heartbeat
[1.01s] good 结束
```

阻塞版本的心跳停了整整 1 秒。async 代码里要用 `asyncio.sleep` 代替 `time.sleep`，用异步 HTTP 客户端代替同步的 `requests`，绕不开的同步库用 `asyncio.to_thread`。

另一个常见误会：两行 `await job()` 是串行的，`await` 要等它结束才往下走。要并发，用 `asyncio.gather(job1(), job2())`，或先 `asyncio.create_task(...)` 把协程交给循环再 await；3.11 起的 `asyncio.TaskGroup` 还会在一个任务失败时取消同组其他任务。

超时用 `asyncio.wait_for` 或 `async with asyncio.timeout(...)`，实现方式是在任务当前停住的 `await` 处抛 `CancelledError`。清理代码放进 `finally`，不要用裸 `except:` 把这个异常吞掉。

vLLM 的 OpenAI 兼容 server 就是这么分工：API 层跑在 asyncio 上收请求、流式返回 token，模型计算交给独立的引擎进程，等待和计算各归各处（见 [[11 · 推理系统|推理系统]]）。

```quiz
单选：asyncio 程序里某个协程调用了同步的 `requests.get(url)`，耗时 2 秒。这期间其他协程会怎样？
- [ ] 照常运行，asyncio 会自动把阻塞调用切换到后台
- [ ] 照常运行，`requests.get` 等网络时会释放 GIL
- [x] 全部停住，事件循环唯一的线程被这次调用占着
- [ ] 全部被取消
> 事件循环只在 `await` 处切换，同步调用不经过 `await`，所有协程都要等它返回。
> 释放 GIL 只能让其他线程运行，而这些协程都在同一个线程上；asyncio 不会识别阻塞调用，也不会因此取消任务。
```

## 怎么选

![CPython GIL 互斥执行导致 CPU 密集多线程排队 vs 多进程/asyncio 事件循环对比图](../assets/cs06-gil-concurrency.svg)

按任务把时间花在哪来选，格式是「任务 → 选择 → 原因」：

1. 纯 Python 计算 → `multiprocessing` 或 `ProcessPoolExecutor` → 每个进程有独立的 GIL，输入数据要小。
2. numpy、torch 等 C 扩展的大计算 → 线程，或库自带的多线程 → 计算期间释放 GIL，省下进程的搬家费。
3. 少量 I/O，或调用只有同步接口的库 → `threading` 或 `ThreadPoolExecutor` → 阻塞 I/O 释放 GIL，改动最小。
4. 大量并发连接、长连接 → `asyncio` → 每个等待只是一个协程对象。

`ThreadPoolExecutor` 和 `ProcessPoolExecutor` 接口完全一样，换一个类名就能在两者之间切换，所以可以先试一种，量一下，不行再换。前提是知道时间花在哪。

## 先测量

一个程序分三步：生成 5 万条记录、找出不同的用户、算平均分。哪步最慢？凭直觉很多人猜生成记录，因为那里调用了随机数。别猜，量。

计时用 `time.perf_counter()`，它是单调的高精度时钟；`time.time()` 是墙上时钟，系统校时会让它跳变。单次计时抖动大，上一节同一段代码跑三次，耗时在 1.07 到 1.94 s 之间。比较小段代码用 `timeit.repeat` 重复多组，看最小值：噪声只会让程序变慢，最小值最接近代码本身的成本。

整个程序交给 profiler。标准库的 **cProfile** 是确定性 profiler，在每次函数调用和返回时记时间戳，所以调用次数和耗时都是精确值。

```python
def unique_users(records):
    seen = []
    for r in records:
        if r["user"] not in seen:   # list 的 in 是线性扫描
            seen.append(r["user"])
    return seen

p = cProfile.Profile(); p.enable(); main(); p.disable()
pstats.Stats(p).strip_dirs().sort_stats("cumulative").print_stats(6)
```

```text
         386905 function calls in 1.092 seconds
   ncalls  tottime  percall  cumtime  percall filename:lineno(function)
        1    0.000    0.000    1.092    1.092 prof.py:20(main)
        1    1.007    1.007    1.007    1.007 prof.py:7(unique_users)
        1    0.023    0.023    0.078    0.078 prof.py:4(load_records)
    50000    0.016    0.000    0.051    0.000 random.py:295(randrange)
    50000    0.020    0.000    0.031    0.000 random.py:245(_randbelow_with_getrandbits)
        1    0.000    0.000    0.007    0.007 prof.py:17(mean_score)
```

`tottime` 是函数自身代码的时间，`cumtime` 还包含所有子调用。`main` 的 cumtime 是 1.092 s、tottime 是 0，它只负责调别人；`unique_users` 自身占了 1.007 s，约 92%。被怀疑的 `load_records` 只有 0.078 s。不改代码也能用：`python -m cProfile -s cumulative script.py`。

cProfile 只到函数这一层。函数很长时，用第三方的 **line_profiler** 看是哪一行：给函数加 `@profile`，用 `kernprof -l -v script.py` 运行，它对这个函数逐行计时：

```text
Line #      Hits         Time  Per Hit   % Time  Line Contents
==============================================================
     7     50001      31533.0      0.6      1.6      for r in records:
     8     50000      35394.0      0.7      1.8          user = r["user"]
     9     50000    1933494.0     38.7     96.5          if user not in seen:
    10      4999       3187.0      0.6      0.2              seen.append(user)
```

`Time` 的单位是微秒。第 9 行和第 8 行执行次数一样，每次却是 38.7 对 0.7 微秒，证据直接指向 list 的线性查找：`seen` 长到 5000 个元素，每次 `in` 都要从头比。换成 set（哈希查找平均 O(1)，见 [[01 · 数据结构|数据结构]]）：

```text
不开 profiler: 1.08 s
换成 set:      0.030 s
```

快了 36 倍，改动只有一行。profiler 自身有开销：同一份代码，line_profiler 下总耗时从约 1 s 涨到 2.0 s，所以看相对比例，别把绝对时间当真。

前两种工具都要在程序里启用。对已经在跑的训练任务或线上服务，用 **py-spy**：它是采样式 profiler，从进程外按固定频率（默认每秒 100 次）读目标进程的调用栈，某函数出现在 30% 的样本里，就估计它占 30% 的时间。目标不用改代码，基本不被拖慢：

```bash
py-spy record -o profile.svg --pid 12345   # 采样并生成火焰图
py-spy top --pid 12345                     # 实时显示最热的函数
py-spy dump --pid 12345                    # 打印此刻各线程调用栈，查卡死
```

火焰图里每个横条是一个函数，宽度是它在样本中出现的比例，最宽的就是热点。macOS 上读别的进程内存需要 root，不加 `sudo` 会直接提示 `This program requires root on OSX`；Linux 上取决于 `ptrace` 权限，Docker 里要给容器加 `SYS_PTRACE`。`py-spy dump` 还能回答程序卡住时停在哪一行，排查上面讲的 fork 死锁很有用。

找到热点之后，优化的顺序是：

1. 换算法。
2. 换数据结构，比如刚才的 list 换 set。
3. 用 numpy 向量化。
4. 换实现，或写 C 扩展（见 [[08 · 编译链接与 Python 扩展|编译链接与 Python 扩展]]）。

→ 并发排在最后。上面的程序开多少进程，都比不上把一个 list 换成 set。占 90% 时间的函数快一倍，比占 1% 的函数快十倍有用得多，这是 Amdahl 定律的直观版本：整体加速受限于没被优化的部分。GPU 上计时还多一层坑，CUDA kernel 是异步发射的，计时前后要 `torch.cuda.synchronize()`，见 [[05 · GPU 与 Kernel|GPU 与 Kernel]]。

```quiz
多选：关于 pstats 报表和 cProfile、line_profiler、py-spy，哪些说法正确？
- [x] 函数 A 的 `cumtime` 很大、`tottime` 接近 0，说明时间花在 A 调用的子函数里，应该往下找 `tottime` 大的函数
- [x] cProfile 记录每一次函数调用，会拖慢被测程序
- [x] py-spy 可以附加到一个已经在运行、没改过代码的进程上
- [x] line_profiler 只统计加了 `@profile` 的函数，适合在 cProfile 找到慢函数之后用
- [ ] py-spy 的结果是精确计数，cProfile 才是采样估计
> cumtime 包含子调用，tottime 只算自身，大而近零说明 A 只是调度者，就像正文里的 `main`；优化 A 自身几乎没收益。
> cProfile 是确定性 profiler，每次调用都记，所以有开销；line_profiler 逐行计时，范围限定在装饰过的函数；py-spy 在进程外按频率采样，结果是比例估计，所以几乎不拖慢目标。精确计数的是 cProfile，最后一项说反了。
```

## 延伸阅读

- Python 文档：[threading](https://docs.python.org/3/library/threading.html)、[multiprocessing](https://docs.python.org/3/library/multiprocessing.html)、[asyncio](https://docs.python.org/3/library/asyncio.html)
- Python 文档：[The Python Profilers（cProfile / pstats）](https://docs.python.org/3/library/profile.html)
- [py-spy](https://github.com/benfred/py-spy)、[line_profiler](https://github.com/pyutils/line_profiler)
- David Beazley, [Understanding the Python GIL](https://web.archive.org/web/20260618130444/https://www.dabeaz.com/python/UnderstandingGIL.pdf)
- [PEP 703 – Making the Global Interpreter Lock Optional](https://peps.python.org/pep-0703/)

<details class="course-glossary">
<summary>术语速查</summary>

- `GIL`：CPython 里的一把全局互斥锁，线程必须持有它才能执行 Python 字节码，一个进程只有一把。
- `切换间隔`：线程等 GIL 多久后会请求持有者放手，默认 0.005 s。
- `竞态`：结果取决于多个线程交替执行的先后，时好时坏。
- `spawn / fork`：启动子进程的两种方式，前者起一个全新的解释器，后者复制父进程的地址空间。
- `pickle`：Python 对象的序列化格式，进程之间传参数和返回值都靠它。
- `协程`：`async def` 定义的、可暂停恢复的函数对象，由事件循环调度。
- `事件循环`：单线程的调度器，在协程的 `await` 处切换任务。
- `确定性 profiler`：记录每一次函数调用和返回，数字精确但有开销，cProfile 属于这一类。
- `采样式 profiler`：定期读调用栈，按出现比例估计耗时，几乎不拖慢目标，py-spy 属于这一类。

</details>

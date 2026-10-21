---
title: Python 性能分析：先测量再优化
description: 计时、cProfile/line_profiler/py-spy 找热点、tracemalloc 查内存
tags:
  - 学习/计算机基础
  - Python
  - 性能分析
  - AI-Infra
updated: 2026-10-22
---

# Python 性能分析：先测量再优化

> **前置知识**：list / dict / set 与 numpy 数组的基本用法；计时代码常写成装饰器或上下文管理器，见 [[05 Learning/01 CS 基础/AI Infra 前置知识/03 · Python 装饰器与上下文管理器|装饰器与上下文管理器]]。

> [!abstract] 要点
> - 凭直觉猜热点常猜错，先量出时间花在哪再动手。计时用 `time.perf_counter()`；小段代码用 `timeit`：预热、多次重复，看最小值或中位数。
> - 找热点分两级：`cProfile` 定位到函数，`line_profiler` 定位到行；两者都会拖慢程序。`py-spy` 从进程外采样，几乎无影响，能附加到运行中的进程。
> - 内存用 `tracemalloc`：`get_traced_memory()` 看当前和峰值，`statistics("lineno")` 看哪行占得多，`compare_to` 找持续增长（泄漏）；它看不到 torch tensor 这类不经 Python 分配器的内存。
> - 优化顺序：算法 → 数据结构 → numpy 向量化 → 换实现 / C 扩展。
> - CUDA kernel 异步执行，GPU 计时前后必须 `torch.cuda.synchronize()`。

下文数字均在 Apple M3、macOS、Python 3.12 上真实测得；计时类数字每次运行都有波动，换机器也会不同，看量级即可。脚本在 `examples/python/`。

## 为什么先测量

一个程序分三步：生成 5 万条记录、统计不同用户、算平均分。哪步最慢？只看代码很难判断。先拿到每步耗时，只优化占大头的：占 90% 的函数快一倍，比占 1% 的快十倍有用得多。这就是 Amdahl 定律的直观版本：整体加速受限于没被优化的那部分。

## perf_counter 与 timeit

`time.perf_counter()` 是单调递增的高精度时钟，两次读数相减就是经过的时间。`time.time()` 是墙上时钟，系统校时会让它跳变，不适合计时。

单次测量受 CPU 频率、其他进程、缓存冷热影响而抖动。`timeit` 的应对：

- **重复**：`repeat=7, number=20` 即 7 组、每组连续调用 20 次，摊薄计时器开销。
- **预热**（warmup）：首次调用常更慢（分配内存、缓存冷、库初始化，GPU 上还有 kernel 选择），正式计时前先跑几次。
- **取最小值或中位数**：噪声只会让程序变慢，**最小值**最接近代码本身的成本，适合比较两种写法；**中位数**代表典型情况。平均值会被偶发卡顿拉偏。

例子（`perf_timing.py`）：

```python
t0 = time.perf_counter(); work(); print(time.perf_counter() - t0)   # 单次计时
runs = timeit.repeat(work, repeat=7, number=20)                     # 7 组，每组 20 次
```

同一脚本跑了两次，timeit 输出的 7 组每次调用耗时（ms）如下。第一次抖得厉害（机器上可能有别的负载），第二次很稳定：

```text
第一次: 3.97 5.83 9.30 6.26 5.72 10.12 6.27   min 3.97  median 6.26  max 10.12
第二次: 3.95 3.94 3.94 3.91 3.88 3.87  3.87   min 3.87  median 3.91  max 3.95
```

两次最小值几乎一样，中位数却从 6.26 变成 3.91 ms。比较写法看最小值；想知道通常多久看中位数，并多跑几次。

```quiz
单选：用 `timeit.repeat` 比较两种写法时，为什么常用最小值而不是平均值？
- [ ] 最小值总等于平均值，取哪个都一样
- [x] 干扰只会让程序变慢，最小值最接近代码本身的成本
- [ ] 最小值包含了预热，所以更真实
- [ ] 每组次数不同，平均值无法计算
> 噪声只增加耗时，最小值受干扰最少；平均值会被偶发卡顿拉偏。
> 预热是排除慢的首次调用，和最小值无关；每组次数都是 `number`，平均值能算。
```

## cProfile + pstats：找到慢的函数

**profiler**（性能分析器）记录程序把时间花在哪。标准库的 `cProfile` 是**确定性** profiler：通过解释器的钩子，在每次函数调用和返回时记下时间戳，所以每个函数的调用次数和耗时都是精确值。例子（`perf_cprofile.py`）就是上面的三步程序，`unique_users` 用 list 判断"是否见过"：

```python
seen = []
for r in records:
    if r["user"] not in seen:   # list 的 in 是线性扫描
        seen.append(r["user"])

profiler = cProfile.Profile(); profiler.enable(); main(); profiler.disable()
pstats.Stats(profiler).strip_dirs().sort_stats("cumulative").print_stats(8)
```

```text
         386399 function calls in 1.610 seconds
   ncalls  tottime  percall  cumtime  percall filename:lineno(function)
        1    0.000    0.000    1.610    1.610 perf_cprofile.py:24(main)
        1    1.508    1.508    1.510    1.510 perf_cprofile.py:12(unique_users)
        1    0.023    0.023    0.092    0.092 perf_cprofile.py:7(load_records)
    ...
        1    0.000    0.000    0.007    0.007 perf_cprofile.py:20(mean_score)
```

`tottime` 是函数**自身**代码的时间，`cumtime` 还包含所有子调用。`main` 的 cumtime 1.61 s、tottime 0，它只是在调用别人；`unique_users` 的 tottime 1.508 s 占 94%，就是热点。`in seen` 是字节码操作而非函数调用，时间算在 `unique_users` 自己头上。不改代码也可以 `python -m cProfile -s cumulative script.py`。

cProfile 的局限：粒度只到函数。函数很长时，你知道慢在这个函数里，但不知道是哪一行。

```quiz
单选：pstats 里函数 A 的 `cumtime` 很大、`tottime` 接近 0，最合理的解读是？
- [ ] A 本身是热点，优先优化 A 的代码
- [x] 时间几乎都在 A 调用的子函数里，往下找 `tottime` 大的函数
- [ ] 测量出错，tottime 不可能比 cumtime 小这么多
- [ ] A 被调用了很多次，每次都很快
> cumtime 大而 tottime 小说明 A 只是调度者，就像正文里的 `main`。
> 优化 A 自身几乎没收益；tottime 远小于 cumtime 很正常；调用次数要看 `ncalls`。
```

## line_profiler：定位到行

**line_profiler** 是第三方包（`pip install line_profiler`），对指定函数逐行计时：给函数加上 `@profile` 装饰器，用它自带的 `kernprof` 命令运行。它通过解释器的逐行跟踪钩子，在每行开始执行时记时间，所以只对加了装饰器的函数生效，其余代码不受影响。

用法：cProfile 先找出慢的函数，再给这个函数加 `@profile`，看是哪一行。

例子（`perf_line_profiler.py`）：同一个 `unique_users`，拆成多行。`profile` 由 kernprof 注入到 builtins，脚本里留一个兜底，直接 `python` 运行也不报错：

```python
try:
    profile
except NameError:
    def profile(f):   # 不经 kernprof 运行时退化为空装饰器
        return f

@profile
def unique_users(records):
    seen = []
    count = 0
    for r in records:
        user = r["user"]
        if user not in seen:
            seen.append(user)
        count += 1
    return seen
```

```bash
kernprof -l -v perf_line_profiler.py   # -l 逐行模式，-v 运行完直接打印结果
```

```text
Wrote profile results to 'perf_line_profiler.py.lprof'
Timer unit: 1e-06 s

Total time: 2.35533 s
File: perf_line_profiler.py
Function: unique_users at line 18

Line #      Hits         Time  Per Hit   % Time  Line Contents
==============================================================
    18                                           @profile
    19                                           def unique_users(records):
    20         1          1.0      1.0      0.0      seen = []
    21         1          0.0      0.0      0.0      count = 0
    22     50001      41699.0      0.8      1.8      for r in records:
    23     50000      33793.0      0.7      1.4          user = r["user"]
    24     50000    2242382.0     44.8     95.2          if user not in seen:  # 怀疑对象：list 的 in 是线性扫描
    25      5000       2460.0      0.5      0.1              seen.append(user)
    26     50000      34996.0      0.7      1.5          count += 1
    27         1          3.0      3.0      0.0      return seen
```

各列含义：`Hits` 是这行执行了几次，`Time` 是总耗时（单位见 `Timer unit`，这里是微秒），`Per Hit` 是平均每次，`% Time` 是占整个函数的比例。第 24 行 `in seen` 占 95.2%，每次 44.8 微秒，其他行每次不到 1 微秒：证据直接指向 list 的线性查找。`for` 那行 Hits 是 50001，多出的 1 次是最后一次判断"没有下一个元素了"。

常见坑：

- **开销大**：每执行一行都要记录。这个函数不开 profiler 时约 1.27 s，kernprof 下总计 2.36 s。比较各行的**相对比例**有意义，绝对时间偏大。
- 只有加了 `@profile` 的函数才被逐行统计，被它调用的函数整体算在调用那一行里。
- 结果同时存成 `脚本名.lprof`，之后可用 `python -m line_profiler 脚本名.lprof` 再看。

```quiz
单选：line_profiler 输出里某一行 `Hits` 是 50000、`Per Hit` 是 44.8、`% Time` 是 95.2，其他行 `Per Hit` 都不到 1。最合理的结论是？
- [ ] 这一行执行次数最多，所以最慢；减少循环次数即可
- [x] 这一行每次执行本身就很贵，应检查它做的操作（比如线性查找）
- [ ] 这是 profiler 自身的开销，真实程序里这一行不慢
- [ ] 这一行的时间包含了整个函数的子调用，不代表它自己
> 其他行的 Hits 也是 50000，但每次不到 1 微秒；差别在每次的成本，说明这一行的操作本身慢，正文里就是 list 的 `in`。
> profiler 开销对每行都差不多，不会只集中在一行；line_profiler 是按行计时，不是 cProfile 的 cumtime 概念。
```

## py-spy：对运行中的进程采样

cProfile 要在程序里启用，且记录开销会拖慢程序：`unique_users` 不开 profiler 时 1.27 s，开了是 1.51 s。

**py-spy** 是**采样式** profiler（sampling profiler）：在进程外按固定频率（默认每秒 100 次）读目标进程的调用栈，统计哪些函数出现最多。某函数出现在 30% 的样本里，就估计它占 30% 的时间。目标不用改代码、基本不被拖慢，可用于跑着的训练任务或线上服务：

```bash
py-spy record -o profile.svg --pid 12345        # 采样并生成火焰图
py-spy record -o profile.svg -- python train.py # 由 py-spy 启动程序并采样
py-spy top --pid 12345                          # 实时显示最热的函数
py-spy dump --pid 12345                         # 打印此刻各线程调用栈，查卡死
```

**火焰图**（flame graph）里每个横条是一个函数，宽度是它在采样中出现的比例，上层被下层调用，最宽的就是热点。

macOS 上读其他进程的内存需要 root。本机用 py-spy 0.4.2 对 `perf_pyspy_target.py` 试过 `record -- python ...` 和 `dump --pid`，都只得到：

```text
This program requires root on OSX.
Try running again with elevated permissions by going 'sudo !!'
```

所以 macOS 上要加 `sudo`（这里没有展示其输出）。Linux 上能否免 sudo 取决于 `ptrace` 权限设置；Docker 里要给容器加 `SYS_PTRACE`。

```quiz
多选：关于 cProfile 和 py-spy，哪些说法正确？
- [x] cProfile 记录每一次调用，自身开销会拖慢被测程序
- [x] py-spy 可以附加到已在运行、没改过代码的进程上
- [ ] py-spy 会让程序慢好几倍，只能在测试环境用
- [x] `py-spy dump` 适合查看卡住的程序此刻停在哪一行
- [ ] cProfile 的结果是采样估计，不如 py-spy 精确
> cProfile 每次调用都记录，所以会拖慢程序。py-spy 可以 `--pid` 附加到运行中的进程，`dump` 打印当前调用栈。
> py-spy 在进程外采样，影响很小，所以能用在线上；cProfile 是精确记录，py-spy 才是采样估计。
```

## tracemalloc：内存花在哪

时间之外，另一类问题是内存：程序占用越来越多（泄漏），或者峰值太高被系统杀掉（OOM）。**tracemalloc** 是标准库的内存分配追踪器。

**怎么工作**：`tracemalloc.start()` 之后，Python 的内存分配器每分配一块内存，都把"这块多大、在哪个调用栈分配的"记下来；内存释放时删掉记录。于是任何时刻都能知道"现在还活着的内存是哪些代码行分配的"。`start(n)` 的 n 是每次分配保存几层调用栈帧，默认 1。`start()` 之前分配的内存看不到。

核心 API：

| API | 作用 |
| --- | --- |
| `get_traced_memory()` | 返回 `(current, peak)`：当前被追踪的字节数、自 start（或上次 `reset_peak()`）以来的最高值 |
| `reset_peak()` | 把 peak 重置为当前值，用来单独测某一段代码的峰值 |
| `take_snapshot()` | 拍下此刻所有存活分配的快照 |
| `snapshot.statistics("lineno")` | 按源码行汇总，从大到小排序；`"traceback"` 按完整调用栈汇总 |
| `after.compare_to(before, "lineno")` | 两个快照相减，按增长量排序 |

例子（`perf_tracemalloc.py`）分三段。

**1) 当前 vs 峰值**：对 100 万个数求和，一次先建出 list，一次用生成器：

```python
tracemalloc.start(5)

tracemalloc.reset_peak()
total = sum([x * 2 for x in range(1_000_000)])   # 先建出完整 list
cur, peak = tracemalloc.get_traced_memory()

tracemalloc.reset_peak()
total = sum(x * 2 for x in range(1_000_000))     # 一次只产出一个元素
cur, peak = tracemalloc.get_traced_memory()
```

```text
list 推导式求和   current       0.0 KiB  peak   39496.7 KiB
生成器表达式求和 current       0.2 KiB  peak       0.6 KiB
```

两种写法结束后 current 都接近 0（临时 list 已释放），但 list 版本的峰值约 38.6 MiB：100 万个指针约 8 MB，加上 100 万个 int 对象各约 32 字节。只看"跑完占多少"会漏掉峰值，而 OOM 是由峰值决定的。生成器的原理见 [[05 Learning/01 CS 基础/AI Infra 前置知识/02 · Python 迭代器与生成器|迭代器与生成器]]。

**2) 哪一行占得多**：分配 20 万个字符串和一个 100 万元素的 numpy 数组，拍快照：

```python
names = [f"user-{i}" for i in range(200_000)]
arr = np.ones(1_000_000)
snap = tracemalloc.take_snapshot()
for stat in snap.statistics("lineno")[:3]:
    print(stat)
```

```text
--- top 3（按行）---
/Users/liangyue/02_Projects/notes-site/examples/python/perf_tracemalloc.py:26: size=11.4 MiB, count=200001, average=60 B
/Users/liangyue/02_Projects/notes-site/examples/.venv/lib/python3.12/site-packages/numpy/_core/numeric.py:232: size=7813 KiB, count=2, average=3906 KiB
/Users/liangyue/02_Projects/notes-site/examples/python/perf_tracemalloc.py:22: size=163 B, count=2, average=82 B
--- numpy 那条的调用栈 ---
  File "/Users/liangyue/02_Projects/notes-site/examples/python/perf_tracemalloc.py", line 27
    arr = np.ones(1_000_000)  # numpy 把数据缓冲区的分配报告给 tracemalloc，所以也能看到
  File "/Users/liangyue/02_Projects/notes-site/examples/.venv/lib/python3.12/site-packages/numpy/_core/numeric.py", line 232
    a = empty(shape, dtype, order, device=device)
```

每行给出 `size`（这行分配、仍存活的总字节）、`count`（块数）、`average`（平均每块）。第 26 行 20 万个短字符串共 11.4 MiB，平均 60 B，其中大部分是 str 对象头而不是字符本身。

第二条记在 numpy 自己的 `numeric.py:232` 上，因为 `"lineno"` 只按**最内层一帧**归类，`np.ones` 内部调用 `empty` 才真正分配。要知道是谁调用的，用 `start(n)` 保存多层帧，再按 `"traceback"` 汇总，调用栈里就能看到是本脚本第 27 行。

**3) 找泄漏**：模拟一个只进不出的缓存，处理 5000 个请求前后各拍一张快照：

```python
cache = {}
def handle(req_id):
    cache[req_id] = bytes(1000)    # 每个请求留一份，从不清理

before = tracemalloc.take_snapshot()
for i in range(5000):
    handle(i)
after = tracemalloc.take_snapshot()
for stat in after.compare_to(before, "lineno")[:3]:
    print(stat)
```

```text
--- compare_to top 3 ---
/Users/liangyue/02_Projects/notes-site/examples/python/perf_tracemalloc.py:44: size=5188 KiB (+5188 KiB), count=5001 (+5001), average=1062 B
/Users/liangyue/02_Projects/notes-site/examples/python/perf_tracemalloc.py:48: size=148 KiB (+148 KiB), count=4743 (+4743), average=32 B
/Users/liangyue/.local/share/uv/python/cpython-3.12.12-macos-aarch64-none/lib/python3.12/tracemalloc.py:560: size=672 B (+360 B), count=5 (+3), average=134 B
```

括号里是相对 `before` 的增量。第 44 行（`cache[req_id] = bytes(1000)`）增加了 5000 多块、约 5 MiB，就是泄漏点；第 48 行是 `for i in range(5000)` 产生的 int，它们作为 dict 的 key 被缓存留住了，所以也没释放。第三条是 tracemalloc 自己拍快照的少量开销，可以用 `snapshot.filter_traces` 排除。实际排查时，在服务运行一段时间前后各拍一张快照，增长最多的行就是嫌疑对象。

常见坑：

- **看不到不经 Python 分配器的内存**。numpy 主动把数据缓冲区报告给 tracemalloc，所以能看到；PyTorch 的 CPU tensor 由 C++ 自己分配，tracemalloc 看不见。例子（`perf_tracemalloc_torch.py`，用装了 torch 的环境运行）：

  ```text
  tensor 实际大小     381 MiB
  tracemalloc current 0.00 MiB
  进程峰值 RSS 增长   374 MiB
  ```

  进程真实占用涨了约 374 MiB，tracemalloc 只看到 0。这时看进程级指标：`resource.getrusage(resource.RUSAGE_SELF).ru_maxrss`（峰值常驻内存，macOS 单位是字节、Linux 是 KB），或 `psutil`、`top`；GPU 显存用 `torch.cuda.memory_allocated()` / `max_memory_allocated()`。
- **字面量不会每次分配**：`b"x" * 1000` 这种表达式在编译期就算成常量，循环里反复执行也只有一份，写测试例子时会误以为"没泄漏"。脚本里因此用 `bytes(1000)`。
- 追踪本身有开销：每次分配都要记调用栈，分配密集的代码会明显变慢、内存也会增加，`start(n)` 的 n 越大越明显。只在排查时打开。

```quiz
单选：服务跑了一小时内存一直涨。想用 tracemalloc 找出原因，最直接的做法是？
- [ ] 只调用一次 `get_traced_memory()`，看 peak 是多少
- [x] 间隔一段时间拍两张快照，用 `compare_to` 看哪些行增长最多
- [ ] 用 `statistics("lineno")` 看此刻占用最大的那一行，它一定就是泄漏点
- [ ] 用 cProfile 看哪个函数调用次数最多
> 泄漏的特征是持续增长，`compare_to` 直接给出两个时刻之间每行的增量，正文里缓存那一行增长了约 5 MiB。
> peak 只说明最高点，不说明谁在涨；此刻占用最大的可能是启动时一次性加载的正常数据；cProfile 测时间，不测内存。
```

```quiz
多选：哪些情况下 tracemalloc 报告的内存会明显少于进程实际占用？
- [x] 内存是在 `tracemalloc.start()` 之前分配的
- [x] 内存来自 PyTorch CPU tensor 这类由 C++ 直接分配的缓冲区
- [ ] 内存来自 `np.ones` 创建的大数组
- [ ] 内存来自一个包含 100 万个 int 的 list
> tracemalloc 只追踪 start 之后、经过 Python 分配器或主动报告给它的分配；torch tensor 不在其中，正文例子里进程涨了约 374 MiB 而 tracemalloc 显示 0。
> numpy 会把数据缓冲区报告给 tracemalloc，所以能看到；list 和 int 都是普通 Python 对象，完整可见。
```

## 优化优先级

找到热点后，按收益从大到小考虑：

1. **算法**：降复杂度，如 O(n²) 换成 O(n log n)。
2. **数据结构**：同样的算法，换更合适的容器。
3. **向量化**（vectorization）：逐元素的 Python 循环改成 numpy 整数组操作，循环在 C 里跑。
4. **换实现**：C 扩展、Cython、numba 或现成的高性能库。

前两步通常改动最小、收益最大。把 `seen` 从 list 换成 set（`perf_cprofile_fixed.py`），`in` 从线性扫描变成平均 O(1) 的哈希查找：

```text
unique_users        1.2687 s   结果数 5000
unique_users_set    0.0028 s   结果数 5000
```

快了约 450 倍，只改了一个容器。原因：5 万条记录、5000 个不同用户，list 版本每次 `in` 平均要比较几千次；set 对元素求哈希，直接定位到桶，平均比较 1 次左右。

第 3 步的例子（`perf_loop_vs_numpy.py`）：计算 100 万个二维点到原点的平均距离。

```python
def py_loop():
    total = 0.0
    for x, y in zip(xs, ys):   # 每个元素都要解释字节码、创建 float 对象
        total += math.sqrt(x * x + y * y)
    return total / N
def np_vec():
    return float(np.sqrt(xs_np*xs_np + ys_np*ys_np).mean())
assert abs(py_loop() - np_vec()) < 1e-9   # 先确认结果一致，再比速度
```

```text
纯 Python 循环     65.94 ms
numpy 向量化        1.85 ms
倍数                35.6x
```

快了约 36 倍，差距来自解释器开销：Python 循环每个元素都要执行字节码、创建 float 对象，numpy 在 C 里对连续内存做紧凑循环。向量化的代价是中间数组：`xs_np*xs_np` 等每一步都会生成一个 100 万元素的临时数组，内存峰值比循环版本高，可以用上一节的 tracemalloc 量出来。

```quiz
单选：热点是一个在 list 里反复做 `x in lst` 的函数，最先该试哪种优化？
- [ ] 用 Cython 重写
- [ ] 换成 numpy 数组做向量化比较
- [x] 换成 set，查找从线性扫描变成哈希查找
- [ ] 开多线程，分段并行查找
> 这是数据结构问题，换 set 改动小，正文快了约 450 倍，应排在向量化和换实现之前。
> Cython 和 numpy 只让线性扫描更快，复杂度不变；纯 Python 查找受 GIL 限制，多线程不会更快。
```

## 联系：GPU 计时要 synchronize

GPU 上执行 `a @ b` 时，Python 只把 kernel（在 GPU 上运行的函数）放进 CUDA 执行队列就返回，GPU 在后台异步执行。照测 CPU 的写法，测到的只是"提交"时间。

正确写法是计时前后都调用 `torch.cuda.synchronize()`，阻塞 CPU 直到队列里的 kernel 全部执行完。下面摘自 `perf_cuda_timing.py`；本机没有 CUDA，脚本只打印"跳过 GPU 计时"，这里不给 GPU 数字：

```python
def time_matmul_right(a, b, warmup=3, iters=10):
    for _ in range(warmup):
        a @ b                      # 首次调用有 cuBLAS 初始化、显存分配
    torch.cuda.synchronize()       # 等预热的 kernel 结束再计时
    t0 = time.perf_counter()
    for _ in range(iters):
        a @ b
    torch.cuda.synchronize()       # 等 kernel 真正执行完
    return (time.perf_counter() - t0) / iters
```

也可以用 `torch.cuda.Event` 在 GPU 时间线上打点（脚本里的 `time_matmul_events`）。另外，`.item()`、`.cpu()`、`print(tensor)` 会隐式同步，profile 时某行格外慢，可能是在等前面的 kernel。同理，用 cProfile、line_profiler 分析 GPU 代码时，时间会算在"发生同步的那一行"而不是真正慢的 kernel 上。

```quiz
单选：GPU 上计时 `a @ b` 没调用 `torch.cuda.synchronize()`，测到 0.02 ms。这个数字代表什么？
- [ ] 矩阵乘法的真实耗时
- [x] 大概只是 CPU 把 kernel 放进队列的时间，GPU 可能还没算完
- [ ] 含预热在内的平均耗时
- [ ] 数据从 CPU 拷到 GPU 的时间
> `a @ b` 提交后立即返回，计时结束时 GPU 可能还在算，测到的主要是提交开销。
> 不同步就测不到真实计算时间；单次计时不含预热；`a`、`b` 已在 GPU 上，没有 CPU 到 GPU 的拷贝。
```

## 自测题

> [!question]- 为什么计时用 `time.perf_counter()` 而不是 `time.time()`？
> `perf_counter` 是单调递增的高精度时钟，专为测间隔；`time.time()` 是墙上时钟，系统校时会让它跳变。

> [!question]- 为什么 cProfile 下测到的耗时比不开 profiler 时长？这对 py-spy 意味着什么？
> cProfile 每次调用和返回都要记录，开销算进了耗时（1.27 s 变 1.51 s）。py-spy 在进程外定期采样，不改变程序执行，开销很小。

> [!question]- GPU 计时的正确写法需要哪几步？
> 预热排除初始化开销；计时前 `torch.cuda.synchronize()` 等之前的 kernel 结束；循环多次；结束前再 `synchronize()` 后读时间。也可用 `torch.cuda.Event` 打点。

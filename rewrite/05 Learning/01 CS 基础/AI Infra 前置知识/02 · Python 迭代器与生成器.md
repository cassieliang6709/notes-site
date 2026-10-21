---
title: Python 迭代器与生成器
description: 迭代协议、yield/send、itertools、生成器关闭与流式数据处理
updated: 2026-10-22
tags:
  - Python
  - AI-Infra
  - PyTorch
---

# Python 迭代器与生成器

> **前置知识**：`for` 循环、函数、类、`try` / `except` / `finally`；对象与引用见 [[05 Learning/01 CS 基础/AI Infra 前置知识/01 · Python 名字、对象与引用|名字、对象与引用]]。

> [!abstract] 要点
> - `for x in obj` = `iter(obj)` 拿迭代器 + 反复 `next()` + 捕获 `StopIteration`。迭代器只能走一遍，可迭代对象（如 list）每次 `iter()` 给新游标
> - 含 `yield` 的函数调用时只返回生成器；生成器保存一个暂停的帧，每次 `next()` / `send(v)` 从暂停处跑到下一个 `yield`
> - 生成器是惰性的：内存和序列长度无关，能表示无限序列；代价是计算和副作用被推迟到消费时
> - 没耗尽的生成器，其 `finally` 要等 `close()`（显式调用或被垃圾回收）才执行；需要及时清理就显式关闭
> - `itertools` 提供现成的惰性积木：`islice`、`chain`、`groupby`（只合并相邻项）、`accumulate`、`batched`

例子脚本在 `examples/python/02_iterators/`，文中输出都是实际运行结果（Python 3.12）。

## 1. 迭代协议

- **可迭代对象**（iterable）：实现 `__iter__`，能用 `iter(x)` 拿到迭代器。list、dict、str、文件、`range` 都是。
- **迭代器**（iterator）：实现 `__next__`，每次 `next(it)` 返回下一个值，没有了就抛 `StopIteration`。它是记着"读到哪了"的游标。按约定迭代器也实现 `__iter__` 并返回自己，所以迭代器也能直接放进 `for`。

为什么拆成两个角色：数据（list）和遍历进度（游标）分开，同一个 list 就能同时被多个循环独立遍历，各自记各自的位置；而文件、网络流这类只能读一遍的数据，直接做成迭代器即可。

```python
nums = [10, 20]
it = iter(nums)            # 调用 nums.__iter__()，拿到一个"游标"对象
print(next(it), next(it))  # 调用 it.__next__()
try:
    next(it)
except StopIteration:
    print("StopIteration: 取完了")

class Countdown:
    def __init__(self, n):
        self.n = n
    def __iter__(self):
        return self        # 迭代器自己就是可迭代对象
    def __next__(self):
        if self.n <= 0:
            raise StopIteration
        self.n -= 1
        return self.n + 1

c = Countdown(3)
print(list(c))
print(list(c))             # 游标已走到底，第二次什么也拿不到
```

```text
10 20
StopIteration: 取完了
[3, 2, 1]
[]
```

`for x in obj` 展开就是：

```python
_it = iter(obj)
while True:
    try:
        x = next(_it)
    except StopIteration:
        break
    ...  # 循环体
```

list 不是迭代器，每次 `iter(nums)` 都给一个新游标，所以能反复遍历；`Countdown` 的 `__iter__` 返回自己，只能走一遍。判断一个对象是不是"一次性"的：`iter(x) is x` 为 `True` 就是迭代器。`list(...)`、`sum(...)`、`max(...)`、`in` 都会消费迭代器（见第 5 节的坑 3）。

```quiz
单选：`for x in obj:` 开始时，Python 首先做什么？
- [ ] 直接反复调用 `obj.__next__()`
- [x] 调用 `iter(obj)` 拿到迭代器，再反复对它调用 `next()`，直到 `StopIteration`
- [ ] 先把 `obj` 转成 list，再按下标取
> `for` 先调用 `obj.__iter__()` 拿迭代器，再循环调用它的 `__next__()`，遇到 `StopIteration` 结束。
> list 自己没有 `__next__`，所以不是"直接调用 `obj.__next__()`"；也不会先转成 list，否则无限序列和大文件都没法遍历。
```

## 2. 生成器函数与 `yield`

手写 `__next__` 要自己把状态存在属性里。**生成器函数**让 Python 代劳：函数体里只要出现 `yield`，调用它就不执行函数体，而是返回一个**生成器对象**（一种迭代器）。每次 `next()`，函数从上次暂停处跑到下一个 `yield`，交出值后再暂停，局部变量都保留着。函数体跑完（或 `return`）时抛 `StopIteration`。

```python
def countdown(n):
    print("  [开始执行函数体]")
    while n > 0:
        yield n            # 交出一个值并暂停，局部变量 n 保留在帧里
        print(f"  [从 yield {n} 恢复]")
        n -= 1
    print("  [函数体结束 -> StopIteration]")

g = countdown(2)
print("调用后拿到:", type(g).__name__)   # 函数体一行都还没跑
print("next ->", next(g))
print("next ->", next(g))
print("剩下的:", list(g))
```

```text
调用后拿到: generator
  [开始执行函数体]
next -> 2
  [从 yield 2 恢复]
next -> 1
  [从 yield 1 恢复]
  [函数体结束 -> StopIteration]
剩下的: []
```

**怎么做到暂停的**：普通函数调用时创建一个**帧**（frame，存局部变量和"执行到哪一条指令"），返回时帧销毁。生成器把帧存在生成器对象里（`gi_frame`），`yield` 时只是让出控制权，帧不销毁；下次 `next()` 把这个帧接着往下执行。帧在堆上，所以生成器可以暂停任意久、在任意地方恢复。

```python
def countdown(n):
    while n > 0:
        yield n
        n -= 1

g = countdown(3)
# 生成器对象持有一个帧（frame）：局部变量 + 下一条要执行的位置
print("创建后 局部变量:", g.gi_frame.f_locals, "| 停在第", g.gi_frame.f_lineno, "行（def 那行，函数体还没开始）")
next(g)
print("第 1 次 next 后:", g.gi_frame.f_locals, "| 停在第", g.gi_frame.f_lineno, "行")
next(g)
print("第 2 次 next 后:", g.gi_frame.f_locals, "| 停在第", g.gi_frame.f_lineno, "行")
list(g)
print("耗尽后 gi_frame:", g.gi_frame)   # 帧被释放，局部变量也随之释放
print("iter(g) is g:", iter(g) is g)   # 生成器的 __iter__ 返回自己，所以只能走一遍
```

```text
创建后 局部变量: {'n': 3} | 停在第 1 行（def 那行，函数体还没开始）
第 1 次 next 后: {'n': 3} | 停在第 3 行
第 2 次 next 后: {'n': 2} | 停在第 3 行
耗尽后 gi_frame: None
iter(g) is g: True
```

两次 `next` 后都停在第 3 行（`yield n`），`n` 从 3 变成 2；耗尽后帧被释放（`gi_frame` 为 `None`）。生成器的 `__iter__` 返回自己，这就是它只能遍历一遍的原因。

## 3. 生成器的状态与 `send()`

`yield` 不只是语句，还是**表达式**：`x = yield v` 先把 `v` 交给调用方并暂停；恢复时，调用方通过 `g.send(value)` 传入的值成为这个表达式的结果，赋给 `x`。`next(g)` 等价于 `g.send(None)`。这样生成器就能双向通信：每一步既产出值，也接收输入。

生成器在任何时刻处于四种状态之一，用 `inspect.getgeneratorstate(g)` 查看：

| 状态 | 含义 | 能做什么 |
|---|---|---|
| `GEN_CREATED` | 刚创建，函数体一行没跑 | `next(g)` 或 `send(None)` 启动；`send(非 None)` 报错 |
| `GEN_RUNNING` | 正在执行函数体 | 只有生成器自己内部能观察到这个状态 |
| `GEN_SUSPENDED` | 停在某个 `yield` | `next` / `send` / `throw` / `close` |
| `GEN_CLOSED` | 已结束（跑完、`return`、抛异常或被 `close()`） | 再 `next` 只会得到 `StopIteration` |

```python
import inspect

def running_avg():
    total, n = 0.0, 0
    avg = None
    while True:
        x = yield avg          # yield 既交出 avg，又在恢复时接收 send() 传进来的值
        total += x
        n += 1
        avg = total / n

g = running_avg()
print("1.", inspect.getgeneratorstate(g))
try:
    g.send(10)                 # 函数体还没跑到任何 yield，没有地方接收这个值
except TypeError as e:
    print("   TypeError:", e)

print("   预激 next(g) ->", next(g))   # 跑到第一个 yield 停下，才能接收 send
print("2.", inspect.getgeneratorstate(g))
print("   send(10) ->", g.send(10))
print("   send(20) ->", g.send(20))
print("   send(60) ->", g.send(60))
g.close()
print("3.", inspect.getgeneratorstate(g))

def watch():
    print("   [函数体内] 状态:", inspect.getgeneratorstate(w))
    yield 1

w = watch()
next(w)                        # 函数体正在执行时，状态是 RUNNING
try:
    next(w)                    # 从 yield 1 恢复后函数体结束 -> StopIteration
except StopIteration:
    pass
print("4. 自然结束后:", inspect.getgeneratorstate(w))
```

```text
1. GEN_CREATED
   TypeError: can't send non-None value to a just-started generator
   预激 next(g) -> None
2. GEN_SUSPENDED
   send(10) -> 10.0
   send(20) -> 15.0
   send(60) -> 30.0
3. GEN_CLOSED
   [函数体内] 状态: GEN_RUNNING
4. 自然结束后: GEN_CLOSED
```

- **为什么要"预激"**（prime）：`GEN_CREATED` 状态下还没有执行到任何 `yield`，`send(10)` 的值没有表达式可以接收，所以 Python 直接报 `TypeError`。先 `next(g)` 让它跑到第一个 `yield` 停住，之后 `send` 的值才有去处。
- **一次 `send` 做了两件事**：把值送进当前暂停的 `yield` 表达式，然后继续跑到**下一个** `yield`，返回那里交出的值。所以 `send(10)` 的返回值已经是加上 10 之后的平均值。
- `g.throw(exc)` 在暂停处抛入一个异常，`g.close()` 抛入 `GeneratorExit`（第 8 节）。
- 应用：`send` 是 Python 协程的原型。`async def` 定义的原生协程和生成器共用这套暂停 / 恢复机制，asyncio 的事件循环就是靠对协程调用 `send(None)` 推动它前进的。日常写数据管道很少直接用 `send`，读框架源码时会遇到。

```quiz
单选：`running_avg` 预激之后，执行 `g.send(10)` 发生了什么？
- [ ] 只把 10 存进生成器，要再调用一次 `next(g)` 才能拿到平均值
- [x] 10 成为当前暂停处 `yield avg` 表达式的值赋给 `x`，生成器继续跑到下一个 `yield`，返回新的 `avg`
- [ ] 10 被当成这次 `yield` 交出的值直接返回给调用方
- [ ] 生成器从函数开头重新执行，用 10 作为初始值
> `send` 先恢复执行并把 10 作为 `yield` 表达式的结果，再一直跑到下一个 `yield`，返回那里交出的值，所以 `send(10)` 直接返回 `10.0`。
> 它不需要额外的 `next`；交出的值是 `avg` 而不是传入的 10；生成器从暂停处继续，不会重头执行，局部变量 `total`、`n` 都保留着。
```

```quiz
多选：关于生成器状态，哪些说法正确？
- [x] 刚调用 `running_avg()` 得到的生成器处于 `GEN_CREATED`，此时 `send(10)` 会抛 `TypeError`
- [x] `next(g)` 和 `g.send(None)` 效果相同
- [ ] 生成器自然跑完后回到 `GEN_CREATED`，可以重新开始
- [ ] 在外部调用 `inspect.getgeneratorstate(g)` 经常能看到 `GEN_RUNNING`
> 未启动时没有暂停中的 `yield` 来接收值，所以只能 `send(None)`，`next(g)` 就是 `send(None)`。
> 结束后状态是 `GEN_CLOSED`，不能重来，要重新调用生成器函数得到新对象；`GEN_RUNNING` 只在函数体执行期间存在，外部代码拿到控制权时生成器必然已经暂停或结束。
```

## 4. 惰性求值与内存

**惰性求值**（lazy evaluation）：不提前算出全部结果，有人要时才算下一个。对比两种求和写法的内存峰值：

```python
import tracemalloc

N = 1_000_000
tracemalloc.start()        # 只统计 Python 层的分配，足够比较两种写法
total = sum([i * i for i in range(N)])
_, peak_list = tracemalloc.get_traced_memory()
tracemalloc.stop()

tracemalloc.start()
total2 = sum(i * i for i in range(N))
_, peak_gen = tracemalloc.get_traced_memory()
tracemalloc.stop()

print("结果相同:", total == total2)
print(f"先建 list 再求和 峰值: {peak_list / 1e6:.1f} MB")
print(f"生成器边算边加 峰值: {peak_gen / 1e3:.1f} KB")
```

```text
结果相同: True
先建 list 再求和 峰值: 40.4 MB
生成器边算边加 峰值: 0.5 KB
```

list 要同时存一百万个 int 对象（`sys.getsizeof` 为 28 字节，内存分配器按 32 字节对齐）和指向它们的指针（每个 8 字节），峰值约 40 MB；生成器任意时刻只有当前这个值活着，`sum` 加完就丢，内存和 `N` 无关。几百 GB 的数据集只能这样流式处理。

代价：惰性把"什么时候真正执行"推迟到了消费时。生成器里的读文件、打印、抛异常，都发生在 `next()` 被调用的那一刻，而不是创建生成器时（见下一节的坑 1）。

## 5. 生成器表达式与无限序列

把列表推导式的 `[]` 换成 `()` 就是**生成器表达式**。它和生成器函数一样惰性，也一样只能遍历一次。作为函数唯一参数时可以省掉一层括号，如 `sum(x * x for x in xs)`。

```python
from itertools import count, islice

g = (x * 2 for x in range(4))
print(sum(g))
print(sum(g))              # 生成器只能遍历一次，第二次已经空了

# count() 是无限计数器；惰性求值让"无限"不成问题，被要值时才算下一个
evens = (n for n in count() if n % 2 == 0)
print(list(islice(evens, 3)))
```

```text
12
0
[0, 2, 4]
```

`islice(it, k)` 只取前 `k` 个；对无限生成器直接 `list()` 会停不下来。

```quiz
多选：关于 `g = (x * 2 for x in range(4))`，哪些说法正确？
- [x] 创建 `g` 时还没有计算任何 `x * 2`
- [ ] `g` 和 `[x * 2 for x in range(4)]` 一样可以反复 `sum()`，结果都是 12
- [x] 第一次 `sum(g)` 之后，`g` 已经被消耗完
- [ ] `len(g)` 返回 4
> 生成器表达式创建时不计算；`sum` 把它走到底，之后它就空了，第二次 `sum(g)` 得到 0。
> list 能反复遍历是因为每次 `iter()` 给新游标，生成器做不到。生成器也不知道自己多长，`len(g)` 会抛 `TypeError`。
```

惰性和"只能走一遍"带来三个常见坑：

```python
import os
import tempfile

path = os.path.join(tempfile.mkdtemp(), "data.txt")
with open(path, "w") as f:
    f.write("a\nb\nc\n")

# 坑 1：生成器表达式只在被消费时才读文件，此时 with 已经把文件关了
with open(path) as f:
    lines = (line.strip() for line in f)
try:
    print(list(lines))
except ValueError as e:
    print("ValueError:", e)

# 坑 2：生成器函数里漏出的 StopIteration 会被改写成 RuntimeError（PEP 479）
def first_of_each(groups):
    for g in groups:
        yield next(iter(g))     # 遇到空组时 next 抛 StopIteration
try:
    print(list(first_of_each([[1], [], [3]])))
except RuntimeError as e:
    print("RuntimeError:", e, "| 原因:", type(e.__cause__).__name__)

# 坑 3：迭代器传给多个消费者，后面的拿到的是剩下的
it = iter([3, 1, 2])
print("max:", max(it), "| 再 sorted:", sorted(it))
```

```text
ValueError: I/O operation on closed file.
RuntimeError: generator raised StopIteration | 原因: StopIteration
max: 3 | 再 sorted: []
```

1. **资源先关了**：生成器表达式在 `with` 里创建，但在 `with` 外才被消费，真正读文件时文件已关闭。要么在 `with` 里消费完，要么把 `open` 写进生成器函数内部，让文件的生命周期跟着生成器走。
2. **`StopIteration` 漏出来**：生成器内部如果有 `next()` 抛出的 `StopIteration` 没被捕获，旧版 Python 会把它当成"生成器正常结束"，悄悄截断输出。Python 3.7 起（PEP 479）改为抛 `RuntimeError`，原异常放在 `__cause__` 里。在生成器里调用 `next()` 要么用 `next(it, default)`，要么自己 `try` / `except StopIteration: return`。
3. **一个迭代器被多处消费**：`max(it)` 已把 `it` 走到底，`sorted(it)` 拿到空。需要多次使用就先 `list()` 存下来，或者用 `itertools.tee`。

## 6. `itertools` 常用工具

`itertools` 是标准库里的惰性迭代器工具箱，用 C 实现，接收任意可迭代对象、返回迭代器，可以像管道一样串起来，全程不建中间 list。

```python
from itertools import islice, chain, groupby, accumulate, batched, pairwise, tee
import operator

# islice：按位置切片，但只能往前走，不支持负数下标
it = iter(range(10))
print("islice(it, 3)     :", list(islice(it, 3)))
print("再 islice(it, 3)  :", list(islice(it, 3)))   # 接着上次的位置，不是从头
print("islice(.., 2, 8, 3):", list(islice(range(100), 2, 8, 3)))

# chain：把多个可迭代对象首尾相接，不拷贝
print("chain             :", list(chain([1, 2], (3,), "ab")))
shards = [[1, 2], [3], [4, 5]]
print("chain.from_iterable:", list(chain.from_iterable(shards)))  # 外层也可以是惰性的

# groupby：只合并"相邻"的相同 key
words = ["apple", "avocado", "banana", "apricot", "blueberry"]
print("groupby 未排序    :", [(k, list(g)) for k, g in groupby(words, key=lambda w: w[0])])
print("groupby 先排序    :", [(k, list(g)) for k, g in groupby(sorted(words), key=lambda w: w[0])])

# groupby 的组共享底层迭代器，跳到下一组后上一组就失效
groups = [(k, g) for k, g in groupby("aabbb")]
print("事后再读组        :", [(k, list(g)) for k, g in groups])

# accumulate：前缀和 / 前缀最大值
print("accumulate        :", list(accumulate([1, 2, 3, 4])))
print("accumulate max    :", list(accumulate([3, 1, 4, 1, 5], max)))
print("accumulate mul    :", list(accumulate([1, 2, 3, 4], operator.mul, initial=10)))

# batched（3.12+）：每 n 个一组，最后一组可以不满
print("batched           :", list(batched(range(7), 3)))

# pairwise（3.10+）：相邻两两配对
print("pairwise          :", list(pairwise([1, 4, 9, 16])))

# tee：一个迭代器分成多个独立游标，代价是缓存还没被所有分支读过的元素
a, b = tee(iter([1, 2, 3]))
print("tee               :", list(a), list(b))
```

```text
islice(it, 3)     : [0, 1, 2]
再 islice(it, 3)  : [3, 4, 5]
islice(.., 2, 8, 3): [2, 5]
chain             : [1, 2, 3, 'a', 'b']
chain.from_iterable: [1, 2, 3, 4, 5]
groupby 未排序    : [('a', ['apple', 'avocado']), ('b', ['banana']), ('a', ['apricot']), ('b', ['blueberry'])]
groupby 先排序    : [('a', ['apple', 'apricot', 'avocado']), ('b', ['banana', 'blueberry'])]
事后再读组        : [('a', []), ('b', [])]
accumulate        : [1, 3, 6, 10]
accumulate max    : [3, 3, 4, 4, 5]
accumulate mul    : [10, 10, 20, 60, 240]
batched           : [(0, 1, 2), (3, 4, 5), (6,)]
pairwise          : [(1, 4), (4, 9), (9, 16)]
tee               : [1, 2, 3] [1, 2, 3]
```

| 工具 | 作用 | 机制与坑 |
|---|---|---|
| `islice(it, stop)` / `islice(it, start, stop, step)` | 对任意迭代器按位置切片 | 只能往前走，不支持负数；跳过的元素也要逐个 `next()` 掉，`islice(it, 10**9, None)` 不是 O(1)。对同一个迭代器再次 `islice` 接着上次的位置 |
| `chain(a, b, ...)` / `chain.from_iterable(xs)` | 首尾相接 | 不拷贝，用完 `a` 再开始取 `b`；`from_iterable` 的外层也是惰性的，适合"很多分片文件逐个读" |
| `groupby(it, key)` | 把**相邻**且 key 相同的元素分成一组 | 不会全局归类，想按 key 全局分组要先按同一个 key 排序；各组共享底层迭代器，前进到下一组后，上一组就不能再读，需要就立刻 `list(g)` |
| `accumulate(it, func=add, initial=None)` | 前缀和 / 前缀最大值等累积结果 | 第 `i` 个输出 = `func(第 i-1 个输出, 第 i 个输入)`；给了 `initial` 输出会多一个 |
| `batched(it, n)` | 每 `n` 个打成一个 tuple | Python 3.12 新增；最后一组可能不满 `n`。数据预处理里分批调用 tokenizer、分批写盘常用 |
| `pairwise(it)` | 相邻两两配对 | Python 3.10 新增；`n` 个元素给出 `n-1` 对，算差分、相邻 token 对时用 |
| `tee(it, n=2)` | 一个迭代器分成 `n` 个独立游标 | 内部缓存"还没被所有分支读过"的元素；一个分支跑得远远领先时，缓存会接近整个序列。用了 `tee` 之后不要再直接动原迭代器 |
| `count`、`cycle`、`repeat` | 无限序列 | 一定要配 `islice`、`zip` 或 `break` 限制长度 |
| `zip_longest`、`product`、`permutations`、`combinations` | 对齐 / 组合 | `zip` 在最短的耗尽时停止，需要补齐用 `zip_longest(..., fillvalue=)` |

例子：把多个分片文件串起来、去掉空行、每 3 行一批，可以写成 `batched(filter(None, chain.from_iterable(files)), 3)`，内存里任何时刻只有一批。

```quiz
单选：`groupby(["apple", "avocado", "banana", "apricot"], key=lambda w: w[0])` 会产生几组？
- [ ] 2 组：`a` 一组、`b` 一组
- [x] 3 组：`a`、`b`、`a`
- [ ] 4 组：每个元素各自一组
> `groupby` 只合并**相邻**的相同 key，`apricot` 和前面的 `a` 组之间隔着 `banana`，于是另起一组。
> 想要全局按首字母分成 2 组，要先用同一个 key 排序；也不是每个元素一组，`apple` 和 `avocado` 相邻且 key 相同，会合并。
```

```quiz
多选：下面哪些说法正确？
- [x] `list(batched(range(7), 3))` 的最后一组是 `(6,)`
- [x] 对同一个迭代器连续两次 `islice(it, 3)`，第二次拿到的是第 4 到第 6 个元素
- [ ] `chain(a, b)` 会先把 `a` 和 `b` 拷贝到一个新 list 里
- [ ] `islice` 支持 `islice(it, -3, None)` 取最后 3 个
> `batched` 最后一组可以不满；`islice` 从迭代器当前位置往后取，迭代器不会回到开头。
> `chain` 是惰性的，不拷贝；迭代器不知道自己多长，`islice` 不支持负数，取最后 n 个可用 `collections.deque(it, maxlen=n)`。
```

## 7. `yield from`

`yield from sub` 等价于"把 `sub` 产出的每个值原样 `yield` 出去"，适合递归或拆分大生成器。它还能拿到子生成器 `return` 的值。

```python
def flatten(xs):
    for x in xs:
        if isinstance(x, list):
            yield from flatten(x)  # 把子生成器产出的每个值原样转交给调用方
        else:
            yield x

print(list(flatten([1, [2, [3, 4]], 5])))

def sub():
    yield "a"
    yield "b"
    return "sub 的返回值"    # 生成器的 return 值装在 StopIteration 里

def outer():
    result = yield from sub()  # yield from 会帮我们取出那个返回值
    print("outer 收到:", result)
    yield "c"

print(list(outer()))
```

```text
[1, 2, 3, 4, 5]
outer 收到: sub 的返回值
['a', 'b', 'c']
```

机制：生成器里的 `return v` 会变成 `raise StopIteration(v)`，`v` 存在异常的 `.value` 上；`yield from` 捕获这个 `StopIteration` 并把 `.value` 作为表达式的值。它比手写 `for x in sub(): yield x` 多做的事情是：外部对 `outer` 调用的 `send()`、`throw()`、`close()` 会原样转发给当前的子生成器，所以第 3 节的双向通信能穿过多层生成器。

```quiz
单选：`outer` 里 `result = yield from sub()` 执行完后，`result` 是什么？
- [ ] `sub` 产出的最后一个值 `"b"`
- [x] `sub` 的 `return` 值 `"sub 的返回值"`
- [ ] 由 `"a"`、`"b"` 组成的 list
> `yield from` 表达式的值就是子生成器 `return` 的值，Python 从 `StopIteration` 里取出它。
> `"a"`、`"b"` 已被逐个转交给 `outer` 的调用方（所以 `list(outer())` 里有它们），不会被收集起来赋给 `result`。
```

## 8. 关闭生成器：`close()`、`GeneratorExit` 与 `finally`

生成器常在 `try` / `finally` 或 `with` 里持有资源（文件、网络连接、显存缓存）。如果调用方中途不要了，`finally` 什么时候执行？

- `g.close()` 在生成器暂停的那个 `yield` 处抛入 **`GeneratorExit`** 异常。它继承自 `BaseException`（不是 `Exception`），所以 `except Exception` 不会误抓它。异常沿着函数体往外传，途经的 `except GeneratorExit` 和 `finally` 依次执行，生成器进入 `GEN_CLOSED`。
- 生成器对象被垃圾回收时，Python 会自动调用 `close()`。CPython 用引用计数，最后一个引用消失时立即回收，所以表现得很及时；但如果生成器在引用环里，或在 PyPy 等其他实现上，回收时间不确定。
- `for` 循环 `break` 本身**不会**关闭生成器，只是不再调用 `next()`。生成器还被某个名字引用时，`finally` 就一直不执行。
- 处理 `GeneratorExit` 时只能 `raise` 或 `return` 结束；如果又 `yield` 了一个值，`close()` 会抛 `RuntimeError: generator ignored GeneratorExit`。
- 从没启动过（`GEN_CREATED`）的生成器被 `close()`，函数体根本没进入，`try` / `finally` 都不会执行。

```python
def reader(name):
    print(f"  [{name}] 打开资源")
    try:
        for i in range(5):
            yield i
    except GeneratorExit:
        print(f"  [{name}] 收到 GeneratorExit")
        raise                   # 必须让它继续传出去（或直接 return），不能再 yield
    finally:
        print(f"  [{name}] finally：释放资源")

print("1) 手动 close()")
g = reader("A")
print("  next ->", next(g))
g.close()                       # 在暂停处抛入 GeneratorExit
print("  close 之后")

print("2) for 循环里 break，但名字还引用着生成器")
g = reader("B")
for x in g:
    if x == 1:
        break
print("  break 之后（finally 还没执行）")
del g                           # CPython 引用计数归零 -> 自动调 close()
print("  del 之后")

print("3) 直接在 for 里创建，break 后没有别的引用")
for x in reader("C"):
    if x == 0:
        break
print("  循环结束")

print("4) 从没 next 过的生成器")
g = reader("D")
g.close()                       # 函数体没开始执行，try 根本没进去
print("  close 后什么也没打印")

print("5) 吞掉 GeneratorExit 后继续 yield")
def stubborn():
    try:
        yield 1
    except GeneratorExit:
        yield 2                 # 错误示范
s = stubborn()
next(s)
try:
    s.close()
except RuntimeError as e:
    print("  RuntimeError:", e)
```

```text
1) 手动 close()
  [A] 打开资源
  next -> 0
  [A] 收到 GeneratorExit
  [A] finally：释放资源
  close 之后
2) for 循环里 break，但名字还引用着生成器
  [B] 打开资源
  break 之后（finally 还没执行）
  [B] 收到 GeneratorExit
  [B] finally：释放资源
  del 之后
3) 直接在 for 里创建，break 后没有别的引用
  [C] 打开资源
  [C] 收到 GeneratorExit
  [C] finally：释放资源
  循环结束
4) 从没 next 过的生成器
  close 后什么也没打印
5) 吞掉 GeneratorExit 后继续 yield
  RuntimeError: generator ignored GeneratorExit
```

情况 2 里 `break` 之后 `finally` 没执行，直到 `del g` 让引用计数归零。情况 3 的生成器只被 `for` 内部引用，循环结束引用就没了，立即关闭。

需要确定的清理时机时，不要依赖垃圾回收，显式关闭：`try: ... finally: g.close()`，或者 `with contextlib.closing(gen()) as g:`（离开 `with` 调用 `g.close()`，见 [[05 Learning/01 CS 基础/AI Infra 前置知识/03 · Python 装饰器与上下文管理器|装饰器与上下文管理器]]）。

```quiz
单选：`g = reader("B")` 后在 `for x in g:` 里 `break`，紧接着的那一行执行时，`reader` 的 `finally` 执行了吗？
- [ ] 执行了，`break` 退出循环时 Python 会自动关闭被遍历的生成器
- [x] 没有，生成器仍被名字 `g` 引用，处于暂停状态，要等 `close()` 或它被回收
- [ ] 永远不会执行，没耗尽的生成器跳过 `finally`
> `break` 只是不再调用 `next()`；生成器停在 `yield` 处，`g` 还引用着它，所以没有被回收，`finally` 没跑。`del g` 之后引用计数归零，CPython 自动 `close()`，才打印出 finally。
> `for` 循环不会替你关闭迭代器；`finally` 也不会被跳过，`close()` 抛入的 `GeneratorExit` 会让它执行。
```

```quiz
多选：关于 `g.close()`，哪些说法正确？
- [x] 它在生成器暂停的 `yield` 处抛入 `GeneratorExit`
- [x] 生成器捕获 `GeneratorExit` 后又 `yield` 一个值，`close()` 会抛 `RuntimeError`
- [ ] `except Exception:` 会捕获到 `GeneratorExit`
- [ ] 对一个从没 `next()` 过的生成器调用 `close()`，它的 `finally` 也会执行
> `close()` 就是在暂停点抛 `GeneratorExit`，生成器必须让它传出或 `return`，再 `yield` 就是"无视关闭请求"，Python 报 `RuntimeError`。
> `GeneratorExit` 继承自 `BaseException`，`except Exception` 抓不到它，这正是为了不被普通的错误处理误吞；没启动的生成器还没进入 `try`，所以 `finally` 不会执行（例子情况 4 什么也没打印）。
```

## 9. 联系到 PyTorch：DataLoader 按需取 batch

`DataLoader` 是可迭代对象：`for batch in loader` 先 `iter(loader)`，每次 `next()` 才调用 `Dataset.__getitem__` 读这一批样本并拼成 batch。

```python
import torch
from torch.utils.data import Dataset, DataLoader

class Squares(Dataset):
    def __len__(self):
        return 6
    def __getitem__(self, i):
        print(f"    读取样本 {i}")   # 打印出来才看得到何时真正读数据
        return torch.tensor([i, i * i])

loader = DataLoader(Squares(), batch_size=2, shuffle=False, num_workers=0)
print("建好 DataLoader，还没读任何样本")
it = iter(loader)
print("iter() 之后，还是没读")
print("第 1 个 batch:", next(it).tolist())
print("第 2 个 batch:", next(it).tolist())
for batch in it:           # 接着同一个迭代器往下走，只剩最后一批
    print("剩下的 batch:", batch.tolist())
```

```text
建好 DataLoader，还没读任何样本
iter() 之后，还是没读
    读取样本 0
    读取样本 1
第 1 个 batch: [[0, 0], [1, 1]]
    读取样本 2
    读取样本 3
第 2 个 batch: [[2, 4], [3, 9]]
    读取样本 4
    读取样本 5
剩下的 batch: [[4, 16], [5, 25]]
```

它正好对应第 1 节的两个角色：`DataLoader` 是可迭代对象（每个 epoch 写一次 `for batch in loader` 都会重新 `iter()`，得到新的迭代器，也会重新打乱顺序），`iter(loader)` 返回的才是记录进度的迭代器。`num_workers=0` 时读取都在主进程里按需发生；`num_workers > 0` 时子进程会提前读几批放进队列，但对训练循环来说仍是"每次 `next()` 拿一批"。

```quiz
单选：上例中 `loader = DataLoader(...)` 和 `it = iter(loader)` 执行完时，`__getitem__` 被调用了几次？
- [x] 0 次
- [ ] 6 次，创建 DataLoader 时整体读入
- [ ] 2 次，`iter()` 会预取第一个 batch
> 两行提示之后才出现 `读取样本 0`：样本只在 `next(it)` 要拼下一个 batch 时才读。
> DataLoader 不会提前读完数据集；`num_workers=0` 时 `iter()` 也不预取，只有多进程加载才会提前准备几批。
```

## 10. 联系到 LLM：流式输出逐 token yield

LLM 生成是**自回归**（autoregressive）的：每步根据已有序列预测下一个 token（模型处理文本的最小单位），再接到序列后面。用生成器写解码循环，算出一个 token 就交出去，调用方能立刻显示。

```python
NEXT = {"我们": "用", "用": "生成器", "生成器": "逐", "逐": "token", "token": "输出"}

def fake_model(tokens):
    # 用查表代替一次真实的前向计算，只为演示解码循环的形状
    return NEXT.get(tokens[-1], "<eos>")

def generate(prompt, max_new_tokens=10):
    tokens = [prompt]
    for _ in range(max_new_tokens):
        tok = fake_model(tokens)   # 每一步都依赖前面已生成的序列
        if tok == "<eos>":
            return
        tokens.append(tok)
        yield tok                  # 算出一个就交出一个，调用方不用等整句

print("我们", end="", flush=True)
for tok in generate("我们"):
    print(" |", tok, end="", flush=True)
print()
```

```text
我们 | 用 | 生成器 | 逐 | token | 输出
```

HuggingFace 的 `TextIteratorStreamer`、vLLM 服务的 `stream=True` 也是这个形状：每步解码出的新 token 作为迭代器的下一个元素推给客户端。结合第 8 节：客户端中途断开时，服务端不再取下一个 token，生成器停在 `yield` 处；把"释放这个请求占用的资源"写在生成器的 `finally` 里并确保生成器被 `close()`，清理才可靠。

```quiz
多选：用生成器实现 LLM 流式输出，带来了哪些好处？
- [x] 第一个 token 算出来就能显示，用户感知的首字延迟更低
- [x] 调用方可以在任意时刻停止迭代，后面的 token 就不会再计算
- [ ] 生成整句话的总计算量变少了
- [ ] 模型可以一次并行算出所有 token
> 生成器每 `yield` 一个 token 就暂停，调用方立刻拿到；调用方不再 `next()`，解码循环就不会继续跑。
> 每个 token 仍要一次前向计算，总量不变；自回归本身一步依赖上一步，流式输出不会把它变成并行。
```

## 自测题

> [!question]- 可迭代对象和迭代器有什么区别？为什么 list 能遍历多次，生成器只能一次？
> 可迭代对象实现 `__iter__` 产出迭代器；迭代器实现 `__next__` 并记录位置。list 每次 `iter()` 返回新游标；生成器的 `__iter__` 返回自己，走到底就空了。

> [!question]- 为什么生成器能表示无限序列，而 list 不能？
> list 要把所有元素提前存进内存；生成器只在被 `next()` 时算下一个值，任何时刻只保存当前状态。

> [!question]- 生成器函数里的 `return value` 会怎样？怎么拿到这个值？
> 它会被装进结束时的 `StopIteration`；在另一个生成器里写 `result = yield from gen()` 就能拿到。

> [!question]- 为什么对刚创建的生成器 `send(10)` 会报错，而 `send(None)` 不会？
> 刚创建时函数体还没执行到任何 `yield`，没有暂停中的 `yield` 表达式来接收值。`send(None)` 等价于 `next()`，只是启动它跑到第一个 `yield`。

> [!question]- 一个持有文件的生成器只被读了一半，怎样保证文件按时关闭？
> 生成器内部用 `with` 或 `try` / `finally` 关闭文件；外部用 `contextlib.closing(gen)` 或在 `finally` 里调用 `g.close()`，让 `GeneratorExit` 触发生成器内部的清理，而不是等垃圾回收。

---
title: 为什么改了变量 b 之后，变量 a 的值也跟着变了？
aliases: [Python 对象模型]
description: 名字、对象与引用：拷贝、传参、装饰器与 with 的共同规则
tags: [Python, 对象模型, 装饰器, 上下文管理器]
source: Python Language Reference（Data model）, Python 官方文档 copy / functools / contextlib, PEP 318, PEP 343, CS 61A
updated: 2026-12-21
---

TL;DR：Python 的变量是一个名字，名字指向内存里的对象。a 和 b 指向同一个对象时，通过 b 修改这个对象，从 a 看过去也变了。

1. 赋值、传参、装饰器都只是让名字指向某个对象，不会复制。能原地修改的对象（列表、字典）通过任何一个名字改动，所有名字都看得到；不能修改的对象（数字、字符串、元组）只能造一个新的，再把名字指过去。
2. 想要独立副本，要拷贝到最后一层可修改的对象。浅拷贝只复制最外层，里面的列表仍然两边共用；深拷贝递归复制全部。函数的默认参数在定义函数时只求值一次，所以默认值写成空列表，会在多次调用之间共用同一个列表。
3. 报错的位置常常只是用到错误值的地方，病根在别处。排序这类原地方法返回空值 None，这个 None 传到下游才爆。
4. 装饰器是一次重新指向；with 语句保证收尾操作一定执行，收尾函数返回真值时还会把异常吞掉。

> 前置：[[01 · 函数与环境模型|函数与环境模型]]、[[03 · 数据抽象与对象|数据抽象与对象]]

## 名字与对象

FORTRAN（1957）和 C（1972）里，变量对应一块固定大小的内存，赋值把值抄进去。会变长的数据放不进固定大小的内存：一个列表可以不断 `append`，没法预先知道它多大。

Lisp（1958）改成变量只保存对象的地址，对象本身存在别处。1970 年代 Barbara Liskov 的 CLU 把传参时传这个地址的做法命名为 call by sharing，Python 沿用了这套模型。

看开头那个 bug：

```python
config = {"lr": 1e-3, "layers": [64, 64]}
exp = config                 # 想「复制一份配置」做实验
exp["lr"] = 1e-2
print("config:", config)
print("同一个对象:", exp is config, id(exp) == id(config))

exp = {"lr": 3e-4}           # 重新绑定：只改变名字 exp 指向谁
print("config:", config)
```

```text
config: {'lr': 0.01, 'layers': [64, 64]}
同一个对象: True True
config: {'lr': 0.01, 'layers': [64, 64]}
```

1. `{...}` 字面量在内存里造出一个 dict 对象。
2. `config = ...` 把名字 `config` 绑定到这个对象。
3. `exp = config` 不造任何新东西，只让名字 `exp` 也绑定到同一个对象。

→ 之后 `exp["lr"] = ...` 改的是对象，从哪个名字看过去都是改过的样子。

每个对象有三样东西：类型、值、身份。身份用 `id()` 看，在 CPython 里就是对象的内存地址，对象活着时不会变。`is` 比较身份（是不是同一个对象），`==` 比较值（调用 `__eq__`）。两个内容相同的 list 是 `==` 但不 `is`；`exp` 和 `config` 是同一个对象，所以 `is` 为真。

最后两行展示了另一半规则：`exp = {"lr": 3e-4}` 是重新绑定，名字 `exp` 改为指向新对象，旧对象和 `config` 都不受影响。整篇的核心是区分两种操作：

1. 修改对象（`x.append`、`x[k] = v`、`x.attr = v`）：所有指向它的名字都看得到。
2. 重新绑定名字（`x = ...`）：只影响这一个名字。

名字住在哪里、函数调用时怎么查找它们，见 [[01 · 函数与环境模型|函数与环境模型]] 里的环境图；这里只关心名字和对象之间的指向关系。

`is` 的正确用途只有单例：`x is None`、`x is True`、自定义哨兵 `_MISSING = object()`。拿 `is` 比数字或字符串，结果取决于 CPython 有没有缓存这个对象（小整数 `-5..256` 会被复用，运行时拼出来的字符串不会被驻留），属于实现细节，比值一律用 `==`。

## 可变与不可变

既然修改对象会被所有名字看到，下一个问题是：哪些对象能被修改？

```python
s = "hi"; old = id(s)
s += "!"
print("str 同一个对象:", id(s) == old)
lst = [1]; old = id(lst)
lst += [2]
print("list 同一个对象:", id(lst) == old)

t = (1, [2, 3])
t[1].append(4)
print("t =", t)
try:
    hash(t)
except TypeError as e:
    print("TypeError:", e)

a = [1, 2]; b = [1, 2]
print("a == b:", a == b, "| a is b:", a is b)
```

```text
str 同一个对象: False
list 同一个对象: True
t = (1, [2, 3, 4])
TypeError: unhashable type: 'list'
a == b: True | a is b: False
```

不可变（immutable）对象创建后值不能改：int、float、str、tuple、frozenset。对它们写 `s += "!"`，Python 只能造一个新 str 再把 `s` 重新绑定过去，所以 `id` 变了。

可变（mutable）对象可以原地改：list、dict、set、大多数自定义类的实例、PyTorch 的 tensor。list 的 `+=` 调用 `__iadd__`，它原地扩展并返回自身，`id` 不变。

→ 同样一行 `x += y`，对 str 是重新绑定，对 list 是修改对象。`x` 如果还有别的名字指着，前者别人看不到变化，后者别人看得到。

tuple 那个例子展示了不可变的真正含义：tuple 里存的是若干个引用，这些引用不能换（`t[1] = [9]` 会报错），但引用指向的 list 本身照样可以 `append`。`hash(t)` 因此失败：tuple 的 hash 由元素的 hash 算出，里面有个可变的 list 就算不出来。

dict 和 set 查找时先用 `hash(k)` 定位桶，再用 `==` 确认。key 放进去之后如果值还能变，hash 跟着变，就再也在原来的桶里找不到它。所以 list、dict、set 都不可 hash，只有不可变对象（或者按身份比较的普通实例）能当 key。

自己写类时，只定义 `__eq__` 会让 Python 把 `__hash__` 置为 `None`；想当 key，用 `@dataclass(frozen=True)` 让字段不可改，它会生成一致的 `__eq__` 和 `__hash__`。

```quiz
多选：下面哪些操作执行后，名字 `x` 仍然指向原来那个对象？
- [x] `x = [1]; x += [2]`
- [ ] `x = "ab"; x += "c"`
- [x] `x = [1]; x.append(2)`
- [ ] `x = (1,); x += (2,)`
- [ ] `x = [1]; x = x + [2]`
> list 是可变的，`+=`（走 `__iadd__`）和 `append` 都在原对象上原地修改，`id` 不变。
> str 和 tuple 不可变，`+=` 只能造新对象再把 `x` 重新绑定。`x = x + [2]` 也一样：`x + [2]` 先造出一个新 list，再把名字 `x` 指过去，原来那个 `[1]` 没被改动。只看写法都是 `+=` 就以为行为相同，是最常见的误判。
```

## 拷贝

回到开头的 bug，修法看起来很直接：别写 `exp = config`，完整复制一份。`copy.copy` 就是复制，但它只复制一层：

```python
import copy
base = {"lr": 1e-3, "layers": [64, 64]}
shallow = copy.copy(base)
deep = copy.deepcopy(base)
shallow["lr"] = 1e-2           # 改外层键：只影响副本
shallow["layers"].append(128)  # 改内层 list：它是共享的
print("base:   ", base)
print("deep:   ", deep)
print("layers 共享:", shallow["layers"] is base["layers"])

rows = [[0] * 3] * 3
rows[0][0] = 7
print("rows:", rows)
ok = [[0] * 3 for _ in range(3)]
ok[0][0] = 7
print("ok:  ", ok)

a = [1]; a.append(a)           # 自己装自己
b = copy.deepcopy(a)
print("循环结构保留:", b[1] is b, "| 和原对象无关:", b is not a)
```

```text
base:    {'lr': 0.001, 'layers': [64, 64, 128]}
deep:    {'lr': 0.001, 'layers': [64, 64]}
layers 共享: True
rows: [[7, 0, 0], [7, 0, 0], [7, 0, 0]]
ok:   [[7, 0, 0], [0, 0, 0], [0, 0, 0]]
循环结构保留: True | 和原对象无关: True
```

![Python 名字绑定同一可变对象、浅拷贝共享内层 vs 深拷贝完全隔离内存图](../assets/cs05-ref-shallow-deep.svg)

浅拷贝（`copy.copy(x)`、`x[:]`、`list(x)`、`dict(x)`、`x.copy()`）造一个新的外层容器，里面放的仍是原来那批对象的引用。改 `shallow["lr"]` 是在新 dict 上重新绑定一个键，`base` 不受影响；`shallow["layers"].append(128)` 却修改了那个共享的 list，`base` 跟着变。bug 只是往下躲了一层。

深拷贝 `copy.deepcopy(x)` 递归复制整个对象图。它内部维护一个 `memo` 字典（原对象 `id` 到副本），遇到已经复制过的对象就直接复用副本，所以共享和循环引用在副本里保持原样，不会无限递归，最后一个例子 `b[1] is b` 证明了这一点。

代价是要遍历全部对象：复制大模型参数时它很慢。PyTorch 里复制 tensor 用 `t.clone()`，只在确实需要一份独立模型（EMA、teacher 模型）时才 `deepcopy(model)`。

`[[0] * 3] * 3` 是浅拷贝问题的经典形式：外层的 `* 3` 把同一个内层 list 的引用放了三次，三行是同一个对象，改一格三行都变。内层的 `[0] * 3` 没问题，因为 int 不可变，共享也无害。列表推导式每次循环都执行一次 `[0] * 3`，造出三个独立的 list。

→ 共享不可变对象永远安全，共享可变对象才有风险。拷贝要拷到最后一层可变对象为止；全是 int、str 的扁平结构，浅拷贝就够。

```quiz
单选：`grid = [ [0, 0], [0, 0] ]; g2 = grid[:]; g2[0][0] = 1; g2[1] = [9, 9]`，之后 `grid` 是什么？
- [ ] `[ [0, 0], [0, 0] ]`
- [x] `[ [1, 0], [0, 0] ]`
- [ ] `[ [1, 0], [9, 9] ]`
- [ ] `[ [0, 0], [9, 9] ]`
> `grid[:]` 是浅拷贝：外层 list 是新的，两个内层 list 仍和 `grid` 共享。`g2[0][0] = 1` 修改了共享的内层 list，所以 `grid` 看得到；`g2[1] = [9, 9]` 只是在新的外层 list 上换了一个引用，`grid[1]` 不变。
> 选第一项是把切片当成了深拷贝；选含 `[9, 9]` 的项是把换掉外层的一个槽位误当成了修改共享对象。
```

## 传参

函数调用时发生的事和 `b = a` 完全一样：形参名被绑定到调用方传进来的那个对象上。

```python
def mutate(xs):
    xs.append(99)
def rebind(xs):
    xs = [0]
nums = [1, 2]
mutate(nums); print("after mutate:", nums)
rebind(nums); print("after rebind:", nums)

def log_loss(loss, history=[]):
    history.append(loss)
    return history
print(log_loss(0.9))
print(log_loss(0.8))
print("默认值藏在:", log_loss.__defaults__)

def log_loss_ok(loss, history=None):
    if history is None:
        history = []
    history.append(loss)
    return history
print(log_loss_ok(0.9), log_loss_ok(0.8))
```

```text
after mutate: [1, 2, 99]
after rebind: [1, 2, 99]
[0.9]
[0.9, 0.8]
默认值藏在: ([0.9, 0.8],)
[0.9] [0.8]
```

`mutate` 通过形参 `xs` 修改了对象，调用方看得到；`rebind` 只是把局部名字 `xs` 指向新 list，调用方的 `nums` 纹丝不动。这种语义叫 call by sharing：函数拿到调用方对象的引用，对象没有被复制（和 C 的传值不同），函数里重新赋值也改不到调用方的名字（和 C++ 的传引用不同）。

用前两节的规则就能推理：原地修改会被看到，重新绑定不会；传进去的是不可变对象，函数里无论怎么写都影响不了调用方。

`log_loss` 是同一规则和求值时机叠加出来的坑：

1. 默认值表达式 `[]` 在 `def` 语句执行时求值一次，结果存进函数对象的 `__defaults__`。
2. 之后每次不传 `history` 的调用，形参都绑定到这同一个 list 上。
3. 第一次调用往里 `append` 了 0.9，第二次调用看到的就是 `[0.9]`。

→ 修法是用不可变的 `None` 做默认值，在函数体里（每次调用都会执行）再造新 list。

由此还能推出一条接口约定：函数要么原地修改参数并返回 `None`（像 `list.sort()`），要么不碰参数、返回新对象（像 `sorted()`），别两样都做一半，否则调用方无法判断自己手里的对象是否还安全。

```quiz
单选：`def f(x, cache={})` 被不传 `cache` 地调用三次，每次都往 `cache` 写一个键。第三次调用开始时 `cache` 里有什么？
- [ ] 空 dict，每次调用都会重新创建默认值
- [x] 前两次写进去的两个键
- [ ] 第二次调用就报错，因为默认值不能被修改
> 默认值在 `def` 执行时求值一次并存在 `f.__defaults__` 里，三次调用的 `cache` 都绑定到同一个 dict，写进去的内容会一直留着。
> Python 不会每次调用重新求值默认参数，也不禁止修改它；每次新建是把默认值当成了函数体里的语句。
```

## 返回 None 的坑

上一节的约定有个副作用：很多原地方法（`list.sort`、`list.append`、`dict.update`、`random.shuffle`）返回 `None`。忘了这一点，错误往往在离病根很远的地方才爆出来：

```python
def clean(words):
    words.sort()                  # 原地排序，返回 None；忘了 return words

def build_vocab(words):
    vocab = clean(words)
    vocab.append("<unk>")
    return vocab

build_vocab(["b", "a"])
```

```text
Traceback (most recent call last):
  File ".../e5.py", line 9, in <module>
    build_vocab(["b", "a"])
    ~~~~~~~~~~~^^^^^^^^^^^^
  File ".../e5.py", line 6, in build_vocab
    vocab.append("<unk>")
    ^^^^^^^^^^^^
AttributeError: 'NoneType' object has no attribute 'append'
```

traceback 的读法是先看最后一行，再看最下面一块，需要时往上追：

1. 最后一行说明是什么：某个值是 `None`，却被当成 list 用了。
2. 最下面一块说明在哪：`build_vocab` 第 6 行的 `vocab`。
3. 上面一块是谁调用了它（`<module>` 第 9 行）。

`most recent call last` 的意思是最深的调用打印在最后。异常从出错的帧开始一层层往外传，每穿过一层就记下一帧，所以打印出来正好是从外到内的调用链。

但报错的位置只是使用处。`'NoneType' object has no attribute` 的固定追问是：这个 `None` 是从哪来的？顺着 `vocab = clean(words)` 回到 `clean`，发现它调用了原地的 `sort()` 却没有 `return words`，函数走到末尾自动返回 `None`。

这里 `words` 已经排好序了，因为 `sort()` 修改的就是调用方传进来的那个对象。直接用 `words`，或者让 `clean` 返回 `sorted(words)`，问题就消失。traceback 的其他读法、调试器和日志见 [[11 · 调试测试与工程实践|调试测试与工程实践]]。

```quiz
单选：上面的 traceback 里，真正需要改的代码在哪里？
- [ ] 第 9 行，`build_vocab(["b", "a"])` 传错了参数
- [ ] 第 6 行，`vocab.append` 应该换成别的方法
- [x] `clean` 函数，它原地排序后没有返回 `words`，于是返回了 `None`
> 报错指向的是使用 `None` 的地方，病根在产生 `None` 的地方：`clean` 里 `words.sort()` 返回 `None`，函数也没有 `return`。
> 第 9 行传的 list 完全合法；第 6 行对 list 调 `append` 也没错，错在 `vocab` 根本不是 list。只盯着最下面一块改代码，会把症状当成病因。
```

## 装饰器

`@timer` 写在 `def forward` 上面，等价于 `forward = timer(forward)`，是一次重新绑定。Python 2.4 加入 `@` 语法（PEP 318）之前，这行赋值要手写在函数定义后面。

函数也是对象：装饰器接收它，返回一个包装函数，名字 `forward` 从此指向包装函数，包装函数靠闭包记住原函数。闭包和这层语法糖的原理见 [[02 · 高阶函数与递归|高阶函数与递归]]；下面是把装饰器用进工程时会踩的两个坑。

第一个坑是身份丢失：

```python
import functools, time

def timer(func):
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        try:
            return func(*args, **kwargs)
        finally:
            print(f"[timer] {func.__name__} {(time.perf_counter() - start) * 1e3:.2f} ms")
    return wrapper

@timer
def forward(x):
    """一次前向"""
    return x * 2

print(forward(3))
print("name:", forward.__name__, "| doc:", forward.__doc__)

def timer2(func):
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        return func(*args, **kwargs)
    return wrapper

@timer2
def forward2(x):
    """一次前向"""
    return x * 2
print("name:", forward2.__name__, "| doc:", forward2.__doc__, "| __wrapped__:", forward2.__wrapped__.__name__)
```

```text
[timer] forward 0.00 ms
6
name: wrapper | doc: None
name: forward2 | doc: 一次前向 | __wrapped__: forward2
```

名字 `forward` 现在指向 `wrapper` 对象，它的 `__name__` 自然是 `wrapper`、文档是 `None`。日志、traceback、`help()`、按函数名注册的框架看到的全是 `wrapper`。

`functools.wraps(func)` 本身是个带参数的装饰器，内部调用 `functools.update_wrapper`：

1. 把 `__module__`、`__name__`、`__qualname__`、`__doc__` 等属性抄到 `wrapper` 上，合并 `__dict__`。
2. 设置 `wrapper.__wrapped__ = func`。

→ `inspect.signature` 会顺着 `__wrapped__` 找到原函数的签名，测试时也能用 `f.__wrapped__` 绕过装饰器直接测原函数。工程里写装饰器，`@functools.wraps(func)` 是默认动作。

`timer` 里用 `try/finally` 是为了函数抛异常时也打印耗时；`perf_counter` 是单调时钟，不会被系统校时影响。测 GPU 代码时还要先同步，否则测到的只是 kernel 的发射时间，见 [[05 · GPU 与 Kernel|GPU 与 Kernel]]。

第二个坑是叠加顺序。`@A @B def f` 等价于 `f = A(B(f))`：应用时自下而上，离 `def` 最近的先包；调用时自上而下进入，最外层 `A` 的包装函数先跑。顺序会改变行为：

```python
import functools

def trace(func):
    @functools.wraps(func)
    def wrapper(*args):
        print(f"  [trace] {func.__name__}{args}")
        return func(*args)
    return wrapper

@trace
@functools.lru_cache(maxsize=None)
def a(x):
    return x * 2

@functools.lru_cache(maxsize=None)
@trace
def b(x):
    return x * 2

print("trace 在外:"); a(1); a(1)
print("lru_cache 在外:"); b(1); b(1)
print(a.__wrapped__.cache_info())
```

```text
trace 在外:
  [trace] a(1,)
  [trace] a(1,)
lru_cache 在外:
  [trace] b(1,)
CacheInfo(hits=1, misses=1, maxsize=None, currsize=1)
```

`trace` 在外时，每次调用都先经过 `trace`，缓存命中也会被记录。`lru_cache` 在外时，它缓存的是 `trace` 的包装函数，第二次调用直接返回缓存结果，`trace` 根本不执行。最后一行通过 `__wrapped__` 剥掉外层 `trace`，拿到 `lru_cache` 对象查看命中统计。

经验：想观察每一次调用的装饰器（日志、计时、计数）放外层；`@property`、`@staticmethod`、`@classmethod` 这类改变访问方式的放最上面。

缓存也逃不开 hash 规则：`lru_cache` 按参数的 hash 查缓存，所以参数必须可 hash。传 list 会直接报 `unhashable type`；要缓存，先把参数转成 tuple。

```quiz
多选：关于 `@trace @functools.lru_cache def a(x)` 这种叠法，哪些说法正确？
- [x] 它等价于 `a = trace(lru_cache(a))`
- [x] 第二次以相同参数调用时，`trace` 仍然会打印
- [ ] 应用顺序是先 `trace` 后 `lru_cache`，因为 `trace` 写在上面
- [ ] 调用 `a([1, 2])` 能正常缓存，因为 `trace` 在外层先处理了参数
> 叠加就是嵌套调用，离 `def` 最近的 `lru_cache` 先应用、在内层；名字 `a` 指向 `trace` 的包装函数，所以每次调用都先经过 `trace`，再进入缓存。
> 写在上面就先应用，是把应用顺序和调用顺序搞反了。`trace` 只是原样转发参数，list 传到 `lru_cache` 时照样因为不可 hash 而报 `TypeError`。
```

## 上下文管理器

打开和关闭文件、加锁和解锁、关梯度和恢复梯度，这类操作的后半步必须在任何情况下执行，包括中途抛异常。早期代码到处写 `try/finally`；Python 2.5 加入 `with` 语句（PEP 343），把这对操作封装进一个对象，叫上下文管理器（context manager）。

`with obj as x:` 的执行过程：

1. 进入时调用 `obj.__enter__()`，返回值绑定给 `x`（不一定是 `obj` 本身）。
2. 离开时不论是否出异常，都调用 `obj.__exit__(exc_type, exc, tb)`。

关键细节在 `__exit__` 的返回值：块里抛了异常时，返回真值表示异常已处理，Python 不再往外抛。这个设计很方便，也很容易写错：

```python
class Leaky:
    def __enter__(self):
        return self
    def __exit__(self, exc_type, exc, tb):
        print("exit, exc_type =", exc_type.__name__ if exc_type else None)
        return self

with Leaky():
    raise RuntimeError("bug")
print("RuntimeError 被吞掉了，程序继续")

class Quiet:
    def __enter__(self):
        return self
    def __exit__(self, exc_type, exc, tb):
        return exc_type is not None and issubclass(exc_type, KeyError)
with Quiet():
    {}["k"]
print("KeyError 被吞")
try:
    with Quiet():
        1 / 0
except ZeroDivisionError:
    print("ZeroDivisionError 照常传出")
```

```text
exit, exc_type = RuntimeError
RuntimeError 被吞掉了，程序继续
KeyError 被吞
ZeroDivisionError 照常传出
```

`Leaky` 顺手写了 `return self`，普通对象的真值是 `True`，所有异常，包括真正的 bug，都被悄悄吞掉。Python 只看返回值的真假，不要求是 `bool`。

没有特殊需要时 `__exit__` 不写 `return`（返回 `None`，假值，异常照常传播）。确实要吞，像 `Quiet` 一样按 `exc_type` 只吞预期的那一种，标准库的 `contextlib.suppress(KeyError)` 就是现成实现。`__enter__` 本身抛异常时还没进入 `with`，`__exit__` 不会被调用。

## contextmanager 与 ExitStack

为每个资源写一个带 `__enter__` 和 `__exit__` 的类太啰嗦。`@contextlib.contextmanager` 让一个生成器函数充当上下文管理器：`yield` 之前相当于 `__enter__`，`yield` 出去的值给 `as`，`yield` 之后相当于 `__exit__`。生成器怎么暂停和恢复见 [[04 · 迭代器生成器与解释器|迭代器生成器与解释器]]。

另一个问题是数量：`with` 语句要求写代码时就知道有几个资源，可训练时要打开的数据分片数是运行时才知道的。`contextlib.ExitStack` 是一个待清理栈：`enter_context(cm)` 进入一个资源并把它的 `__exit__` 压栈，离开时按后进先出依次清理。

```python
import contextlib

@contextlib.contextmanager
def opened(name):
    print(f"  open  {name}")
    try:
        yield name
    finally:
        print(f"  close {name}")

with opened("ckpt") as n:
    print("  use", n)

class Res:
    def __init__(self, name, fail=False):
        self.name, self.fail = name, fail
    def __enter__(self):
        if self.fail:
            raise OSError(f"打开 {self.name} 失败")
        print(f"  open  {self.name}")
        return self
    def __exit__(self, *exc):
        print(f"  close {self.name}")

try:
    with contextlib.ExitStack() as stack:
        for n, bad in [("shard0", False), ("shard1", False), ("shard2", True)]:
            stack.enter_context(Res(n, fail=bad))
except OSError as e:
    print("  OSError:", e)
```

```text
  open  ckpt
  use ckpt
  close ckpt
  open  shard0
  open  shard1
  close shard1
  close shard0
  OSError: 打开 shard2 失败
```

`opened` 里的 `try/finally` 不能省：块里的异常会在 `yield` 那一行被重新抛进生成器，清理代码如果只写在 `yield` 后面，出异常时就执行不到。反过来，在 `yield` 外面 `except` 住异常又不再 `raise`，就等于吞掉它，和 `__exit__` 返回真值是同一回事。

`ExitStack` 的例子里，第三个分片打开失败，它没有进栈；退出时已打开的 `shard1`、`shard0` 按逆序关闭，然后异常照常传出。逆序是因为后打开的资源可能依赖先打开的。手写嵌套 `with` 也能做到，但层数得写死。

PyTorch 里最常见的上下文管理器是 `torch.no_grad()`：`__enter__` 关掉 autograd 的计算图记录，`__exit__` 恢复进入前保存的状态，所以嵌套使用是安全的。它同时实现了装饰器接口，`@torch.no_grad()` 可以直接套在评估函数上。注意括号：`no_grad()` 先构造对象，再由这个对象去装饰函数。

推理框架里更常见的 `torch.inference_mode()` 更激进，产出的 tensor 不能再参与反向传播，见 [[11 · 推理系统|推理系统]]。

```quiz
多选：下面哪些写法会让代码块里的 `ValueError` 不再传出 `with`？
- [x] `with contextlib.suppress(ValueError):`
- [x] `@contextmanager` 函数里用 `try: yield` / `except ValueError: pass` 包住 `yield`
- [x] `__exit__` 里写了 `return self`（普通对象的真值为真）
- [ ] `__exit__` 里打印异常信息后不写 `return`
- [ ] `@contextmanager` 函数里用 `try: yield` / `finally: 清理` 包住 `yield`
> `suppress` 的 `__exit__` 在异常类型匹配时返回真值；`@contextmanager` 里异常在 `yield` 处重新抛出，`except` 捕获后不再 `raise`，生成器正常结束，就被当作已处理。`return self` 返回的对象默认为真，效果和 `return True` 相同。
> 不写 `return` 等于返回 `None`，是假值，异常继续传播；`finally` 只负责清理、不捕获异常，执行完异常照样往外抛。没写 `return True` 就不吞是误解，`__exit__` 的返回值按真值判断，不要求是 `bool`。
```

## 延伸阅读

- Python Language Reference, [Data model](https://docs.python.org/3/reference/datamodel.html)：对象、身份、可变性与 `__hash__`、`__enter__` / `__exit__` 的定义
- Python 文档 [copy](https://docs.python.org/3/library/copy.html)、[functools](https://docs.python.org/3/library/functools.html)、[contextlib](https://docs.python.org/3/library/contextlib.html)
- Ned Batchelder, [Facts and myths about Python names and values](https://nedbatchelder.com/text/names.html)（PyCon 2015）
- [PEP 318 – Decorators for Functions and Methods](https://peps.python.org/pep-0318/)、[PEP 343 – The with Statement](https://peps.python.org/pep-0343/)
- CS 61A / Composing Programs（John DeNero，CC BY-SA）：[composingprograms.com](https://www.composingprograms.com/)

<details class="course-glossary">
<summary>术语速查</summary>

- `绑定`：让一个名字指向某个对象。赋值、传参、`@装饰器` 都是绑定。
- `身份`：对象的唯一标识，`id()` 查看，`is` 比较；CPython 里等于内存地址。
- `可变对象`：可以原地修改的对象，如 list、dict、set、自定义类的实例。
- `不可变对象`：创建后值不能改的对象，如 int、str、tuple、frozenset。
- `浅拷贝`：新建外层容器，里面仍是原对象的引用。
- `深拷贝`：递归复制整个对象图，保留共享与循环引用。
- `call by sharing`：传参时传对象引用，原地修改调用方看得到，重新绑定看不到。
- `functools.wraps`：把原函数的名字、文档、签名信息抄到包装函数上，并设置 `__wrapped__`。
- `上下文管理器`：实现了 `__enter__` 和 `__exit__` 的对象，供 `with` 使用，保证收尾操作执行。
- `ExitStack`：运行时才知道数量的多个上下文管理器的待清理栈，按后进先出清理。

</details>

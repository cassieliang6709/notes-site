---
title: Python 名字、对象与引用
description: 变量是名字不是盒子：is/==、hash、可变性、拷贝与 tensor 别名
tags:
  - Python
  - AI-Infra
  - PyTorch
updated: 2026-10-22
---

# Python 名字、对象与引用

> **前置知识**：会写基本的 Python（变量、list、dict、函数、`for` 循环）。tensor 的 storage / stride 细节见 [[05 Learning/03 AI & LLM/概念速记/PyTorch 张量内存模型 · contiguous 与 view vs reshape|PyTorch 张量内存模型]]。

> [!abstract] 要点
> - 变量是贴在对象上的**名字**；`b = a` 只多贴一个名字，不复制。原地改对象，所有名字都看得到；重新赋值只挪动一个名字
> - `==` 比内容（调 `__eq__`），`is` 比身份；只有 `None` 这类单例才用 `is`，小整数、字符串的 `is` 结果是 CPython 缓存的副作用，不能依赖
> - dict / set 先比 `hash` 再比 `==`：相等的对象 hash 必须相等，所以可变对象不能做 key，自定义 `__eq__` 后要么配 `__hash__`、要么保证不可变
> - `copy.copy` 只复制外层，`copy.deepcopy` 递归复制；默认参数只在 `def` 时求值一次
> - PyTorch 同理：`b = a` 和切片共享数据，`a.clone()` 才复制；`x += 1` 原地写，会和 autograd 冲突

例子脚本在 `examples/python/01_names/`，下面每段输出都是实际运行结果（Python 3.12）。

## 1. 名字绑定对象

Python 里每个值都是一个**对象**（有类型、有身份 `id`）。`a = [1, 2]` 先造出 list 对象，再把名字 `a` 绑定（bind）到它上面。`b = a` 不复制 list，只让 `b` 也指向同一个对象。

```python
a = [1, 2]
b = a                      # 不复制：b 和 a 贴在同一个 list 上
print(id(a) == id(b))
b.append(3)
print("a =", a)

b = b + [4]                # `+` 造出新 list，再把 b 这个名字挪过去
print("a =", a, " b =", b)
print(id(a) == id(b))
```

```text
True
a = [1, 2, 3]
a = [1, 2, 3]  b = [1, 2, 3, 4]
False
```

`b.append(3)` 改的是对象，通过 `a` 也能看到；`b = b + [4]` 是**重新绑定**名字，`a` 不受影响。

```quiz
单选：执行 `a = [1]; b = a; b = b + [2]` 之后，`a` 是什么？
- [x] `[1]`
- [ ] `[1, 2]`
- [ ] 报错，因为 `b` 已经绑定过
> `b + [2]` 先造出一个新 list `[1, 2]`，然后把名字 `b` 挪到新对象上；`a` 仍然指向原来的 `[1]`。
> 写成 `b.append(2)` 或 `b += [2]` 才是原地修改，`a` 会变成 `[1, 2]`。名字可以随时重新绑定，不会报错。
```

## 2. `is` 与 `==`

- `a == b`：调用 `a.__eq__(b)`，比**内容**是否相等。
- `a is b`：比两个名字是否指向**同一个对象**（`id` 相同）。

```python
a = [1, 2, 3]
b = [1, 2, 3]
c = a
print("a == b:", a == b)   # 比内容：调用 list.__eq__
print("a is b:", a is b)   # 比身份：是不是同一个对象
print("a is c:", a is c)

class AlwaysEqual:
    def __eq__(self, other):
        return True
print("AlwaysEqual() == None:", AlwaysEqual() == None)
print("AlwaysEqual() is None:", AlwaysEqual() is None)
```

```text
a == b: True
a is b: False
a is c: True
AlwaysEqual() == None: True
AlwaysEqual() is None: False
```

`None` 全局只有一个对象（单例），所以 `x is None` 最可靠；`==` 会调用 `__eq__`，可能被自定义类改写。同理适用于 `True`、`False`、`...`（Ellipsis）和自己定义的哨兵对象 `_MISSING = object()`。

### 小整数缓存与字符串驻留：为什么不能用 `is` 比数字和字符串

`is` 比较的是"是不是同一个对象"，而两个值相等的 int / str 是不是同一个对象，取决于 CPython 的内部优化：

- **小整数缓存**：CPython 启动时预先创建 `-5` 到 `256` 的 int 对象，任何地方算出这个范围内的整数都复用它们。范围外的整数每次运行时新建。
- **编译期常量合并**：同一个代码块（一个模块、一个函数体）里写了两次相同的字面量，编译器只存一份常量，所以 `x = 1000; y = 1000` 在同一个文件里 `is` 也为 `True`。在交互式解释器里分两行输入就是两个代码块，结果又不同。
- **字符串驻留**（interning）：解释器把标识符样子的字符串（变量名、属性名、短字面量）放进一张全局表，相同内容只留一份，好让 dict 查属性时可以先比指针。运行时拼接、读文件、`input()` 得到的字符串默认**不**驻留；`sys.intern(s)` 可以手动驻留。

```python
import sys

# CPython 预先建好 -5..256 的 int 对象，范围内总是复用同一个
a = 256; b = int("256")
print("256:", a is b)
a = 257; b = int("257")          # int("...") 在运行时造对象，避开编译期常量合并
print("257:", a is b)

# 同一个代码块里的相同常量会被编译器合并成一个对象，所以结果和写法有关
x = 1000; y = 1000
print("同一行常量 1000:", x is y)

s1 = "hello"; s2 = "".join(["hel", "lo"])   # 运行时拼出来的字符串不会自动驻留
print("运行时拼接:", s1 == s2, s1 is s2)
s3 = sys.intern(s2)                          # 显式驻留后拿到的是表里那一份
print("sys.intern 之后:", s1 is s3)

t1 = "hello world!"; t2 = "hello " + "world!"
print("含空格和!的字面量拼接:", t1 is t2)    # 编译期常量折叠，结果取决于实现细节
```

```text
256: True
257: False
同一行常量 1000: True
运行时拼接: True False
sys.intern 之后: True
含空格和!的字面量拼接: True
```

同样是 `1000`，`int("257")` 那组是 `False`，同一行字面量那组是 `True`：结果取决于对象怎么来的，而不是值是多少。这些都是 CPython 实现细节，PyPy 或未来版本可以不同。Python 3.8 起，编译器发现对字面量用 `is` 会直接警告：

```python
# 编译阶段就能发现对字面量用 is，3.8 起给 SyntaxWarning
n = 1000
print(n is 1000)
```

```text
.../01_names/ex10_is_literal.py:3: SyntaxWarning: "is" with 'int' literal. Did you mean "=="?
  print(n is 1000)
True
```

这里打印 `True` 只是因为两个 `1000` 在同一个代码块里被合并了，换成从文件读出的 `1000` 就是 `False`。规则：**比值用 `==`，只有单例用 `is`**。

```quiz
单选：`a = int(input())` 读入 `300`，`b = 300`，`a is b` 的结果是？
- [ ] 一定是 `True`，因为值相等
- [x] 在 CPython 里通常是 `False`，而且不应依赖这个结果
- [ ] 一定会抛出 `SyntaxWarning`
> `int(input())` 在运行时新建 int 对象，300 不在 `-5..256` 的小整数缓存里，所以和字面量 `300` 不是同一个对象。
> 值相等只保证 `==` 为真；`SyntaxWarning` 只在 `is` 的某一边直接写字面量时由编译器给出，这里 `a is b` 两边都是名字，不会警告。
```

## 3. `__eq__` 与 `__hash__`：什么能做 dict 的 key

dict 和 set 是哈希表。查找 `d[k]` 分两步：

1. 算 `hash(k)`，定位到某个桶（slot）；
2. 桶里可能有多个条目（hash 冲突），逐个用 `==` 确认是不是要找的 key。

所以必须满足一条约定：**`a == b` 为真时，`hash(a) == hash(b)` 也必须为真**；并且对象放进 dict 之后，hash 不能再变。违反任何一条，dict 都会"找不到明明在里面的 key"。

Python 的默认规则：

- 不定义 `__eq__` / `__hash__`：继承 `object` 的版本，按身份比较、按 `id` 算 hash，永远一致，可以做 key。
- **只定义 `__eq__`**：Python 自动把 `__hash__` 设为 `None`，对象变成 unhashable，防止你不小心违反约定。
- list、dict、set 是可变的，都是 unhashable；tuple、str、int、frozenset 可以做 key，但 tuple 的 hash 由元素算出，元素里有 list 就算不出来。

```python
# dict 先用 hash 找桶，再用 == 确认；两者不一致，查找就会出错
class Point:
    def __init__(self, x, y):
        self.x, self.y = x, y
    def __eq__(self, other):
        return (self.x, self.y) == (other.x, other.y)

try:
    {Point(1, 2): "a"}
except TypeError as e:
    # 只定义 __eq__ 时 Python 把 __hash__ 设为 None，防止 hash 和 == 不一致
    print("TypeError:", e)
print("Point.__hash__ =", Point.__hash__)

class Key:
    def __init__(self, x):
        self.x = x
    def __eq__(self, other):
        return self.x == other.x
    def __hash__(self):
        return hash(self.x)      # hash 依赖可变字段 x，这是埋雷

k = Key(1)
d = {k: "value"}
k.x = 2                          # 改了 key 的内容，但它还躺在按旧 hash 放的桶里
print("k in d:", k in d)         # 按新 hash 去找，找错桶
print("Key(1) in d:", Key(1) in d)  # 旧桶找到了，但 == 比较时 1 != 2
print("list(d):", [kk.x for kk in d])  # 条目还在，只是再也查不到

try:
    {[1, 2]: "x"}
except TypeError as e:
    print("TypeError:", e)
print("tuple 做 key:", {(1, 2): "ok"}[(1, 2)])
try:
    hash((1, [2]))
except TypeError as e:
    # tuple 的 hash 由元素算出，元素里有 list 就算不出来
    print("TypeError:", e)
```

```text
TypeError: unhashable type: 'Point'
Point.__hash__ = None
k in d: False
Key(1) in d: False
list(d): [2]
TypeError: unhashable type: 'list'
tuple 做 key: ok
TypeError: unhashable type: 'list'
```

`Key` 的例子是可变对象做 key 的真实后果：条目还在 dict 里（遍历能看到 `2`），但用新值查会去新 hash 对应的桶，找不到；用旧值查能找到旧桶，可 `==` 比较 `1 != 2` 又不认。这正是 Python 不让 list 做 key 的原因。

正确做法是让参与 hash 的字段不可变。`dataclass(frozen=True)` 会禁止改字段，并按字段自动生成一致的 `__eq__` 和 `__hash__`：

```python
from dataclasses import dataclass

@dataclass(frozen=True)          # frozen 禁止改字段，于是可以安全地按字段生成 __hash__
class FPoint:
    x: int
    y: int

d2 = {FPoint(1, 2): "a"}
print("FPoint(1, 2) in d2:", FPoint(1, 2) in d2)
try:
    next(iter(d2)).x = 9
except Exception as e:
    print(type(e).__name__ + ":", e)
```

```text
FPoint(1, 2) in d2: True
FrozenInstanceError: cannot assign to field 'x'
```

PyTorch 里 tensor 是个特例：它的 `__hash__` 按身份算（所以能做 key），`__eq__` 却是逐元素比较、返回 tensor。这两者不一致，后果如下：

```python
import torch

a = torch.tensor([1.0, 2.0]); b = torch.tensor([1.0, 2.0])
print("hash 按身份:", hash(a) == id(a), hash(a) == hash(b))
print("a == b:", a == b)          # 逐元素比较，返回 tensor 而不是 bool
cache = {a: "a 的结果"}
print("b in cache:", b in cache)  # hash 不同，内容相同也查不到
try:
    print(b in [a])               # list 的 in 先比身份，再调 ==，多元素 tensor 转 bool 失败
except RuntimeError as e:
    print("RuntimeError:", e)
```

```text
hash 按身份: True False
a == b: tensor([True, True])
b in cache: False
RuntimeError: Boolean value of Tensor with more than one value is ambiguous
```

用 tensor 当 dict key 等于"按对象身份缓存"；想按内容或形状缓存（比如按输入 shape 缓存编译好的 kernel），key 要用 `tuple(t.shape)`、`t.dtype` 这类不可变值。

```quiz
多选：下面哪些对象可以直接放进 `set`？
- [x] `(1, "a")`
- [ ] `(1, [2])`
- [x] 一个没有定义 `__eq__` 和 `__hash__` 的普通类实例
- [ ] 一个只定义了 `__eq__` 的类实例
> tuple 的 hash 由元素计算，元素都可 hash 时它就可 hash；普通类实例继承 `object.__hash__`，按身份算 hash，与按身份比较的 `==` 一致。
> `(1, [2])` 里有 list，算 hash 时报 `unhashable type: 'list'`；只定义 `__eq__` 时 Python 会把 `__hash__` 置为 `None`，实例变成 unhashable。
```


## 4. 可变与不可变

**不可变**（immutable）对象创建后内容不能改：int、float、str、tuple。对它们"修改"其实是造一个新对象再重新绑定名字。**可变**（mutable）对象可以原地改：list、dict、set，以及 PyTorch 的 tensor。

```python
s = "hi"; old = id(s)
s += "!"                   # str 不可变，只能造新对象
print("str 还是同一个对象吗:", id(s) == old)

lst = [1]; old = id(lst)
lst += [2]                 # list 可变，+= 原地扩展
print("list 还是同一个对象吗:", id(lst) == old)

t = (1, [2, 3])
t[1].append(4)             # tuple 不可变指"装的引用不能换"，引用指向的 list 照样能改
print("t =", t)
try:
    t[1] = [9]
except TypeError as e:
    print("TypeError:", e)
```

```text
str 还是同一个对象吗: False
list 还是同一个对象吗: True
t = (1, [2, 3, 4])
TypeError: 'tuple' object does not support item assignment
```

```quiz
多选：下面哪些操作执行后，名字 `x` 仍然指向**原来那个对象**？
- [x] `x = [1]; x += [2]`
- [ ] `x = "ab"; x += "c"`
- [x] `x = [1]; x.append(2)`
- [ ] `x = (1,); x += (2,)`
> list 是可变的，`+=` 和 `append` 都在原对象上原地修改，`id` 不变。
> str 和 tuple 不可变，`+=` 只能造出新对象再把 `x` 重新绑定过去，所以 `x` 已经不是原来的对象了。
```

## 5. 浅拷贝与深拷贝

- **浅拷贝** `copy.copy(x)`（或 `x[:]`、`list(x)`）：只复制最外层容器，元素还是原来那批对象的引用。
- **深拷贝** `copy.deepcopy(x)`：递归复制所有层。

```python
import copy

grid = [[0, 0], [0, 0]]
shallow = copy.copy(grid)      # 只复制外层 list，内层还是同一批对象
deep = copy.deepcopy(grid)     # 递归复制到底

grid[0][0] = 1
print("shallow:", shallow)
print("deep:   ", deep)
print("shallow[0] is grid[0]:", shallow[0] is grid[0])

rows = [[0] * 3] * 3           # * 复制的是引用，三行其实是同一个 list
rows[0][0] = 7
print("rows:", rows)
ok = [[0] * 3 for _ in range(3)]   # 每次循环都新建一个 list
ok[0][0] = 7
print("ok:  ", ok)
```

```text
shallow: [[1, 0], [0, 0]]
deep:    [[0, 0], [0, 0]]
shallow[0] is grid[0]: True
rows: [[7, 0, 0], [7, 0, 0], [7, 0, 0]]
ok:   [[7, 0, 0], [0, 0, 0], [0, 0, 0]]
```

`[[0] * 3] * 3` 的外层 `* 3` 复制的是同一个内层 list 的引用：三行是同一个对象，改一行三行都变。内层 `[0] * 3` 没问题，因为 int 不可变，共享也无妨。

`deepcopy` 用一个 `memo` 字典记录"已经复制过的对象 → 副本"，所以共享引用和循环引用在副本里保持同样的结构，不会无限递归。代价是要遍历整个对象图，对大模型的 state dict 很慢；PyTorch 里复制参数一般用 `t.clone()` 或 `copy.deepcopy(model)` 只在确实需要一份独立模型（如 EMA、teacher model）时用。

## 6. 可变默认参数的坑

函数的默认值在 **`def` 语句执行时只求值一次**，之后每次调用都共用这个对象。

```python
def add_bad(item, bucket=[]):      # 默认值在 def 执行时只求值一次
    bucket.append(item)
    return bucket

print(add_bad("a"))
print(add_bad("b"))
print("默认值藏在这里:", add_bad.__defaults__)

def add_good(item, bucket=None):   # 用不可变的 None 做哨兵，每次调用再新建
    if bucket is None:
        bucket = []
    bucket.append(item)
    return bucket

print(add_good("a"))
print(add_good("b"))
```

```text
['a']
['a', 'b']
默认值藏在这里: (['a', 'b'],)
['a']
['b']
```

```quiz
单选：`def f(x, cache={})` 被调用三次后，`cache` 的情况是？
- [ ] 每次调用都是一个新的空 dict
- [x] 三次调用共用同一个 dict，前面写进去的内容后面还在
- [ ] 第二次调用时报错，因为默认值已被修改
> 默认值在 `def` 执行时求值一次，存在 `f.__defaults__` 里，之后每次不传 `cache` 的调用都拿到同一个 dict。
> Python 不会每次调用重新求值默认参数，也不禁止修改它，所以既不是"每次新建"，也不会报错。
```

## 7. 传参是"传对象引用"

调用 `f(nums)` 时，形参名被绑定到调用方传进来的**同一个对象**：

```python
def mutate(xs):
    xs.append(99)          # 通过引用改了调用方的对象

def rebind(xs):
    xs = [0]               # 只是把函数内的局部名字挪走，调用方不受影响

nums = [1, 2]
mutate(nums); print("after mutate:", nums)
rebind(nums); print("after rebind:", nums)

def bump(n):
    n += 1                 # int 不可变，+= 等于造新对象再重新绑定局部名字
    return n
k = 10
print("bump(k) =", bump(k), " k =", k)
```

```text
after mutate: [1, 2, 99]
after rebind: [1, 2, 99]
bump(k) = 11  k = 10
```

它既不是 C 的"传值"（不复制对象），也不是 C++ 的"传引用"（重新赋值改不到调用方的名字）。规则只有一条：**原地改对象会被看到，重新绑定名字不会**。

## 8. 联系到 PyTorch：别名、`clone()` 与 in-place

tensor 是可变对象，上面所有规则照搬过来：

```python
import torch

a = torch.zeros(3)
b = a                      # 和 list 一样只是多一个名字
c = a.clone()              # 新分配内存并复制数据
b[0] = 1
print("a =", a); print("c =", c)
print("b 和 a 同一块内存:", b.data_ptr() == a.data_ptr())
print("c 和 a 同一块内存:", c.data_ptr() == a.data_ptr())

x = torch.ones(2); p = x.data_ptr()
x += 1                     # in-place：写回原内存
print("x += 1 后地址不变:", x.data_ptr() == p)
x = x + 1                  # out-of-place：新 tensor，名字 x 挪过去
print("x = x + 1 后地址不变:", x.data_ptr() == p)
```

```text
a = tensor([1., 0., 0.])
c = tensor([0., 0., 0.])
b 和 a 同一块内存: True
c 和 a 同一块内存: False
x += 1 后地址不变: True
x = x + 1 后地址不变: False
```

**in-place 操作**指直接改写已有 tensor 的内存，通常以下划线结尾（`add_`、`mul_`、`zero_`），`+=`、`x[i] = v` 也是。它省一次内存分配，但会和 autograd（自动求导）冲突：反向传播要用前向时的某些值，被原地改掉就算不出梯度。

```python
w = torch.ones(2, requires_grad=True)
try:
    w.add_(1)              # autograd 需要 w 的原值来算梯度，所以禁止原地改 leaf
except RuntimeError as e:
    print("RuntimeError:", e)

# sigmoid 反向要用到它自己的输出，原地改掉输出后 autograd 会通过版本号发现
h = torch.ones(2, requires_grad=True)
out = h.sigmoid()
out.mul_(2)
try:
    out.sum().backward()
except RuntimeError as e:
    print("RuntimeError:", str(e).split(";")[0])
```

```text
RuntimeError: a leaf Variable that requires grad is being used in an in-place operation.
RuntimeError: one of the variables needed for gradient computation has been modified by an inplace operation: [torch.FloatTensor [2]], which is output 0 of Sigmoid, is at version 1
```

`version` 是 tensor 的版本计数：每次 in-place 修改加 1，backward 时发现版本对不上就报错。vLLM 这类推理代码里大量 in-place 写 KV cache（缓存的注意力 key / value），因为推理不需要梯度，原地写能省显存。`view`、切片得到的 tensor 也和原 tensor 共享内存，见 [[05 Learning/03 AI & LLM/概念速记/PyTorch 张量内存模型 · contiguous 与 view vs reshape|PyTorch 张量内存模型]]。

```quiz
多选：`a = torch.zeros(3)` 之后，哪些写法得到的 `b` 修改后**会影响** `a`？
- [x] `b = a`
- [ ] `b = a.clone()`
- [x] `b = a[:2]`
- [ ] `b = a + 0`
> `b = a` 是同一个对象的另一个名字；`a[:2]` 是切片 view，和 `a` 共享底层内存，所以改 `b` 都会反映到 `a` 上。
> `clone()` 明确新分配内存并复制；`a + 0` 是 out-of-place 运算，结果是一个新 tensor。这两种 `b` 和 `a` 已经没有关系。
```

## 自测题

> [!question]- `x = [1, 2]; y = x; x = [3]` 之后 `y` 是什么？为什么？
> `[1, 2]`。`x = [3]` 只是把名字 `x` 重新绑定到新 list，`y` 仍指向原来的 list。

> [!question]- 为什么判断空值推荐写 `x is None` 而不是 `x == None`？
> `None` 全局只有一个对象，`is` 直接比身份，结果确定；`==` 会调用对象的 `__eq__`，可能被自定义类改写（例子中的 `AlwaysEqual() == None` 就返回 `True`）。

> [!question]- 训练代码里写 `loss_history = []` 作为函数默认参数，会出什么问题？怎么改？
> 默认值只在 `def` 时创建一次，多次调用会把记录累积到同一个 list。改成 `loss_history=None`，函数体里 `if loss_history is None: loss_history = []`。

> [!question]- 为什么对 `requires_grad=True` 的 leaf tensor 做 `add_` 会报错，而 `w = w + 1` 不会？
> `add_` 原地改写 `w` 的内存，autograd 需要的原值就丢了，所以被禁止；`w + 1` 造出新 tensor，原来的 `w` 不变，只是名字 `w` 重新绑定到了新结果上。

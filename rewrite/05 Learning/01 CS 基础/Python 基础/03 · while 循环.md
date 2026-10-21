---
title: Python · while 循环
description: while 的执行流程与三要素，break/continue/else，for 的底层机制与常见坑
source: CS 61A
updated: 2026-10-22
up: "[[00 索引]]"
tags:
  - Python
---

# while 循环

> **前置知识**：[[02 · 布尔与短路求值]]（循环条件同样按 truthy / falsy 判断）。

> [!abstract] 要点
> - 执行流程：判断条件 → 真就执行整个 body → 回到判断；假就跳出。
> - 三要素：初始化、条件、更新；忘了更新 = 死循环（`Ctrl + C` 中断）。
> - `break` 立刻跳出；`continue` 跳过本轮剩余部分；`else` 只在**没被 break**时执行。
> - 次数已知 / 遍历集合 → `for`；条件驱动、不知道转几圈 → `while`。`for` 本身就是 `while True` + `next()` + 捕获 `StopIteration`。
> - 高频坑：`<` 和 `<=` 差一（off-by-one）、`continue` 跳过了更新语句、用浮点数 `!=` 当终止条件。

例子在 `examples/python/basics/while_*.py`，输出为 Python 3.12 真实运行结果。

## 执行流程

`while` 让一段代码在条件为真时重复执行。语法：

```python
while <condition>:
    <suite>
```

`suite` = 缩进的代码块（Python 用**缩进**代替大括号）。

**执行流程：**

1. 判断 `condition`
2. 真 → 执行整个 body → **回到第 1 步**
3. 假 → 跳出，继续执行循环后面的代码

```python
i = 0
while i < 3:
    print(i)
    i += 1        # 关键！
print('done')
```

```text
0
1
2
done
```

## 三要素（缺一个就出事）

```python
i = 0          # 1. 初始化
while i < 3:   # 2. 条件
    ...
    i += 1     # 3. 更新 ← 忘了这行 = 死循环
```

死循环了按 `Ctrl + C` 中断：终端向进程发送 SIGINT 信号，Python 收到后在当前执行位置抛出 `KeyboardInterrupt`，和普通异常一样沿调用栈向外传播（见 [[01 · 报错与调试]]）。

condition 也吃 truthy/falsy：

```python
while True:        # 无限循环，靠 break 退出
    ...
```

## break / continue / else

```python
i = 0
while i < 10:
    i += 1          # 更新放在最前面，避免被 continue 跳过
    if i % 2 == 0:
        continue    # 跳过本轮剩下的代码，回到条件判断
    if i > 7:
        break       # 立刻跳出整个循环
    print(i)
```

```text
1 3 5 7
```

逐轮看：`i` 依次变成 1–10；偶数被 `continue` 跳过打印；`i` 为 9 时 `9 > 7` 触发 `break`，所以 9 没打印，后面的 10 也不再执行。

| 语句 | 作用 |
|---|---|
| `break` | 立刻结束**整个**循环（只跳出最内层那一个） |
| `continue` | 结束**本轮**，直接回到条件判断 |
| `while ... else` | `else` 块在循环**正常结束**（条件变假）时执行；被 `break` 打断就不执行 |

`else` 的机制：`while` 每轮先判断条件，条件为假时走 `else` 再离开循环；`break` 则是直接跳到整个 `while ... else` 结构**之后**，连 `else` 一起跳过。所以 `else` 的含义是"循环不是被 break 结束的"，可以理解为 "no break"。条件一开始就为假（循环体一次都没执行）时，`else` 也会执行：

```python
def find(xs, target):
    i = 0
    while i < len(xs):
        if xs[i] == target:
            print(f"  在下标 {i} 找到 {target}")
            break
        i += 1
    else:
        # 只有条件自然变假才会走到这里；break 会连同 else 一起跳过
        print(f"  没找到 {target}")

find([4, 7, 9], 7)
find([4, 7, 9], 5)
find([], 5)
```

```text
  在下标 1 找到 7
  没找到 5
  没找到 5
```

`for ... else` 的规则完全相同。最常见的用法是「找没找到」：

```python
n = 7
d = 2
while d * d <= n:
    if n % d == 0:
        print('不是质数')
        break
    d += 1
else:
    print('是质数')     # 没有 break 过才会走到这里
```

**`while True` + `break`**：适合「先做一次，再判断要不要继续」，比如反复要求输入直到合法：

```python
while True:
    s = input('输入一个正整数: ')
    if s.isdigit() and int(s) > 0:
        break
    print('不合法，请重输')
```

**海象运算符 `:=`**（Python 3.8+）：在表达式里赋值并返回这个值。适合"每轮先取一个值、再判断它"的循环，比如逐行读文件：

```python
import io

f = io.StringIO("line1\nline2\n")
# := 让"读一次、判断一次"写在条件里，避免在循环前和循环末尾各写一遍 readline()
while (line := f.readline()):
    print(repr(line))
print("readline() 读到末尾返回:", repr(f.readline()))
```

```text
'line1\n'
'line2\n'
readline() 读到末尾返回: ''
```

空行读出来是 `'\n'`（真值），只有文件末尾才返回 `''`（假值），所以循环恰好在读完时停下。

```quiz
单选：把上面判断质数的代码里的 `n = 7` 改成 `n = 9`，运行后输出什么？
- [x] 只输出 `不是质数`
- [ ] 只输出 `是质数`
- [ ] 先输出 `不是质数`，再输出 `是质数`
- [ ] 什么都不输出
> `d = 2` 时 `9 % 2 != 0`，`d` 变成 3；`3 * 3 <= 9` 仍成立，`9 % 3 == 0`，打印 `不是质数` 并 `break`。被 `break` 打断的循环不会执行 `else`。
> `是质数` 只有在循环正常结束（条件变假、从没 break）时才打印。两句都打印是把 `else` 误解成「循环结束后总会执行」。
```

## while vs for

| | `while` | `for` |
|---|---|---|
| 驱动方式 | 条件驱动：条件为真就继续 | 遍历驱动：把一个序列/可迭代对象走一遍 |
| 适合 | 不知道要转几圈（等用户输入、二分查找、直到收敛） | 次数已知、遍历列表/字符串/字典/`range` |
| 计数变量 | 自己初始化、自己更新 | 自动取下一个值 |
| 死循环风险 | 有（忘了更新） | 基本没有（序列总会走完） |

同一件事的两种写法：

```python
# while：三要素全靠自己
i = 0
while i < 3:
    print(i)
    i += 1

# for：range(3) 产生 0, 1, 2，更新是自动的
for i in range(3):
    print(i)
```

### `for` 的底层：迭代器协议

`for x in xs` 不是靠下标实现的，而是：

1. 调 `iter(xs)` 得到一个**迭代器**（记住"下一个是谁"的对象）；
2. 反复调 `next(迭代器)` 取下一个值，赋给 `x`，执行循环体；
3. 没有下一个时，`next` 抛出 `StopIteration`，`for` 捕获它并结束循环。

用 `while` 手写一遍，就是 `for` 的等价形式：

```python
words = ["a", "b", "c"]

# for 循环在底层就是这个 while：先拿迭代器，反复 next，直到 StopIteration
it = iter(words)
while True:
    try:
        w = next(it)
    except StopIteration:
        break
    print(w, end=" ")
print()

it = iter(words)
print(next(it), next(it), next(it))
try:
    next(it)
except StopIteration:
    print("第 4 次 next：StopIteration")
```

```text
a b c 
a b c
第 4 次 next：StopIteration
```

这就是 `for` "基本没有死循环风险"的原因：更新（`next`）和终止条件（`StopIteration`）都由迭代器负责。任何实现了这个协议的对象（list、str、dict、文件、`range`、生成器）都能放进 `for`，见 [[05 Learning/01 CS 基础/AI Infra 前置知识/02 · Python 迭代器与生成器|迭代器与生成器]]。

```quiz
单选：`for x in xs:` 在什么时候结束？
- [ ] 下标到达 `len(xs)` 时，由 `for` 自己比较下标和长度
- [x] 迭代器的 `next()` 抛出 `StopIteration`，`for` 捕获它后结束
- [ ] 遇到值为 `None` 的元素时
> `for` 只认迭代器协议：反复调用 `next()`，直到它抛出 `StopIteration`。下标、长度是 list 迭代器内部的实现细节，生成器、文件这些没有长度的对象也能用 `for`。
> 元素是 `None` 不影响循环，`[None, None]` 会正常循环两轮。
```

`range` 速记：`range(stop)` 从 0 到 `stop-1`；`range(start, stop)` 含头不含尾；`range(start, stop, step)` 步长可以为负，如 `range(5, 0, -1)` → 5 4 3 2 1。`range` 不会先生成一个列表，而是按需算出下一个数，所以 `range(10**9)` 也不占内存。

## 常见坑

| 坑 | 例子 | 修法 |
|---|---|---|
| 差一（off-by-one） | 想打印 1 到 10，写成 `while i < 10` | 想清楚边界：含 10 用 `<=`，或写 `range(1, 11)` |
| `continue` 跳过了更新 | `if ...: continue` 写在 `i += 1` 前面 → 死循环 | 更新放在循环体开头，或改用 `for` |
| 更新写错方向 | `while i > 0: i += 1` | 检查条件和更新是否「越走越接近结束」 |
| 浮点数当终止条件 | `x = 0.0; while x != 1.0: x += 0.1` 永远停不下来（0.1 不能精确表示） | 用 `<`、`>` 比较，或改用整数计数 |
| 边遍历边删除列表元素 | `for x in xs: if ...: xs.remove(x)` 会跳过元素 | 遍历副本 `for x in xs[:]`，或用列表推导式生成新列表 |
| 手动维护下标 | `for i in range(len(xs)): print(i, xs[i])` | `for i, x in enumerate(xs):` |

### 浮点数为什么不能用 `!=` 终止

浮点数用二进制存储，`0.1` 这样的十进制小数在二进制里是无限循环小数，只能存一个最接近的近似值。每次 `+= 0.1` 都带一点误差，累加后不会恰好等于 `1.0`：

```python
from decimal import Decimal

print("0.1 实际存的是:", Decimal(0.1))   # 二进制只能近似十进制的 0.1
x = 0.0
steps = 0
while x < 1.0:                          # 用 < 而不是 !=，即使有误差也一定会停
    x += 0.1
    steps += 1
print("steps =", steps, " x =", x)
print("0.1 + 0.2 =", 0.1 + 0.2)
```

```text
0.1 实际存的是: 0.1000000000000000055511151231257827021181583404541015625
steps = 11  x = 1.0999999999999999
0.1 + 0.2 = 0.30000000000000004
```

改成 `<` 之后循环能停，但跑了 **11** 轮而不是预期的 10 轮：第 10 轮后 `x` 是 `0.9999999999999999`，仍然小于 `1.0`。所以需要精确次数时，用整数计数（`for k in range(10): x = k * 0.1`），比较浮点数相等用 `math.isclose(a, b)`。

### 边遍历边删除为什么会跳过元素

`for` 对 list 的迭代器内部只记一个下标，每轮 `+1`，并不知道列表被改过。删除一个元素后，后面的元素整体左移一位，下一轮的下标就越过了刚补上来的那个元素：

```python
xs = [1, 2, 2, 3]
for x in xs:
    if x == 2:
        xs.remove(x)    # 删除让后面的元素整体左移，而迭代器的下标照常 +1，于是跳过一个
print("边遍历边删:", xs)

xs = [1, 2, 2, 3]
i = 0
while i < len(xs):
    print(f"  i={i}, xs[i]={xs[i]}, xs={xs}")
    if xs[i] == 2:
        xs.pop(i)       # 手动模拟同样的过程，能看见 i=1 删完后 i=2 已经越过了第二个 2
    i += 1

xs = [1, 2, 2, 3]
print("列表推导式:", [x for x in xs if x != 2])
```

```text
边遍历边删: [1, 2, 3]
  i=0, xs[i]=1, xs=[1, 2, 2, 3]
  i=1, xs[i]=2, xs=[1, 2, 2, 3]
  i=2, xs[i]=3, xs=[1, 2, 3]
列表推导式: [1, 3]
```

`i=1` 时删掉第一个 2，第二个 2 移到下标 1；下一轮 `i=2` 直接看到 3，第二个 2 被跳过。修法：遍历副本 `for x in xs[:]`，或用列表推导式生成新列表（更常用）。dict 和 set 更严格，遍历时改变大小会直接抛 `RuntimeError: dictionary changed size during iteration`。

```quiz
单选：对 `xs = [2, 2, 2]` 执行 `for x in xs: xs.remove(x)` 之后，`xs` 是什么？
- [ ] `[]`
- [x] `[2]`
- [ ] `[2, 2]`
- [ ] 抛出 `RuntimeError`
> 第一轮下标 0 删掉一个 2，列表变 `[2, 2]`；第二轮下标 1 删掉一个，列表变 `[2]`；第三轮下标 2 已超出长度，迭代结束，剩下 `[2]`。
> 以为得到 `[]` 是假设每个元素都会被访问到；`[2, 2]` 是以为只删了一次。list 遍历时改大小不会报错，`RuntimeError` 是 dict 和 set 的行为。
```

```quiz
多选：下面哪些循环**永远不会停**？
- [x] `x = 0.0`，`while x != 1.0: x += 0.1`
- [x] `i = 0`，`while i < 5:` 循环体里先 `if i == 2: continue`，再 `i += 1`
- [ ] `i = 5`，`while i > 0: i -= 1`
- [ ] `i = 0`，`while i < 10: i += 3`
> `0.1` 不能被二进制浮点精确表示，累加十次得到的是 `0.9999999999999999` 而不是 `1.0`，`!=` 永远成立。第二个循环在 `i == 2` 时 `continue` 跳过了 `i += 1`，`i` 永远停在 2。
> `i -= 1` 让 `i` 越来越接近 0，第五轮后条件变假。`i += 3` 依次得到 3、6、9、12，虽然跳过了 10，但条件是 `<` 而不是 `!=`，到 12 时照样退出。
```


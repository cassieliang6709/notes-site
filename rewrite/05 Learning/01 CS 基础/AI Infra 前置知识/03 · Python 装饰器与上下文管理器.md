---
title: Python 装饰器与上下文管理器
description: 闭包、装饰器叠加与类装饰器、with 协议、ExitStack、no_grad
updated: 2026-10-22
tags:
  - Python
  - AI-Infra
  - PyTorch
---

# Python 装饰器与上下文管理器

> **前置知识**：函数、`*args` / `**kwargs`、`try` / `finally`；名字绑定见 [[05 Learning/01 CS 基础/AI Infra 前置知识/01 · Python 名字、对象与引用|名字、对象与引用]]，`yield` 的执行机制见 [[05 Learning/01 CS 基础/AI Infra 前置知识/02 · Python 迭代器与生成器|迭代器与生成器]]。

> [!abstract] 要点
> - 函数是普通对象；**闭包**让内层函数通过 cell 记住外层变量（记的是变量，不是当时的值）
> - `@deco` 等价于 `f = deco(f)`，在 `def` 执行时就发生；多个装饰器**自下而上应用、自上而下进入**；用 `functools.wraps` 保留元信息
> - 带参数的装饰器多一层：`@repeat(3)` 先调用 `repeat(3)` 得到真正的装饰器；类也能当装饰器（实例可调用），装饰器也能装饰类
> - `with` 进入调 `__enter__`，离开时（包括出异常）一定调 `__exit__`；`__exit__` 返回真值就吞掉异常；数量不定的资源用 `ExitStack`
> - `torch.no_grad()` 既是上下文管理器又是装饰器，临时关掉 autograd 记录

例子在 `examples/python/03_decorators/`，输出均为实际运行结果（Python 3.12；PyTorch 例子用 CPU 版 torch）。

## 1. 函数是一等对象

**一等对象**（first-class object）指函数和 int、list 一样是普通值：能贴名字、传进函数、放进容器、作为返回值。装饰器、回调、按配置字符串选激活函数，都建立在这一点上。

```python
def relu(x):
    return max(0, x)

def apply(f, xs):              # 函数可以当参数传进来
    return [f(x) for x in xs]

act = relu                      # 函数也只是一个对象，可以再贴一个名字
print(act is relu, act.__name__)
print(apply(act, [-2, 3]))
table = {"relu": relu}          # 放进 dict，配置里写字符串就能查到函数
print(table["relu"](-5))
```

```text
True relu
[0, 3]
0
```

`def relu` 做的事是：创建一个函数对象，再把名字 `relu` 绑定到它。`act = relu` 只是给同一个对象多贴一个名字，`__name__` 仍是定义时的 `relu`。

## 2. 闭包

内层函数能读外层函数的局部变量，外层返回后这些变量仍被"带着走"，这叫**闭包**（closure）。它让函数自带一小份私有状态，不用写类或全局变量；装饰器的包装函数就是靠闭包记住被包的原函数。

```python
def make_counter():
    count = 0
    def inc():
        nonlocal count          # 没有 nonlocal，count += 1 会被当成新的局部变量
        count += 1
        return count
    return inc

c1, c2 = make_counter(), make_counter()
print(c1(), c1(), c2())         # 每次调用 make_counter 都有一份独立的 count

# 闭包捕获的是变量本身，不是当时的值
fs = [lambda: i for i in range(3)]
print([f() for f in fs])
fs = [lambda i=i: i for i in range(3)]   # 用默认参数在定义时把值固定下来
print([f() for f in fs])
```

```text
1 2 1
[2, 2, 2]
[0, 1, 2]
```

**怎么工作**：编译时 Python 发现 `count` 被内层函数引用，就不把它放在外层帧的普通局部变量槽里，而是放进一个 **cell** 对象。外层函数和内层函数都通过这个 cell 读写 `count`。内层函数对象的 `__closure__` 持有 cell 的引用，所以外层帧销毁后 cell 还活着。

```python
def make_counter():
    count = 0
    def inc():
        nonlocal count
        count += 1
        return count
    return inc

c = make_counter()
# 外层返回后 count 没有消失：它住在 cell 对象里，inc 通过 __closure__ 持有这个 cell
print("自由变量名:", c.__code__.co_freevars)
print("cell 里的值:", c.__closure__[0].cell_contents)
c(); c()
print("调用两次后:", c.__closure__[0].cell_contents)

# 循环里的 lambda 共享同一个 cell，所以读到的是同一个变量的最新值
def make_fs():
    fs = []
    for i in range(3):
        fs.append(lambda: i)
    return fs
fs = make_fs()
print("三个闭包共享同一个 cell:", fs[0].__closure__[0] is fs[2].__closure__[0])
```

```text
自由变量名: ('count',)
cell 里的值: 0
调用两次后: 2
三个闭包共享同一个 cell: True
```

这也解释了 `[2, 2, 2]`：循环变量 `i` 只有一个 cell，三个 lambda 共享它，调用时读到的是循环结束后的值。`lambda i=i: i` 把当时的值存成默认参数（定义时求值），就不再依赖 cell。`nonlocal` 的作用是告诉编译器"这里的 `count` 是外层那个 cell"，否则 `count += 1` 里的赋值会让 `count` 被当成内层的新局部变量，读取时抛 `UnboundLocalError`。

```quiz
单选：`fs = [lambda: i for i in range(3)]` 之后 `[f() for f in fs]` 为什么是 `[2, 2, 2]`？
- [ ] lambda 只创建了一次，三个元素是同一个函数
- [x] 三个 lambda 捕获的是同一个变量 `i`，调用时 `i` 已是循环结束时的 2
- [ ] 列表推导式缓存了 lambda 的返回值
> 闭包记住的是变量，不是定义时的值。调用时才读 `i`，循环早已结束，`i` 是 2。
> 三个 lambda 是不同的函数对象，只是读同一个变量；Python 也不缓存返回值。
```

## 3. 装饰器与 `functools.wraps`

**装饰器**（decorator）是接收一个函数、返回包装后新函数的函数。`@log_calls` 写在 `def add` 上面，等价于 `add = log_calls(add)`；包装函数靠闭包记住原函数 `func`。它解决的问题是：把日志、计时、缓存、权限检查、关梯度这类"和业务无关但到处要用"的逻辑写一次，套到任意函数上，不改函数本身。

```python
import functools

def log_calls(func):
    def wrapper(*args, **kwargs):     # *args/**kwargs 让它能包任何签名的函数
        print(f"call {func.__name__}{args}")
        return func(*args, **kwargs)
    return wrapper

@log_calls
def add(a, b):
    """两数相加"""
    return a + b

print(add(1, 2))
print("名字变成了:", add.__name__, "| doc:", add.__doc__)

def log_calls_wraps(func):
    @functools.wraps(func)            # 把 __name__/__doc__ 等元信息抄回来
    def wrapper(*args, **kwargs):
        print(f"call {func.__name__}{args}")
        return func(*args, **kwargs)
    return wrapper

@log_calls_wraps
def mul(a, b):
    """两数相乘"""
    return a * b

print("名字保留:", mul.__name__, "| doc:", mul.__doc__)
```

```text
call add(1, 2)
3
名字变成了: wrapper | doc: None
名字保留: mul | doc: 两数相乘
```

不加 `wraps`，报错栈、日志、`help()` 里看到的都是 `wrapper`。`functools.wraps(func)` 本身是个带参数的装饰器，内部调用 `functools.update_wrapper(wrapper, func)`：把 `__module__`、`__name__`、`__qualname__`、`__doc__` 等属性复制到 `wrapper` 上，合并 `__dict__`，并设置 `wrapper.__wrapped__ = func`。`inspect.signature` 会沿着 `__wrapped__` 找到原函数的签名，需要绕过装饰器测原函数时也可以直接调 `f.__wrapped__`。

**执行时机**：装饰发生在 `def` 语句执行时，通常就是模块被 import 时，而不是函数被调用时。所以装饰器里直接写的代码（`wrapper` 之外的部分）每个函数只跑一次，适合做注册；放在 `wrapper` 里的才会每次调用都跑。

```quiz
多选：用**没有** `functools.wraps` 的 `@log_calls` 装饰 `add` 后，哪些说法正确？
- [x] `add.__name__` 变成了 `"wrapper"`
- [x] 名字 `add` 现在指向 `log_calls` 返回的内层函数
- [ ] 原来的 `add` 函数对象被销毁了，`wrapper` 调用不到它
- [ ] `add(1, 2)` 的返回值变成 `None`
> `@log_calls` 就是 `add = log_calls(add)`，名字 `add` 被重新绑定到 `wrapper`，`__name__` 也就是 `wrapper`。
> 原函数被闭包变量 `func` 引用着，没被销毁；`wrapper` 把 `func(...)` 的结果原样返回。
```

## 4. 带参数的装饰器

`@repeat(3)` 先执行 `repeat(3)`，它的返回值才是真正的装饰器，所以要三层。`@functools.lru_cache(maxsize=128)` 就是这种形式。

```python
import functools

def repeat(n):                        # 第 1 层：接收装饰器自己的参数
    def decorator(func):              # 第 2 层：接收被装饰的函数
        @functools.wraps(func)
        def wrapper(*args, **kwargs): # 第 3 层：真正被调用的那个
            return [func(*args, **kwargs) for _ in range(n)]
        return wrapper
    return decorator

@repeat(3)                            # 等价于 hi = repeat(3)(hi)
def hi(name):
    return f"hi {name}"

print(hi("GPU"))
```

```text
['hi GPU', 'hi GPU', 'hi GPU']
```

`@` 后面可以是任意表达式（3.9 起），Python 先求值这个表达式，再把函数传给结果。所以 `@repeat(3)` 和 `@repeat` 是两回事：写成 `@repeat` 会把函数本身当成 `n` 传进去，得到的 `hi` 其实是 `decorator`（`hi.__name__` 是 `"decorator"`）；调用 `hi("GPU")` 不报错，而是返回一个把字符串当成被包函数的 `wrapper`，错误被推迟到更晚的地方才暴露。常见坑：`@torch.no_grad()` 带括号，`@functools.wraps(func)` 带参数，`@staticmethod` 不带括号，要看它是"装饰器"还是"返回装饰器的函数"。

## 5. 多个装饰器的叠加顺序

一个函数上叠多个装饰器时，**应用顺序**和**调用时进入的顺序**相反：

- 应用（定义时）：自下而上。离 `def` 最近的先包。`@A @B def f` 等价于 `f = A(B(f))`。
- 调用（运行时）：自上而下进入，自下而上离开。最外层是 `A` 的 `wrapper`，它先执行自己的前半段，再调用 `B` 的 `wrapper`，最后才到原函数，像洋葱一样一层层剥进去再出来。

```python
import functools

def tag(name):
    def decorator(func):
        print(f"应用 @{name}，包住 {func.__name__}")
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            print(f"  进入 {name}")
            result = func(*args, **kwargs)
            print(f"  离开 {name}")
            return result
        return wrapper
    return decorator

@tag("A")
@tag("B")
def work():
    print("    work 本体")

print("--- 调用 ---")
work()

# 叠加写法就是嵌套调用，离函数最近的先应用
def work2():
    print("    work2 本体")
work2 = tag("A")(tag("B")(work2))

# wraps 还会留下 __wrapped__，指向被包的那一层
print("work.__name__:", work.__name__)
inner = work.__wrapped__.__wrapped__
print("剥两层:", inner.__name__, "| 还能再剥吗:", hasattr(inner, "__wrapped__"))
```

```text
应用 @B，包住 work
应用 @A，包住 work
--- 调用 ---
  进入 A
  进入 B
    work 本体
  离开 B
  离开 A
应用 @B，包住 work2
应用 @A，包住 work2
work.__name__: work
剥两层: work | 还能再剥吗: False
```

`work2` 手写的嵌套调用打印出同样的应用顺序，说明叠加写法只是语法糖。每层都用了 `wraps`，所以最外层的 `__name__` 仍是 `work`，`__wrapped__` 一层层指向内层，剥两层得到没有 `__wrapped__` 的原函数。

顺序会影响行为。例如 `@timer` 叠在 `@lru_cache` 上面，测到的是"含缓存命中"的耗时；反过来放，`timer` 的包装函数被缓存，命中缓存时根本不会计时。用一个只打印的 `timer` 验证（`ex14_stack_cache_timer.py`）：

```python
import functools

def timer(func):
    @functools.wraps(func)
    def wrapper(*args):
        print(f"  [timer] 计时 {func.__name__}{args}")
        return func(*args)
    return wrapper

@timer                       # 外层：每次调用都经过 timer，缓存命中也会被计时
@functools.lru_cache(maxsize=None)
def a(x):
    return x * 2

@functools.lru_cache(maxsize=None)   # 外层：缓存的是 timer 的 wrapper，命中时 timer 根本不执行
@timer
def b(x):
    return x * 2

print("timer 在外:"); a(1); a(1)
print("lru_cache 在外:"); b(1); b(1)
```

```text
timer 在外:
  [timer] 计时 a(1,)
  [timer] 计时 a(1,)
lru_cache 在外:
  [timer] 计时 b(1,)
```

第二次调用 `b(1)` 命中缓存，直接返回结果，内层的 `timer` 一次都没执行。`@property`、`@staticmethod`、`@classmethod` 这类改变"函数怎么被访问"的装饰器一般放在最上面（最后应用）。

```quiz
单选：`@A` 在上、`@B` 在下装饰 `f`，调用 `f()` 时打印顺序是什么（每个装饰器在调用前后各打印一次）？
- [ ] 进入 B、进入 A、f、离开 A、离开 B
- [x] 进入 A、进入 B、f、离开 B、离开 A
- [ ] 进入 A、离开 A、进入 B、离开 B、f
- [ ] 进入 B、进入 A、f、离开 B、离开 A
> 定义时 `f = A(B(f))`，`B` 先应用、在内层；名字 `f` 最终指向 `A` 的 `wrapper`，所以调用先进入 A，再由 A 调用内层的 B，最后到原函数，返回时反向离开。
> 把应用顺序（B 先）误当成调用顺序，就会选"进入 B 在前"；装饰器之间是嵌套关系，不是依次各执行一遍。
```

## 6. 类装饰器：两种含义

"类装饰器"在不同资料里指两件不同的事。

**含义 1：用类实现装饰器**。`@CountCalls` 等价于 `square = CountCalls(square)`，名字 `square` 变成了一个 `CountCalls` 实例；实例定义了 `__call__`，所以能像函数一样调用。好处是状态（调用次数、缓存）存在实例属性上，比闭包里的 `nonlocal` 更直观，也方便从外部读取（`square.calls`）。

**含义 2：装饰一个类**。装饰器接收的是类对象，返回一个类（通常是改过的原类）。常见用途：注册到全局表、给类自动添加方法。标准库的 `@dataclass` 就是这一种：读类上的字段注解，生成 `__init__`、`__repr__`、`__eq__` 后返回原类。

```python
import functools

# 含义 1：用类实现装饰器。实例本身可调用，状态存在实例属性上
class CountCalls:
    def __init__(self, func):
        functools.update_wrapper(self, func)   # 类里没法写 @wraps，用它的函数版本
        self.func = func
        self.calls = 0
    def __call__(self, *args, **kwargs):
        self.calls += 1
        return self.func(*args, **kwargs)

@CountCalls
def square(x):
    return x * x

print(square(3), square(4), "| calls =", square.calls, "| type:", type(square).__name__)

# 坑：放到方法上时，实例没有 __get__，不会把 self 绑定进去
class Model:
    @CountCalls
    def forward(self, x):
        return x + 1
try:
    Model().forward(1)
except TypeError as e:
    print("TypeError:", e)

# 补上描述符协议：通过实例访问时返回绑定了 obj 的可调用对象
class CountCallsMethod(CountCalls):
    def __get__(self, obj, objtype=None):
        if obj is None:
            return self
        return functools.partial(self, obj)

class Model2:
    @CountCallsMethod
    def forward(self, x):
        return x + 1
m = Model2()
print("修好后:", m.forward(1), m.forward(2), "| calls =", Model2.forward.calls)

# 含义 2：装饰一个类。接收类、返回类（通常是改过的同一个类）
REGISTRY = {}
def register(cls):
    REGISTRY[cls.__name__.lower()] = cls       # 配置里写字符串就能找到类
    cls.describe = lambda self: f"<{type(self).__name__}>"
    return cls

@register
class Linear:
    pass

print("REGISTRY:", REGISTRY)
print("加上的方法:", REGISTRY["linear"]().describe())
```

```text
9 16 | calls = 2 | type: CountCalls
TypeError: Model.forward() missing 1 required positional argument: 'x'
修好后: 2 3 | calls = 2
REGISTRY: {'linear': <class '__main__.Linear'>}
加上的方法: <Linear>
```

**坑：类实现的装饰器用在方法上**。函数之所以能变成绑定方法，是因为函数对象实现了描述符协议的 `__get__`：通过实例 `m.forward` 访问时，`__get__` 返回一个把 `m` 绑定为第一个参数的方法对象。`CountCalls` 实例没有 `__get__`，`Model().forward` 拿到的就是这个实例本身，调用 `forward(1)` 时 `self` 没被传入，`1` 被当成 `self`，于是报缺少参数 `x`。`CountCallsMethod` 补上 `__get__`，用 `functools.partial(self, obj)` 把实例绑定进去就修好了。用函数写的装饰器返回的 `wrapper` 是普通函数，天然有 `__get__`，没有这个问题。

```quiz
多选：关于例子里的两种类装饰器，哪些说法正确？
- [x] `@CountCalls` 之后，`square` 是 `CountCalls` 的实例，靠 `__call__` 才能被调用
- [x] `@register` 接收的是类 `Linear` 本身，返回的也是同一个类
- [ ] `@CountCalls` 直接用在方法上能正常工作，因为类实例会自动绑定 `self`
- [ ] 装饰类的装饰器必须返回原类的一个实例
> 用类实现装饰器时，`@` 调用的是类的构造函数，得到的是实例，`__call__` 让实例可调用；装饰类时 `register(cls)` 修改并返回类对象。
> 没有 `__get__` 的可调用对象放进类里不会变成绑定方法，例子里报 `missing 1 required positional argument`；装饰类返回的是类而不是实例，否则 `Linear()` 就没法再构造对象了。
```

## 7. 实用例子：计时装饰器

性能分析时常给函数套一个计时器：

```python
import functools
import time

def timer(func):
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        start = time.perf_counter()   # perf_counter 是单调高精度时钟，适合测耗时
        try:
            return func(*args, **kwargs)
        finally:                      # 即使 func 抛异常也要把耗时打出来
            ms = (time.perf_counter() - start) * 1000
            print(f"{func.__name__} took {ms:.1f} ms")
    return wrapper

@timer
def slow_sum(n):
    return sum(range(n))

print(slow_sum(10_000_000))
```

```text
slow_sum took 264.6 ms
49999995000000
```

耗时随机器不同。`finally` 在 `return` 把值交回调用方之前执行，所以耗时先于结果打印。`time.time()` 是墙上时钟，可能被系统校时调整，测时间间隔要用 `perf_counter()`。测 GPU 代码时还要先 `torch.cuda.synchronize()`，否则测到的只是 kernel 的发射时间。

## 8. `with` 语句与 `__enter__` / `__exit__`

**上下文管理器**（context manager）是实现了 `__enter__` / `__exit__` 的对象。它解决的问题是"成对操作"：打开 / 关闭、加锁 / 解锁、关梯度 / 恢复梯度，后半步必须在任何情况下执行。`with obj as x:` 进入时调 `obj.__enter__()`，返回值赋给 `x`；离开时**不论是否出异常**都调 `obj.__exit__(exc_type, exc, tb)`，它返回真值表示异常已处理。

`with` 大致等价于：

```python
mgr = obj
x = mgr.__enter__()        # 这里抛异常就不会调用 __exit__
try:
    ...  # 代码块
except BaseException as e:
    if not mgr.__exit__(type(e), e, e.__traceback__):
        raise              # __exit__ 返回假值才继续抛
else:
    mgr.__exit__(None, None, None)
```

```python
class Resource:
    def __init__(self, name, suppress=False):
        self.name = name
        self.suppress = suppress
    def __enter__(self):
        print(f"enter {self.name}")
        return self                    # 这个返回值就是 as 后面拿到的东西
    def __exit__(self, exc_type, exc, tb):
        print(f"exit {self.name}, exc_type={exc_type.__name__ if exc_type else None}")
        return self.suppress           # 返回真值 = 异常到此为止，不再往外抛

with Resource("A") as r:
    print("body uses", r.name)

with Resource("C", suppress=True):
    raise ValueError("被吞掉")
print("C 的异常没有传出来")
```

```text
enter A
body uses A
exit A, exc_type=None
enter C
exit C, exc_type=ValueError
C 的异常没有传出来
```

`with open(...) as f` 能保证文件关闭，靠的就是这个机制。`with A() as a, B() as b:` 等价于两层嵌套的 `with`，退出时先 `B` 后 `A`。

```quiz
多选：关于 `with obj as x:`，哪些说法正确？
- [x] `x` 是 `obj.__enter__()` 的返回值，不一定是 `obj` 本身
- [x] 代码块里抛出异常时，`__exit__` 仍然会被调用
- [ ] `__exit__` 只在代码块正常结束时调用
- [ ] 定义了 `__exit__`，块里的异常就一定会被吞掉
> `as` 绑定 `__enter__` 的返回值，例子里是 `self`，也可以是别的对象。`C` 的块里抛了异常，`exit C` 照样打印。
> 异常是否被吞掉取决于 `__exit__` 的返回值：返回 `True`（如 `C`）才吞掉；返回 `False` 或 `None`，异常照常往外抛。
```

## 9. 异常在 `__exit__` 里如何被吞掉

代码块抛异常时，Python 把 `(异常类型, 异常对象, traceback)` 传给 `__exit__`，然后看它的返回值：

- **真值**（`True`、非空对象……）：异常被视为已处理，从 `with` 语句之后继续执行。代码块里异常发生点之后的语句不会再执行。
- **假值**（`False`、`None`，包括不写 `return`）：异常继续往外传播。
- `__exit__` 自己抛出新异常：新异常替换原异常往外抛，原异常挂在新异常的 `__context__` 上。

只吞掉预期的异常类型，其余照常传出，这是 `__exit__` 里按 `exc_type` 判断的意义。标准库的 `contextlib.suppress(*exceptions)` 就是现成实现。用 `@contextmanager` 写时，代码块的异常会在 `yield` 处重新抛出：`except` 捕获后不再 `raise` 就等于吞掉，不捕获就等于传出。

```python
import contextlib

class Quiet:
    def __enter__(self):
        return self
    def __exit__(self, exc_type, exc, tb):
        # 只吞 KeyError，其他异常返回 False 继续往外抛
        return exc_type is not None and issubclass(exc_type, KeyError)

with Quiet():
    {}["missing"]
    print("这行不会执行")      # 异常发生后块内剩余语句直接跳过
print("1) KeyError 被吞，with 之后的代码照常运行")
try:
    with Quiet():
        1 / 0
except ZeroDivisionError:
    print("2) ZeroDivisionError 照常传出")

# 坑：习惯性 return self，self 是真值，于是吞掉了所有异常
class Leaky:
    def __enter__(self):
        return self
    def __exit__(self, *exc):
        return self
with Leaky():
    raise RuntimeError("bug 被藏起来了")
print("3) Leaky 吞掉了 RuntimeError")

# contextlib.suppress：现成的"吞指定异常"
import os
with contextlib.suppress(FileNotFoundError):
    os.remove("/no/such/file")
print("4) suppress 吞掉 FileNotFoundError")

# @contextmanager 里：捕获了不 raise = 吞掉；不捕获 = 传出
@contextlib.contextmanager
def ignore(exc_cls):
    try:
        yield
    except exc_cls as e:
        print(f"   在 yield 处收到 {type(e).__name__}，不再 raise")

with ignore(ValueError):
    int("x")
print("5) contextmanager 版吞掉了 ValueError")

# __enter__ 里抛异常：还没进入 with，__exit__ 不会被调用
class BadEnter:
    def __enter__(self):
        raise OSError("enter 失败")
    def __exit__(self, *exc):
        print("不会打印")
try:
    with BadEnter():
        pass
except OSError as e:
    print("6) OSError:", e, "| __exit__ 没被调用")
```

```text
1) KeyError 被吞，with 之后的代码照常运行
2) ZeroDivisionError 照常传出
3) Leaky 吞掉了 RuntimeError
4) suppress 吞掉 FileNotFoundError
   在 yield 处收到 ValueError，不再 raise
5) contextmanager 版吞掉了 ValueError
6) OSError: enter 失败 | __exit__ 没被调用
```

常见坑：

- `Leaky` 的 `__exit__` 习惯性写了 `return self`，对象默认是真值，于是所有异常（包括 bug）都被悄悄吞掉。`__exit__` 没有特殊需要就不写 `return`（返回 `None`）。
- `__enter__` 里抛异常时，`with` 还没进入，`__exit__` 不会被调用（情况 6）。所以 `__enter__` 里如果分几步获取资源，前几步获取到的要自己清理，或者用下面的 `ExitStack`。
- `suppress` 只适合"这个异常确实可以忽略"的场景（删一个可能不存在的文件）。吞掉范围要尽量小，`suppress(Exception)` 会把真正的错误也藏起来。

```quiz
单选：`__exit__` 里写了 `return self`（`self` 是普通对象），代码块里 `raise RuntimeError(...)`，结果是什么？
- [ ] `RuntimeError` 照常传出，因为 `__exit__` 没有写 `return True`
- [x] 异常被吞掉，`with` 之后的代码继续执行
- [ ] Python 报 `TypeError`，`__exit__` 只能返回 `bool`
> Python 只看返回值的真假，普通对象默认是真值，效果和 `return True` 一样，例子里 `Leaky` 吞掉了 `RuntimeError`。
> 不要求返回 `bool`，任何对象都按真值判断；"没写 `return True` 就不吞"是误解，问题恰恰出在把 `self` 这个真值返回了。
```

```quiz
多选：下面哪些写法会让代码块里的 `ValueError` **不再**传出 `with`？
- [x] `with contextlib.suppress(ValueError):`
- [x] `@contextmanager` 函数里用 `try: yield` / `except ValueError: pass` 包住 `yield`
- [ ] `__exit__` 里打印异常信息后不写 `return`
- [ ] `@contextmanager` 函数里用 `try: yield` / `finally: 清理` 包住 `yield`
> `suppress` 的 `__exit__` 在异常类型匹配时返回真值；`@contextmanager` 里 `except` 捕获后不再 `raise`，生成器正常结束，包装器就把它当作已处理。
> 不写 `return` 等于返回 `None`，是假值，异常继续传播；`finally` 只做清理，不捕获异常，执行完异常照样往外抛。
```

## 10. `contextlib.contextmanager`

`@contextlib.contextmanager` 用生成器函数代替类：`yield` 之前相当于 `__enter__`，`yield` 出的值给 `as`，之后相当于 `__exit__`。

```python
import contextlib
import time

@contextlib.contextmanager
def timed(label):
    start = time.perf_counter()        # yield 之前 = __enter__
    try:
        yield label.upper()            # yield 出去的值 = as 拿到的值
    finally:                           # yield 之后 = __exit__；放 finally 里出错也会执行
        print(f"[{label}] {(time.perf_counter() - start) * 1000:.1f} ms")

with timed("matmul") as tag:
    print("tag =", tag)
    s = sum(i * i for i in range(1_000_000))
```

```text
tag = MATMUL
[matmul] 81.6 ms
```

**怎么工作**：`contextmanager` 把生成器包成一个上下文管理器对象。它的 `__enter__` 调用 `next(gen)`，跑到 `yield` 并返回 `yield` 出的值；正常退出时 `__exit__` 再调一次 `next(gen)`，期望生成器就此结束；有异常时 `__exit__` 调用 `gen.throw(exc)`，让异常在 `yield` 那一行重新抛出。所以清理代码要放进 `finally`，否则出异常时执行不到。生成器只能 `yield` 一次，`yield` 两次会报 `RuntimeError: generator didn't stop`。

`@contextmanager` 生成的对象还能直接当装饰器用（它继承了 `contextlib.ContextDecorator`）：`@timed("step")` 会在每次调用函数时套一层 `with timed("step"):`。

## 11. `contextlib.ExitStack`

`with` 语句要求在写代码时就知道有几个资源。打开数量运行时才确定的文件（N 个数据分片、N 个 checkpoint），或者某些资源只在条件满足时才需要，就用 **`ExitStack`**：它本身是一个上下文管理器，内部维护一个"待清理"栈。

- `stack.enter_context(cm)`：调用 `cm.__enter__()` 并返回结果，同时把 `cm.__exit__` 压栈。
- `stack.callback(func, *args)`：压入任意清理函数。
- 离开 `with ExitStack()` 时按**后进先出**依次调用栈里的清理函数，即使其中某个清理抛异常，后面的仍会执行。
- `stack.pop_all()`：把栈里的清理责任转移到一个新的 `ExitStack` 并返回，原来的栈清空。用于"全部获取成功才交给调用方，中途失败就全部回滚"。

```python
import contextlib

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
        return False

print("1) 数量运行时才知道的资源")
names = ["shard0", "shard1", "shard2"]
with contextlib.ExitStack() as stack:
    files = [stack.enter_context(Res(n)) for n in names]
    stack.callback(print, "  callback：也按后进先出执行")
    print("  使用", [f.name for f in files])

print("2) 中途有一个打开失败")
try:
    with contextlib.ExitStack() as stack:
        for n, bad in [("a", False), ("b", False), ("c", True)]:
            stack.enter_context(Res(n, fail=bad))
except OSError as e:
    print("  OSError:", e)

print("3) pop_all：全部成功才把清理责任交出去")
def open_all(names):
    with contextlib.ExitStack() as stack:
        rs = [stack.enter_context(Res(n)) for n in names]
        return rs, stack.pop_all()     # 转移后，离开 with 不再关闭它们
rs, cleanup = open_all(["x", "y"])
print("  函数返回了，资源还开着")
cleanup.close()
```

```text
1) 数量运行时才知道的资源
  open  shard0
  open  shard1
  open  shard2
  使用 ['shard0', 'shard1', 'shard2']
  callback：也按后进先出执行
  close shard2
  close shard1
  close shard0
2) 中途有一个打开失败
  open  a
  open  b
  close b
  close a
  OSError: 打开 c 失败
3) pop_all：全部成功才把清理责任交出去
  open  x
  open  y
  函数返回了，资源还开着
  close y
  close x
```

情况 2：打开 `c` 时 `__enter__` 抛异常，`c` 没有进栈；`ExitStack` 退出时把已打开的 `b`、`a` 按逆序关掉，然后异常照常传出。手写嵌套 `with` 也能做到，但层数必须写死。情况 3：`open_all` 返回前 `pop_all()` 把清理责任交给返回值，所以离开函数里的 `with` 时什么都没关；调用方用完再 `cleanup.close()`。

```quiz
单选：上例情况 1 中，`ExitStack` 退出时清理的顺序是什么？
- [ ] shard0、shard1、shard2，最后执行 callback
- [x] callback、shard2、shard1、shard0
- [ ] callback 最先执行，shards 的关闭顺序不确定
> `ExitStack` 是栈，后压入的先清理：callback 最后注册所以最先执行，三个分片按打开的逆序关闭，和嵌套 `with` 的退出顺序一致。
> 顺序是确定的，不是"按打开顺序关闭"；逆序的意义在于后打开的资源可能依赖先打开的，先关后者才安全。
```

## 12. 联系到 PyTorch：`no_grad` 与 `inference_mode`

autograd 为每个运算记录计算图（`grad_fn`）供反向传播用；评估和推理不需要梯度，记录它是浪费。`torch.no_grad()` 是上下文管理器：`__enter__` 关掉记录，`__exit__` 恢复原状态；它还实现了装饰器接口，所以 `@torch.no_grad()` 也能用。

```python
import torch

w = torch.ones(3, requires_grad=True)

y = w * 2
print("默认:", y.requires_grad, y.grad_fn)

with torch.no_grad():                  # 进入时关掉 autograd 记录，退出时恢复
    y = w * 2
print("no_grad 块里:", y.requires_grad, y.grad_fn)
print("块外 grad_enabled:", torch.is_grad_enabled())

@torch.no_grad()                       # 同一个对象也能当装饰器用
def evaluate(x):
    return (w * x).sum()
print("装饰器版:", evaluate(torch.ones(3)).requires_grad)

with torch.inference_mode():
    z = w * 2
print("inference_mode 产物:", z.requires_grad, "| is_inference:", z.is_inference())
try:
    (z * w).sum().backward()           # inference tensor 没有版本计数，不能再进 autograd
except RuntimeError as e:
    print("RuntimeError:", str(e).split(".")[0])
```

```text
默认: True <MulBackward0 object at 0x105104460>
no_grad 块里: False None
块外 grad_enabled: True
装饰器版: False
inference_mode 产物: False | is_inference: True
RuntimeError: Inference tensors cannot be saved for backward
```

装饰器接口的实现（PyTorch 2.x 的 `torch/utils/_contextlib.py`）：`no_grad` 的 `__call__(func)` 返回一个包装函数，每次调用时 `with` 一个新的同类上下文管理器再执行原函数，原理和第 10 节 `ContextDecorator` 相同。`__exit__` 恢复的是进入前保存的状态，而不是无条件打开梯度，所以嵌套使用（`no_grad` 里再调一个 `@no_grad` 的函数）不会提前把梯度打开。

`torch.inference_mode()` 更激进：还跳过 tensor 的版本计数（见 [[05 Learning/01 CS 基础/AI Infra 前置知识/01 · Python 名字、对象与引用|名字、对象与引用]] 的 in-place 一节），更快，但产出的 tensor 不能再参与求梯度。vLLM 等推理框架的前向函数上常见 `@torch.inference_mode()`。

```quiz
单选：在 `with torch.no_grad():` 块里算 `y = w * 2`（`w.requires_grad=True`），离开块后会怎样？
- [ ] `y.requires_grad` 变回 `True`，因为退出时恢复了 autograd
- [x] `y.requires_grad` 仍是 `False`，但之后的新运算又会记录计算图
- [ ] `w.requires_grad` 被永久改成 `False`
> `__exit__` 恢复的是全局"是否记录"开关（块外 `is_grad_enabled()` 为 `True`），不会回头修改块里算出的 `y`。
> `no_grad` 不改任何 tensor 的属性，`w` 仍 `requires_grad=True`；它只影响块内新运算是否被记录。
```

## 自测题

> [!question]- 用 `@contextmanager` 写上下文管理器时，为什么清理代码要放在 `finally` 里？
> 块里的异常会在 `yield` 处重新抛出；清理代码若只写在 `yield` 后面，出异常时不会执行。

> [!question]- 带参数的装饰器 `@deco(arg)` 等价于哪一句赋值？为什么要写三层函数？
> `f = deco(arg)(f)`。第 1 层接收 `arg` 并返回真正的装饰器，第 2 层接收 `f`，第 3 层是调用时实际执行的 `wrapper`。

> [!question]- `torch.no_grad()` 和 `torch.inference_mode()` 都能关掉梯度，区别是什么？
> `inference_mode` 还跳过版本计数等记账，更快；代价是产出的 inference tensor 不能再被保存用于 backward。

> [!question]- `@A` 在上、`@B` 在下，等价于哪一句赋值？调用时谁的代码先执行？
> `f = A(B(f))`。`B` 先应用；调用时最外层 `A` 的 `wrapper` 先执行前半段，再进入 `B`，最后到原函数。

> [!question]- 打开 N 个文件（N 运行时才知道），第 k 个打开失败时，怎样保证前 k-1 个都被关闭？
> 用 `ExitStack`，每打开一个就 `enter_context`；第 k 个的 `__enter__` 抛异常时，退出 `ExitStack` 会把已登记的 k-1 个按逆序关闭，异常照常传出。

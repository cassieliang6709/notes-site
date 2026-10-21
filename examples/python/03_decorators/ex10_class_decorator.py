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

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

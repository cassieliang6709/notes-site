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

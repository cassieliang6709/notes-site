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

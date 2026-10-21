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

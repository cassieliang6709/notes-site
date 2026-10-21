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

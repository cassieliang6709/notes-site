import sys, pathlib, time
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, str(pathlib.Path(__file__).parent / "build"))
import gil

N, T = 300_000_000, 4

def bench(fn, threads):
    t0 = time.perf_counter()
    with ThreadPoolExecutor(threads) as ex:
        list(ex.map(fn, [N] * threads))
    return time.perf_counter() - t0

print(f"1 thread            : {bench(gil.work_hold, 1):.2f}s")
for name in ["work_hold", "work_release", "work_guard"]:
    print(f"{T} threads {name:<13}: {bench(getattr(gil, name), T):.2f}s")

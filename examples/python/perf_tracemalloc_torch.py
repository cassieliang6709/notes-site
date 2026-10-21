"""tracemalloc 的盲区：不经过 Python 分配器、也不主动报告的 C/C++ 内存（如 torch CPU tensor）。"""
import resource
import sys
import tracemalloc

import torch


def max_rss_mib():
    # ru_maxrss 是进程历史最高常驻内存；单位 macOS 是字节，Linux 是 KB
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 2**20 if sys.platform == "darwin" else r / 1024


tracemalloc.start()
rss0 = max_rss_mib()
t = torch.ones(50_000_000, dtype=torch.float64)  # 4 亿字节 ≈ 381 MiB
cur, peak = tracemalloc.get_traced_memory()
print(f"tensor 实际大小     {t.numel() * t.element_size() / 2**20:.0f} MiB")
print(f"tracemalloc current {cur / 2**20:.2f} MiB")
print(f"进程峰值 RSS 增长   {max_rss_mib() - rss0:.0f} MiB")

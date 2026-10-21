"""对比几种"有几个 CPU"的问法。容器里它们可能给出不同答案，DataLoader 的 num_workers、
torch 线程数如果按错误的数字设，会严重超订 CPU。"""
import os
import pathlib

import torch

print("os.cpu_count()            :", os.cpu_count())  # 机器上的逻辑 CPU 总数，不看任何限制
# 3.13+ 才有；会考虑 CPU 亲和性（taskset / cpuset），但仍不看 cgroup 的 cpu.max 配额
pcc = getattr(os, "process_cpu_count", None)
print("os.process_cpu_count()    :", pcc() if pcc else "需要 Python 3.13+")
# sched_getaffinity 只有 Linux 有：返回本进程允许跑在哪些 CPU 上
aff = getattr(os, "sched_getaffinity", None)
print("len(sched_getaffinity(0)) :", len(aff(0)) if aff else "非 Linux，无此函数")
print("torch.get_num_threads()   :", torch.get_num_threads())

# cgroup v2 的 CPU 配额，格式 "<quota> <period>"（微秒），quota 为 max 表示不限
cpu_max = pathlib.Path("/sys/fs/cgroup/cpu.max")
if cpu_max.exists():
    quota, period = cpu_max.read_text().split()
    print("cgroup cpu.max            :", quota, period,
          "" if quota == "max" else f"-> 约 {int(quota) / int(period):.1f} 个 CPU")
else:
    print("cgroup cpu.max            : 不存在（非 Linux 或不是 cgroup v2）")

mem_max = pathlib.Path("/sys/fs/cgroup/memory.max")
print("cgroup memory.max         :",
      mem_max.read_text().strip() if mem_max.exists() else "不存在（非 Linux 或不是 cgroup v2）")

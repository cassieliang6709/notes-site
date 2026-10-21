"""每张卡起一个进程、各自只看到一张卡：常见的"单机多任务"写法。
CUDA 在进程里第一次初始化时读一次 CUDA_VISIBLE_DEVICES，之后再改无效，
所以要在启动子进程时通过 env 传进去，而不是在已经用过 CUDA 的进程里改 os.environ。"""
import os
import subprocess
import sys

CHILD = r"""
import os
import torch
print(f"  CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', '<未设置>')!r:<8}"
      f" -> torch.cuda.device_count()={torch.cuda.device_count()}")
"""

for value in [None, "", "0", "2,3"]:
    env = dict(os.environ)
    env.pop("CUDA_VISIBLE_DEVICES", None)
    if value is not None:
        env["CUDA_VISIBLE_DEVICES"] = value
    # 子进程拿到的是启动那一刻环境的拷贝，父进程之后再改 os.environ 影响不到它
    subprocess.run([sys.executable, "-c", CHILD], env=env, check=True)

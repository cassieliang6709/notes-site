"""GPU 环境诊断：按 "PyTorch 能不能看到加速器 → 能不能真的算" 的顺序逐项检查。"""
import platform

import torch

print("platform              :", platform.system(), platform.machine())
print("torch.__version__     :", torch.__version__)
# wheel 编译时绑定的 CUDA runtime 版本；CPU 版或 macOS 版 wheel 这里是 None
print("torch.version.cuda    :", torch.version.cuda)
print("cuda.is_available()   :", torch.cuda.is_available())
print("cudnn.is_available()  :", torch.backends.cudnn.is_available())
print("mps.is_built()        :", torch.backends.mps.is_built())
print("mps.is_available()    :", torch.backends.mps.is_available())

if torch.cuda.is_available():
    device = "cuda"
    print("device name           :", torch.cuda.get_device_name(0))
    print("cudnn version         :", torch.backends.cudnn.version())
elif torch.backends.mps.is_available():
    device = "mps"
else:
    device = "cpu"

# "is_available 为 True" 只说明能找到设备；真正做一次计算并和 CPU 结果对比，
# 才能排除 kernel 加载失败、架构不匹配这类问题
a = torch.randn(256, 256)
b = torch.randn(256, 256)
ref = a @ b
out = (a.to(device) @ b.to(device)).cpu()
print(f"matmul on {device:<4}       : max |diff| vs CPU = {(out - ref).abs().max().item():.2e}")

# 多卡训练前的最后一层：分布式后端。NCCL 只在 Linux + CUDA 版 wheel 里有
import torch.distributed as dist
print("dist.is_available()   :", dist.is_available())
print("nccl available        :", dist.is_available() and dist.is_nccl_available())
print("gloo available        :", dist.is_available() and dist.is_gloo_available())

# 在没有 CUDA 的环境里强行用 cuda，看看报错长什么样
try:
    torch.zeros(1, device="cuda")
except Exception as e:
    print("torch.zeros(device='cuda') ->", type(e).__name__ + ":", str(e).splitlines()[0])

"""缓存分配器：张量释放后显存回到 PyTorch 的缓存，而不是还给驱动。
CUDA 上对应 memory_allocated() / memory_reserved()；本机没有 CUDA，用 MPS 的同类接口演示同一机制。"""
import torch

if torch.cuda.is_available():
    dev, allocated, reserved, empty = ("cuda", torch.cuda.memory_allocated,
                                       torch.cuda.memory_reserved, torch.cuda.empty_cache)
elif torch.backends.mps.is_available():
    # MPS 没有 reserved 这个名字；driver_allocated_memory 是向 Metal 驱动要到的总量，含缓存
    dev, allocated, reserved, empty = ("mps", torch.mps.current_allocated_memory,
                                       torch.mps.driver_allocated_memory, torch.mps.empty_cache)
else:
    raise SystemExit("没有 CUDA 也没有 MPS，缓存分配器演示不了")

MB = 2**20
def show(tag):
    # 数字放前面：中文标签宽度不等，放前面会对不齐
    print(f"allocated={allocated() / MB:7.1f} MB  reserved/driver={reserved() / MB:7.1f} MB  {tag}")

show("开始")
x = torch.empty(256 * MB // 4, dtype=torch.float32, device=dev)  # 256 MB
show("分配 256 MB 张量后")
del x
# 张量没了，allocated 归零；但缓存还留着，下次同样大小的分配可以直接复用，不用再找驱动要
show("del 之后")
y = torch.empty(256 * MB // 4, dtype=torch.float32, device=dev)
show("再分配同样大小")
del y
empty()
# empty_cache 把缓存里没人用的块还给驱动；对 PyTorch 自己并不会多出可用显存
show("del + empty_cache 之后")

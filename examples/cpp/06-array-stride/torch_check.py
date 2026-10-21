# 需要装 PyTorch；用来对照 main.cpp 里手写的 stride 计算
import torch

x = torch.arange(6, dtype=torch.float32).reshape(2, 3)
t = x.t()
print(x.stride(), t.stride(), x.element_size())
print(x.data_ptr() == t.data_ptr(), t.is_contiguous())
# 第 1 行的起始地址 = 首地址 + stride[0] * 元素字节数
print(x[1].data_ptr() - x.data_ptr())

import torch

a = torch.zeros(3)
b = a                      # 和 list 一样只是多一个名字
c = a.clone()              # 新分配内存并复制数据
b[0] = 1
print("a =", a); print("c =", c)
print("b 和 a 同一块内存:", b.data_ptr() == a.data_ptr())
print("c 和 a 同一块内存:", c.data_ptr() == a.data_ptr())

x = torch.ones(2); p = x.data_ptr()
x += 1                     # in-place：写回原内存
print("x += 1 后地址不变:", x.data_ptr() == p)
x = x + 1                  # out-of-place：新 tensor，名字 x 挪过去
print("x = x + 1 后地址不变:", x.data_ptr() == p)

w = torch.ones(2, requires_grad=True)
try:
    w.add_(1)              # autograd 需要 w 的原值来算梯度，所以禁止原地改 leaf
except RuntimeError as e:
    print("RuntimeError:", e)

# sigmoid 反向要用到它自己的输出，原地改掉输出后 autograd 会通过版本号发现
h = torch.ones(2, requires_grad=True)
out = h.sigmoid()
out.mul_(2)
try:
    out.sum().backward()
except RuntimeError as e:
    print("RuntimeError:", str(e).split(";")[0])

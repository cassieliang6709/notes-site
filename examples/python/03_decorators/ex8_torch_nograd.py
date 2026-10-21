import torch

w = torch.ones(3, requires_grad=True)

y = w * 2
print("默认:", y.requires_grad, y.grad_fn)

with torch.no_grad():                  # 进入时关掉 autograd 记录，退出时恢复
    y = w * 2
print("no_grad 块里:", y.requires_grad, y.grad_fn)
print("块外 grad_enabled:", torch.is_grad_enabled())

@torch.no_grad()                       # 同一个对象也能当装饰器用
def evaluate(x):
    return (w * x).sum()
print("装饰器版:", evaluate(torch.ones(3)).requires_grad)

with torch.inference_mode():
    z = w * 2
print("inference_mode 产物:", z.requires_grad, "| is_inference:", z.is_inference())
try:
    (z * w).sum().backward()           # inference tensor 没有版本计数，不能再进 autograd
except RuntimeError as e:
    print("RuntimeError:", str(e).split(".")[0])

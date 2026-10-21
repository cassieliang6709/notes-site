import torch

a = torch.tensor([1.0, 2.0]); b = torch.tensor([1.0, 2.0])
print("hash 按身份:", hash(a) == id(a), hash(a) == hash(b))
print("a == b:", a == b)          # 逐元素比较，返回 tensor 而不是 bool
cache = {a: "a 的结果"}
print("b in cache:", b in cache)  # hash 不同，内容相同也查不到
try:
    print(b in [a])               # list 的 in 先比身份，再调 ==，多元素 tensor 转 bool 失败
except RuntimeError as e:
    print("RuntimeError:", e)

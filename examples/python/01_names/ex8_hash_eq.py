# dict 先用 hash 找桶，再用 == 确认；两者不一致，查找就会出错
class Point:
    def __init__(self, x, y):
        self.x, self.y = x, y
    def __eq__(self, other):
        return (self.x, self.y) == (other.x, other.y)

try:
    {Point(1, 2): "a"}
except TypeError as e:
    # 只定义 __eq__ 时 Python 把 __hash__ 设为 None，防止 hash 和 == 不一致
    print("TypeError:", e)
print("Point.__hash__ =", Point.__hash__)

class Key:
    def __init__(self, x):
        self.x = x
    def __eq__(self, other):
        return self.x == other.x
    def __hash__(self):
        return hash(self.x)      # hash 依赖可变字段 x，这是埋雷

k = Key(1)
d = {k: "value"}
k.x = 2                          # 改了 key 的内容，但它还躺在按旧 hash 放的桶里
print("k in d:", k in d)         # 按新 hash 去找，找错桶
print("Key(1) in d:", Key(1) in d)  # 旧桶找到了，但 == 比较时 1 != 2
print("list(d):", [kk.x for kk in d])  # 条目还在，只是再也查不到

try:
    {[1, 2]: "x"}
except TypeError as e:
    print("TypeError:", e)
print("tuple 做 key:", {(1, 2): "ok"}[(1, 2)])
try:
    hash((1, [2]))
except TypeError as e:
    # tuple 的 hash 由元素算出，元素里有 list 就算不出来
    print("TypeError:", e)

from dataclasses import dataclass

@dataclass(frozen=True)          # frozen 禁止改字段，于是可以安全地按字段生成 __hash__
class FPoint:
    x: int
    y: int

d2 = {FPoint(1, 2): "a"}
print("FPoint(1, 2) in d2:", FPoint(1, 2) in d2)
try:
    next(iter(d2)).x = 9
except Exception as e:
    print(type(e).__name__ + ":", e)

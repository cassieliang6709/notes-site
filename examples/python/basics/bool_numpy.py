import numpy as np

a = np.array([1, 0, 2])
print("a > 0:", a > 0)
try:
    if a > 0:                       # 数组有多个元素，"整体真不真"没有唯一答案
        pass
except ValueError as e:
    print("ValueError:", e)
print("any:", (a > 0).any(), " all:", (a > 0).all())
print("单元素数组可以:", bool(np.array([3])))

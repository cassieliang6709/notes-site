import tracemalloc

N = 1_000_000
tracemalloc.start()        # 只统计 Python 层的分配，足够比较两种写法
total = sum([i * i for i in range(N)])
_, peak_list = tracemalloc.get_traced_memory()
tracemalloc.stop()

tracemalloc.start()
total2 = sum(i * i for i in range(N))
_, peak_gen = tracemalloc.get_traced_memory()
tracemalloc.stop()

print("结果相同:", total == total2)
print(f"先建 list 再求和 峰值: {peak_list / 1e6:.1f} MB")
print(f"生成器边算边加 峰值: {peak_gen / 1e3:.1f} KB")

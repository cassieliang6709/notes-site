def countdown(n):
    print("  [开始执行函数体]")
    while n > 0:
        yield n            # 交出一个值并暂停，局部变量 n 保留在帧里
        print(f"  [从 yield {n} 恢复]")
        n -= 1
    print("  [函数体结束 -> StopIteration]")

g = countdown(2)
print("调用后拿到:", type(g).__name__)   # 函数体一行都还没跑
print("next ->", next(g))
print("next ->", next(g))
print("剩下的:", list(g))

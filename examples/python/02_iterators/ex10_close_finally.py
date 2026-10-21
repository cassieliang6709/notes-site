def reader(name):
    print(f"  [{name}] 打开资源")
    try:
        for i in range(5):
            yield i
    except GeneratorExit:
        print(f"  [{name}] 收到 GeneratorExit")
        raise                   # 必须让它继续传出去（或直接 return），不能再 yield
    finally:
        print(f"  [{name}] finally：释放资源")

print("1) 手动 close()")
g = reader("A")
print("  next ->", next(g))
g.close()                       # 在暂停处抛入 GeneratorExit
print("  close 之后")

print("2) for 循环里 break，但名字还引用着生成器")
g = reader("B")
for x in g:
    if x == 1:
        break
print("  break 之后（finally 还没执行）")
del g                           # CPython 引用计数归零 -> 自动调 close()
print("  del 之后")

print("3) 直接在 for 里创建，break 后没有别的引用")
for x in reader("C"):
    if x == 0:
        break
print("  循环结束")

print("4) 从没 next 过的生成器")
g = reader("D")
g.close()                       # 函数体没开始执行，try 根本没进去
print("  close 后什么也没打印")

print("5) 吞掉 GeneratorExit 后继续 yield")
def stubborn():
    try:
        yield 1
    except GeneratorExit:
        yield 2                 # 错误示范
s = stubborn()
next(s)
try:
    s.close()
except RuntimeError as e:
    print("  RuntimeError:", e)

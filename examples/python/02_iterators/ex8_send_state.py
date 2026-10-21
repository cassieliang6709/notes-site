import inspect

def running_avg():
    total, n = 0.0, 0
    avg = None
    while True:
        x = yield avg          # yield 既交出 avg，又在恢复时接收 send() 传进来的值
        total += x
        n += 1
        avg = total / n

g = running_avg()
print("1.", inspect.getgeneratorstate(g))
try:
    g.send(10)                 # 函数体还没跑到任何 yield，没有地方接收这个值
except TypeError as e:
    print("   TypeError:", e)

print("   预激 next(g) ->", next(g))   # 跑到第一个 yield 停下，才能接收 send
print("2.", inspect.getgeneratorstate(g))
print("   send(10) ->", g.send(10))
print("   send(20) ->", g.send(20))
print("   send(60) ->", g.send(60))
g.close()
print("3.", inspect.getgeneratorstate(g))

def watch():
    print("   [函数体内] 状态:", inspect.getgeneratorstate(w))
    yield 1

w = watch()
next(w)                        # 函数体正在执行时，状态是 RUNNING
try:
    next(w)                    # 从 yield 1 恢复后函数体结束 -> StopIteration
except StopIteration:
    pass
print("4. 自然结束后:", inspect.getgeneratorstate(w))

import dis

count = 0
def inc():
    count += 1

# 编译 def 时就决定了 count 是局部变量：它出现在 co_varnames 里，读它用 LOAD_FAST
print("局部变量表:", inc.__code__.co_varnames)
dis.dis(inc)
try:
    inc()
except UnboundLocalError as e:
    print("UnboundLocalError:", e)

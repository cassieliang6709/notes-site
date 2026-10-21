def make_counter():
    count = 0
    def inc():
        nonlocal count          # 没有 nonlocal，count += 1 会被当成新的局部变量
        count += 1
        return count
    return inc

c1, c2 = make_counter(), make_counter()
print(c1(), c1(), c2())         # 每次调用 make_counter 都有一份独立的 count

# 闭包捕获的是变量本身，不是当时的值
fs = [lambda: i for i in range(3)]
print([f() for f in fs])
fs = [lambda i=i: i for i in range(3)]   # 用默认参数在定义时把值固定下来
print([f() for f in fs])

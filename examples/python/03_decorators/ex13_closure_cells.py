def make_counter():
    count = 0
    def inc():
        nonlocal count
        count += 1
        return count
    return inc

c = make_counter()
# 外层返回后 count 没有消失：它住在 cell 对象里，inc 通过 __closure__ 持有这个 cell
print("自由变量名:", c.__code__.co_freevars)
print("cell 里的值:", c.__closure__[0].cell_contents)
c(); c()
print("调用两次后:", c.__closure__[0].cell_contents)

# 循环里的 lambda 共享同一个 cell，所以读到的是同一个变量的最新值
def make_fs():
    fs = []
    for i in range(3):
        fs.append(lambda: i)
    return fs
fs = make_fs()
print("三个闭包共享同一个 cell:", fs[0].__closure__[0] is fs[2].__closure__[0])

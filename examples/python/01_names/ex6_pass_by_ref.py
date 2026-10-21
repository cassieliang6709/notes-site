def mutate(xs):
    xs.append(99)          # 通过引用改了调用方的对象

def rebind(xs):
    xs = [0]               # 只是把函数内的局部名字挪走，调用方不受影响

nums = [1, 2]
mutate(nums); print("after mutate:", nums)
rebind(nums); print("after rebind:", nums)

def bump(n):
    n += 1                 # int 不可变，+= 等于造新对象再重新绑定局部名字
    return n
k = 10
print("bump(k) =", bump(k), " k =", k)

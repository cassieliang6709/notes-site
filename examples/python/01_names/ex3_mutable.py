s = "hi"; old = id(s)
s += "!"                   # str 不可变，只能造新对象
print("str 还是同一个对象吗:", id(s) == old)

lst = [1]; old = id(lst)
lst += [2]                 # list 可变，+= 原地扩展
print("list 还是同一个对象吗:", id(lst) == old)

t = (1, [2, 3])
t[1].append(4)             # tuple 不可变指"装的引用不能换"，引用指向的 list 照样能改
print("t =", t)
try:
    t[1] = [9]
except TypeError as e:
    print("TypeError:", e)

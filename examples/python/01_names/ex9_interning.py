import sys

# CPython 预先建好 -5..256 的 int 对象，范围内总是复用同一个
a = 256; b = int("256")
print("256:", a is b)
a = 257; b = int("257")          # int("...") 在运行时造对象，避开编译期常量合并
print("257:", a is b)

# 同一个代码块里的相同常量会被编译器合并成一个对象，所以结果和写法有关
x = 1000; y = 1000
print("同一行常量 1000:", x is y)

s1 = "hello"; s2 = "".join(["hel", "lo"])   # 运行时拼出来的字符串不会自动驻留
print("运行时拼接:", s1 == s2, s1 is s2)
s3 = sys.intern(s2)                          # 显式驻留后拿到的是表里那一份
print("sys.intern 之后:", s1 is s3)

t1 = "hello world!"; t2 = "hello " + "world!"
print("含空格和!的字面量拼接:", t1 is t2)    # 编译期常量折叠，结果取决于实现细节


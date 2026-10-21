a = [1, 2]
b = a                      # 不复制：b 和 a 贴在同一个 list 上
print(id(a) == id(b))
b.append(3)
print("a =", a)

b = b + [4]                # `+` 造出新 list，再把 b 这个名字挪过去
print("a =", a, " b =", b)
print(id(a) == id(b))

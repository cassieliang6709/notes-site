from decimal import Decimal

print("0.1 实际存的是:", Decimal(0.1))   # 二进制只能近似十进制的 0.1
x = 0.0
steps = 0
while x < 1.0:                          # 用 < 而不是 !=，即使有误差也一定会停
    x += 0.1
    steps += 1
print("steps =", steps, " x =", x)
print("0.1 + 0.2 =", 0.1 + 0.2)

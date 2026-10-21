# 编译阶段就能发现对字面量用 is，3.8 起给 SyntaxWarning
n = 1000
print(n is 1000)

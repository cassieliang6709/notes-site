def countdown(n):
    while n > 0:
        yield n
        n -= 1

g = countdown(3)
# 生成器对象持有一个帧（frame）：局部变量 + 下一条要执行的位置
print("创建后 局部变量:", g.gi_frame.f_locals, "| 停在第", g.gi_frame.f_lineno, "行（def 那行，函数体还没开始）")
next(g)
print("第 1 次 next 后:", g.gi_frame.f_locals, "| 停在第", g.gi_frame.f_lineno, "行")
next(g)
print("第 2 次 next 后:", g.gi_frame.f_locals, "| 停在第", g.gi_frame.f_lineno, "行")
list(g)
print("耗尽后 gi_frame:", g.gi_frame)   # 帧被释放，局部变量也随之释放
print("iter(g) is g:", iter(g) is g)   # 生成器的 __iter__ 返回自己，所以只能走一遍

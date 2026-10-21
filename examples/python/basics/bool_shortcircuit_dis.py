import dis

def f(a, b):
    return a or b

# or 编译成"复制 a → 判断 → 为真就直接跳到 return"，b 那段代码根本不执行
dis.dis(f)

def flatten(xs):
    for x in xs:
        if isinstance(x, list):
            yield from flatten(x)  # 把子生成器产出的每个值原样转交给调用方
        else:
            yield x

print(list(flatten([1, [2, [3, 4]], 5])))

def sub():
    yield "a"
    yield "b"
    return "sub 的返回值"    # 生成器的 return 值装在 StopIteration 里

def outer():
    result = yield from sub()  # yield from 会帮我们取出那个返回值
    print("outer 收到:", result)
    yield "c"

print(list(outer()))

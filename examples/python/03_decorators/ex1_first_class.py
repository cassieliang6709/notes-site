def relu(x):
    return max(0, x)

def apply(f, xs):              # 函数可以当参数传进来
    return [f(x) for x in xs]

act = relu                      # 函数也只是一个对象，可以再贴一个名字
print(act is relu, act.__name__)
print(apply(act, [-2, 3]))
table = {"relu": relu}          # 放进 dict，配置里写字符串就能查到函数
print(table["relu"](-5))

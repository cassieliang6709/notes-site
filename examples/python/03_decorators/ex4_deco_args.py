import functools

def repeat(n):                        # 第 1 层：接收装饰器自己的参数
    def decorator(func):              # 第 2 层：接收被装饰的函数
        @functools.wraps(func)
        def wrapper(*args, **kwargs): # 第 3 层：真正被调用的那个
            return [func(*args, **kwargs) for _ in range(n)]
        return wrapper
    return decorator

@repeat(3)                            # 等价于 hi = repeat(3)(hi)
def hi(name):
    return f"hi {name}"

print(hi("GPU"))

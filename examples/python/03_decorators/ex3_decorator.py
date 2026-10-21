import functools

def log_calls(func):
    def wrapper(*args, **kwargs):     # *args/**kwargs 让它能包任何签名的函数
        print(f"call {func.__name__}{args}")
        return func(*args, **kwargs)
    return wrapper

@log_calls
def add(a, b):
    """两数相加"""
    return a + b

print(add(1, 2))
print("名字变成了:", add.__name__, "| doc:", add.__doc__)

def log_calls_wraps(func):
    @functools.wraps(func)            # 把 __name__/__doc__ 等元信息抄回来
    def wrapper(*args, **kwargs):
        print(f"call {func.__name__}{args}")
        return func(*args, **kwargs)
    return wrapper

@log_calls_wraps
def mul(a, b):
    """两数相乘"""
    return a * b

print("名字保留:", mul.__name__, "| doc:", mul.__doc__)

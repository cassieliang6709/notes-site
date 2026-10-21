class Resource:
    def __init__(self, name, suppress=False):
        self.name = name
        self.suppress = suppress
    def __enter__(self):
        print(f"enter {self.name}")
        return self                    # 这个返回值就是 as 后面拿到的东西
    def __exit__(self, exc_type, exc, tb):
        print(f"exit {self.name}, exc_type={exc_type.__name__ if exc_type else None}")
        return self.suppress           # 返回真值 = 异常到此为止，不再往外抛

with Resource("A") as r:
    print("body uses", r.name)

with Resource("C", suppress=True):
    raise ValueError("被吞掉")
print("C 的异常没有传出来")

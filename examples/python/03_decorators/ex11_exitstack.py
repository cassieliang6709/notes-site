import contextlib

class Res:
    def __init__(self, name, fail=False):
        self.name, self.fail = name, fail
    def __enter__(self):
        if self.fail:
            raise OSError(f"打开 {self.name} 失败")
        print(f"  open  {self.name}")
        return self
    def __exit__(self, *exc):
        print(f"  close {self.name}")
        return False

print("1) 数量运行时才知道的资源")
names = ["shard0", "shard1", "shard2"]
with contextlib.ExitStack() as stack:
    files = [stack.enter_context(Res(n)) for n in names]
    stack.callback(print, "  callback：也按后进先出执行")
    print("  使用", [f.name for f in files])

print("2) 中途有一个打开失败")
try:
    with contextlib.ExitStack() as stack:
        for n, bad in [("a", False), ("b", False), ("c", True)]:
            stack.enter_context(Res(n, fail=bad))
except OSError as e:
    print("  OSError:", e)

print("3) pop_all：全部成功才把清理责任交出去")
def open_all(names):
    with contextlib.ExitStack() as stack:
        rs = [stack.enter_context(Res(n)) for n in names]
        return rs, stack.pop_all()     # 转移后，离开 with 不再关闭它们
rs, cleanup = open_all(["x", "y"])
print("  函数返回了，资源还开着")
cleanup.close()

nums = [10, 20]
it = iter(nums)            # 调用 nums.__iter__()，拿到一个"游标"对象
print(next(it), next(it))  # 调用 it.__next__()
try:
    next(it)
except StopIteration:
    print("StopIteration: 取完了")

class Countdown:
    def __init__(self, n):
        self.n = n
    def __iter__(self):
        return self        # 迭代器自己就是可迭代对象
    def __next__(self):
        if self.n <= 0:
            raise StopIteration
        self.n -= 1
        return self.n + 1

c = Countdown(3)
print(list(c))
print(list(c))             # 游标已走到底，第二次什么也拿不到

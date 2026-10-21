class Box:
    def __init__(self, items):
        self.items = items
    def __len__(self):
        return len(self.items)      # 没有 __bool__ 时，bool() 退而看长度是否为 0

class Account:
    def __init__(self, balance):
        self.balance = balance
    def __bool__(self):
        print("  调用了 __bool__")
        return self.balance > 0     # __bool__ 优先于 __len__

class Plain:
    pass                            # 两个都没有：一律算真

print("Box([]):", bool(Box([])), " Box([0]):", bool(Box([0])))
print("Account(0):", bool(Account(0)))
print("Plain():", bool(Plain()))
if Account(5):
    print("if 语句里同样调用 __bool__")

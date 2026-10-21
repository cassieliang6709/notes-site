a = [1, 2, 3]
b = [1, 2, 3]
c = a
print("a == b:", a == b)   # 比内容：调用 list.__eq__
print("a is b:", a is b)   # 比身份：是不是同一个对象
print("a is c:", a is c)

class AlwaysEqual:
    def __eq__(self, other):
        return True
print("AlwaysEqual() == None:", AlwaysEqual() == None)
print("AlwaysEqual() is None:", AlwaysEqual() is None)

def add_bad(item, bucket=[]):      # 默认值在 def 执行时只求值一次
    bucket.append(item)
    return bucket

print(add_bad("a"))
print(add_bad("b"))
print("默认值藏在这里:", add_bad.__defaults__)

def add_good(item, bucket=None):   # 用不可变的 None 做哨兵，每次调用再新建
    if bucket is None:
        bucket = []
    bucket.append(item)
    return bucket

print(add_good("a"))
print(add_good("b"))

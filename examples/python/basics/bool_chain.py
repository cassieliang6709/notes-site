def mid():
    print("  算了一次 mid()")
    return 5

# 链式比较中间那项只算一次，等价于 t = mid(); 1 < t and t < 10
print(1 < mid() < 10)
print("1 < 20 < 10:", 1 < 20 < 10)

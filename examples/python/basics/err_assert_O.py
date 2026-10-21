import dis

def divide(a, b):
    assert b != 0, 'divisor cannot be 0'
    return a / b

print("__debug__ =", __debug__)
dis.dis(divide)

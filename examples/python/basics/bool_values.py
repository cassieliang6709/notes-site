print(repr(0 or []), repr('a' and 'b' and ''), repr([] or 0 or 'last'), repr(not ''), repr(3 and 0 or 'x'))
print(0 and print('hi'))
print(1 or 0 and 0)
print(True + True, isinstance(True, int), sum(x > 0 for x in [3, -1, 2]))
print(all([]), any([]))
x = 0.0
for _ in range(10):
    x += 0.1
print(x, x == 1.0)

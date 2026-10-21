words = ["a", "b", "c"]

# for 循环在底层就是这个 while：先拿迭代器，反复 next，直到 StopIteration
it = iter(words)
while True:
    try:
        w = next(it)
    except StopIteration:
        break
    print(w, end=" ")
print()

it = iter(words)
print(next(it), next(it), next(it))
try:
    next(it)
except StopIteration:
    print("第 4 次 next：StopIteration")

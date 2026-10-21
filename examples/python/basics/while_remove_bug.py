xs = [1, 2, 2, 3]
for x in xs:
    if x == 2:
        xs.remove(x)    # 删除让后面的元素整体左移，而迭代器的下标照常 +1，于是跳过一个
print("边遍历边删:", xs)

xs = [1, 2, 2, 3]
i = 0
while i < len(xs):
    print(f"  i={i}, xs[i]={xs[i]}, xs={xs}")
    if xs[i] == 2:
        xs.pop(i)       # 手动模拟同样的过程，能看见 i=1 删完后 i=2 已经越过了第二个 2
    i += 1

xs = [1, 2, 2, 3]
print("列表推导式:", [x for x in xs if x != 2])

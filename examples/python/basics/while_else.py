def find(xs, target):
    i = 0
    while i < len(xs):
        if xs[i] == target:
            print(f"  在下标 {i} 找到 {target}")
            break
        i += 1
    else:
        # 只有条件自然变假才会走到这里；break 会连同 else 一起跳过
        print(f"  没找到 {target}")

find([4, 7, 9], 7)
find([4, 7, 9], 5)
find([], 5)

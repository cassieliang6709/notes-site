def clean(words):
    words.sort()          # list.sort() 原地排序，返回 None
    # 忘了 return words，函数默认返回 None

result = clean(["b", "a"])
print("result =", result)
result.append("c")

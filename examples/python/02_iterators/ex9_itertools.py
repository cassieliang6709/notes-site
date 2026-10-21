from itertools import islice, chain, groupby, accumulate, batched, pairwise, tee
import operator

# islice：按位置切片，但只能往前走，不支持负数下标
it = iter(range(10))
print("islice(it, 3)     :", list(islice(it, 3)))
print("再 islice(it, 3)  :", list(islice(it, 3)))   # 接着上次的位置，不是从头
print("islice(.., 2, 8, 3):", list(islice(range(100), 2, 8, 3)))

# chain：把多个可迭代对象首尾相接，不拷贝
print("chain             :", list(chain([1, 2], (3,), "ab")))
shards = [[1, 2], [3], [4, 5]]
print("chain.from_iterable:", list(chain.from_iterable(shards)))  # 外层也可以是惰性的

# groupby：只合并"相邻"的相同 key
words = ["apple", "avocado", "banana", "apricot", "blueberry"]
print("groupby 未排序    :", [(k, list(g)) for k, g in groupby(words, key=lambda w: w[0])])
print("groupby 先排序    :", [(k, list(g)) for k, g in groupby(sorted(words), key=lambda w: w[0])])

# groupby 的组共享底层迭代器，跳到下一组后上一组就失效
groups = [(k, g) for k, g in groupby("aabbb")]
print("事后再读组        :", [(k, list(g)) for k, g in groups])

# accumulate：前缀和 / 前缀最大值
print("accumulate        :", list(accumulate([1, 2, 3, 4])))
print("accumulate max    :", list(accumulate([3, 1, 4, 1, 5], max)))
print("accumulate mul    :", list(accumulate([1, 2, 3, 4], operator.mul, initial=10)))

# batched（3.12+）：每 n 个一组，最后一组可以不满
print("batched           :", list(batched(range(7), 3)))

# pairwise（3.10+）：相邻两两配对
print("pairwise          :", list(pairwise([1, 4, 9, 16])))

# tee：一个迭代器分成多个独立游标，代价是缓存还没被所有分支读过的元素
a, b = tee(iter([1, 2, 3]))
print("tee               :", list(a), list(b))

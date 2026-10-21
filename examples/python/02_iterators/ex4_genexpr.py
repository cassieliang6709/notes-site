from itertools import count, islice

g = (x * 2 for x in range(4))
print(sum(g))
print(sum(g))              # 生成器只能遍历一次，第二次已经空了

# count() 是无限计数器；惰性求值让"无限"不成问题，被要值时才算下一个
evens = (n for n in count() if n % 2 == 0)
print(list(islice(evens, 3)))

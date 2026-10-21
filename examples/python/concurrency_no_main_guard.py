"""反例：spawn 启动方式下不写 if __name__ == "__main__": 会怎样。"""
from concurrent.futures import ProcessPoolExecutor


def square(x):
    return x * x


# 没有 main 保护：子进程 import 本文件时也会执行到这里，又试图创建进程池
with ProcessPoolExecutor(2) as ex:
    print(list(ex.map(square, range(4))))

import sys
print("sys.path[0] =", sys.path[0].split("/")[-1])  # 脚本所在目录排在搜索路径最前面
import random
print(random.randint(1, 6))

import copy

grid = [[0, 0], [0, 0]]
shallow = copy.copy(grid)      # 只复制外层 list，内层还是同一批对象
deep = copy.deepcopy(grid)     # 递归复制到底

grid[0][0] = 1
print("shallow:", shallow)
print("deep:   ", deep)
print("shallow[0] is grid[0]:", shallow[0] is grid[0])

rows = [[0] * 3] * 3           # * 复制的是引用，三行其实是同一个 list
rows[0][0] = 7
print("rows:", rows)
ok = [[0] * 3 for _ in range(3)]   # 每次循环都新建一个 list
ok[0][0] = 7
print("ok:  ", ok)

import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent / "build"))
import numpy as np
import zc

def same(a, f):
    return f(a) == a.ctypes.data

print("== 1. float32 且连续：零拷贝，原地修改可见")
a = np.arange(4, dtype=np.float32)
print("same buffer:", same(a, zc.addr_c))
zc.scale_c(a, 10); print("a =", a)

print("== 2. dtype 不匹配（float64）：默认 forcecast 会拷贝，修改丢失")
b = np.arange(4, dtype=np.float64)
print("same buffer:", same(b, zc.addr_default))
zc.scale_default(b, 10); print("b =", b)

print("== 3. 非连续（步长切片）+ c_style：拷贝成连续副本，修改丢失")
base = np.arange(8, dtype=np.float32)
v = base[::2]
print("v.flags.c_contiguous:", v.flags.c_contiguous, " same buffer:", same(v, zc.addr_c))
zc.scale_c(v, 10); print("base =", base)

print("== 4. 非连续 + 默认 flags：不拷贝，按 stride 访问，修改可见")
base = np.arange(8, dtype=np.float32)
v = base[::2]
print("same buffer:", same(v, zc.addr_default))
zc.scale_default(v, 10); print("base =", base)

print("== 5. noconvert：不满足条件直接报错")
for name, arr in [("float64", np.arange(4.0)), ("strided", np.arange(8, dtype=np.float32)[::2]),
                  ("list", [1.0, 2.0])]:
    try:
        zc.scale_strict(arr, 10); print(name, "-> ok")
    except TypeError as e:
        print(name, "-> TypeError")
ok = np.arange(4, dtype=np.float32); zc.scale_strict(ok, 10); print("float32 contiguous -> ok", ok)

print("== 6. 只读数组：写之前 pybind11 会检查 writeable")
r = np.arange(4, dtype=np.float32); r.flags.writeable = False
try:
    zc.scale_c(r, 10)
except ValueError as e:
    print("ValueError:", e)

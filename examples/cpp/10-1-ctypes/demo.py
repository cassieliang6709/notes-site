import ctypes, pathlib
import numpy as np

lib = ctypes.CDLL(str(pathlib.Path(__file__).parent / "build/libfastmath.dylib"))

# ctypes 不读头文件，签名全靠手写；不写 restype 时默认当 int 解释返回值
lib.sum_f32.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_long]
lib.sum_f32.restype = ctypes.c_double
lib.scale_inplace.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_long, ctypes.c_float]
lib.scale_inplace.restype = None

a = np.arange(5, dtype=np.float32)
ptr = a.ctypes.data_as(ctypes.POINTER(ctypes.c_float))  # 直接拿 numpy 的缓冲区地址，没有拷贝
print("sum   =", lib.sum_f32(ptr, a.size))
lib.scale_inplace(ptr, a.size, 10.0)
print("a     =", a)

# 反面教材：忘了设 restype，double 返回值被当成 int 读出来
lib.sum_f32.restype = ctypes.c_int
print("wrong =", lib.sum_f32(ptr, a.size))

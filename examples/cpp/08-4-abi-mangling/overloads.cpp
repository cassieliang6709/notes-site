// C++ 允许重载，所以链接器层面的名字必须把参数类型编码进去
int scale(int x) { return x * 2; }
double scale(double x) { return x * 2; }

namespace ops { float scale(float x, int k) { return x * k; } }

// extern "C" 关掉 mangling：名字保持原样，ctypes / dlsym 才能按字符串找到它
extern "C" int scale_c(int x) { return x * 2; }

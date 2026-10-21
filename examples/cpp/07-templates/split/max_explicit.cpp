#include "max.h"
template <typename T>
T max_of(T a, T b) { return a < b ? b : a; }
// 显式实例化：强制在这个 .o 里生成 max_of<int>，代价是只能用预先列出的类型
template int max_of<int>(int, int);

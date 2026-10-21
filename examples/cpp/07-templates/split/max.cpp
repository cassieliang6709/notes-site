#include "max.h"
// 定义在这里，但这个 .cpp 里没人用 max_of<int>，所以编译器一份都不会实例化
template <typename T>
T max_of(T a, T b) { return a < b ? b : a; }

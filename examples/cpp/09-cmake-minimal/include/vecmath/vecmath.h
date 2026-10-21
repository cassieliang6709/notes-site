#pragma once
#include <cstddef>

namespace vecmath {
// 只暴露函数声明：调用方不需要知道实现用了什么内部工具
float dot(const float* a, const float* b, std::size_t n);
}

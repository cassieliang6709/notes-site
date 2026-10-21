#pragma once
#include <cstddef>

namespace vecmath::detail {
// 内部辅助函数，不想让库的使用者依赖它，所以放在 src/ 而不是 include/
inline float fma_accumulate(float acc, float x, float y) { return acc + x * y; }
}

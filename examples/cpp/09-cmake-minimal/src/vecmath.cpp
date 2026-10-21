#include "vecmath/vecmath.h"
#include "detail.h"

namespace vecmath {
float dot(const float* a, const float* b, std::size_t n) {
    float acc = 0.0f;
    for (std::size_t i = 0; i < n; ++i) acc = detail::fma_accumulate(acc, a[i], b[i]);
    return acc;
}
}

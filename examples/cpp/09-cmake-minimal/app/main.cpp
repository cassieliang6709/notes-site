#include <cassert>
#include <chrono>
#include <cstdio>
#include <vector>

#include "vecmath/vecmath.h"

int main() {
#ifdef NDEBUG
    std::printf("NDEBUG defined: assert() is compiled out\n");
#else
    std::printf("NDEBUG not defined: assert() is active\n");
#endif
    const std::size_t n = 1 << 20;
    std::vector<float> a(n, 1.0f), b(n, 2.0f);

    auto t0 = std::chrono::steady_clock::now();
    float s = 0;
    // 重复多次让耗时足够大，Debug 和 Release 的差距才看得出来
    for (int rep = 0; rep < 100; ++rep) s += vecmath::dot(a.data(), b.data(), n);
    auto t1 = std::chrono::steady_clock::now();

    assert(s > 0);
    std::printf("dot sum = %.0f, time = %lld ms\n", s,
                (long long)std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count());
}

#include <atomic>
#include <chrono>
#include <cstdio>
#include <thread>

constexpr long kIters = 50'000'000;

struct Packed {                      // a 和 b 相邻，几乎必然落在同一缓存行
    std::atomic<long> a{0};
    std::atomic<long> b{0};
};
struct Padded {                      // 各占一条缓存行；Apple Silicon 的缓存行是 128 字节
    alignas(128) std::atomic<long> a{0};
    alignas(128) std::atomic<long> b{0};
};

template <class T>
double bench() {
    T s;
    auto t0 = std::chrono::steady_clock::now();
    // relaxed：只关心各自计数，不需要顺序保证，排除内存序本身的开销
    std::thread x([&] { for (long i = 0; i < kIters; ++i) s.a.fetch_add(1, std::memory_order_relaxed); });
    std::thread y([&] { for (long i = 0; i < kIters; ++i) s.b.fetch_add(1, std::memory_order_relaxed); });
    x.join(); y.join();
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

int main() {
    std::printf("sizeof(Packed)=%zu sizeof(Padded)=%zu\n", sizeof(Packed), sizeof(Padded));
    std::printf("Packed: %.2f s\n", bench<Packed>());
    std::printf("Padded: %.2f s\n", bench<Padded>());
}

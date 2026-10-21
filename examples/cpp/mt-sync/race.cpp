#include <atomic>
#include <cstdio>
#include <mutex>
#include <thread>
#include <vector>

constexpr int kThreads = 4, kIters = 1'000'000;

long plain = 0;                 // 无同步：data race，结果不可预测（标准里是 UB）
std::atomic<long> atomic_cnt{0};
long locked = 0;
std::mutex m;

template <class F>
void run(F f) {
    std::vector<std::thread> ts;
    for (int i = 0; i < kThreads; ++i) ts.emplace_back(f);
    for (auto& t : ts) t.join();
}

int main() {
    run([] { for (int i = 0; i < kIters; ++i) ++plain; });
    run([] { for (int i = 0; i < kIters; ++i) atomic_cnt.fetch_add(1, std::memory_order_relaxed); });
    run([] { for (int i = 0; i < kIters; ++i) { std::lock_guard<std::mutex> g(m); ++locked; } });
    std::printf("期望      %d\n", kThreads * kIters);
    std::printf("plain     %ld\n", plain);
    std::printf("atomic    %ld\n", atomic_cnt.load());
    std::printf("mutex     %ld\n", locked);
}

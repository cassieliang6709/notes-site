#include <atomic>
#include <chrono>
#include <cstdio>
#include <mutex>
#include <thread>
#include <vector>

// 最小自旋锁：test_and_set 原子地"置 1 并返回旧值"，旧值为 1 说明别人持有，继续转
class SpinLock {
    std::atomic_flag f = ATOMIC_FLAG_INIT;
public:
    void lock() { while (f.test_and_set(std::memory_order_acquire)) {} }
    void unlock() { f.clear(std::memory_order_release); }
};

template <class Lock>
double bench(int threads, int hold_us) {
    Lock lk; long n = 0;
    auto t0 = std::chrono::steady_clock::now();
    std::vector<std::thread> ts;
    for (int i = 0; i < threads; ++i)
        ts.emplace_back([&] {
            for (int k = 0; k < 200; ++k) {
                std::lock_guard<Lock> g(lk);
                ++n;
                // 模拟临界区很长：持锁期间等待，自旋的线程会一直空转烧 CPU
                if (hold_us) std::this_thread::sleep_for(std::chrono::microseconds(hold_us));
            }
        });
    for (auto& t : ts) t.join();
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

int main() {
    auto cpu0 = std::clock();
    double t = bench<SpinLock>(8, 100);
    double cpu_spin = double(std::clock() - cpu0) / CLOCKS_PER_SEC;
    cpu0 = std::clock();
    double t2 = bench<std::mutex>(8, 100);
    double cpu_mutex = double(std::clock() - cpu0) / CLOCKS_PER_SEC;
    std::printf("临界区 100us  spinlock: 墙钟 %.2f s, CPU %.2f s\n", t, cpu_spin);
    std::printf("临界区 100us  mutex   : 墙钟 %.2f s, CPU %.2f s\n", t2, cpu_mutex);
}

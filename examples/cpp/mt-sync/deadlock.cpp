#include <chrono>
#include <cstdio>
#include <mutex>
#include <thread>

std::mutex L1, L2;

void a_bad() {
    std::lock_guard<std::mutex> g1(L1);
    std::this_thread::sleep_for(std::chrono::milliseconds(50));  // 放大时间窗口，让死锁必现
    std::lock_guard<std::mutex> g2(L2);
}
void b_bad() {
    std::lock_guard<std::mutex> g2(L2);
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    std::lock_guard<std::mutex> g1(L1);
}

void a_ok() { std::scoped_lock lk(L1, L2); }   // 一次拿多把锁，库内部用避免死锁的算法
void b_ok() { std::scoped_lock lk(L2, L1); }   // 参数顺序不同也没关系

int main(int argc, char**) {
    if (argc > 1) {
        std::thread a(a_bad), b(b_bad);
        std::puts("两个线程都启动了，等待……");
        std::fflush(stdout);                    // 进程会被 kill，先把输出刷出去
        a.join(); b.join();                     // 永远等不到
        std::puts("不会打印");
    } else {
        for (int i = 0; i < 1000; ++i) { std::thread a(a_ok), b(b_ok); a.join(); b.join(); }
        std::puts("scoped_lock: 1000 轮都没有死锁");
    }
}

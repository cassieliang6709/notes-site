#include <cstdio>
#include <thread>

long counter = 0;   // 两个线程无同步地写同一个变量

int main() {
    std::thread a([] { for (int i = 0; i < 1000; ++i) ++counter; });
    std::thread b([] { for (int i = 0; i < 1000; ++i) ++counter; });
    a.join(); b.join();
    std::printf("counter = %ld\n", counter);
}

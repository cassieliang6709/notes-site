#include <atomic>
#include <cassert>
#include <cstdio>
#include <string>
#include <thread>

std::string data;                  // 普通变量，靠 ready 的 release/acquire 来发布
std::atomic<bool> ready{false};

int main() {
    std::thread producer([] {
        data = "weights loaded";
        // release：保证上面对 data 的写入，不会被重排到这次 store 之后
        ready.store(true, std::memory_order_release);
    });
    std::thread consumer([] {
        // acquire：一旦读到 true，就一定能看到 producer 在 release 之前的所有写入
        while (!ready.load(std::memory_order_acquire)) {}
        assert(data == "weights loaded");
        std::printf("consumer 看到: %s\n", data.c_str());
    });
    producer.join(); consumer.join();
}

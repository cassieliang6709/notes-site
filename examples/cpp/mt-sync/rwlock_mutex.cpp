#include <chrono>
#include <cstdio>
#include <map>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <thread>
#include <vector>

std::mutex rw;
std::map<std::string, int> config{{"batch", 32}};

int read_batch() {
    std::unique_lock lk(rw);                   // 共享锁：多个读者可同时持有
    std::this_thread::sleep_for(std::chrono::milliseconds(100));  // 模拟一次较慢的读
    return config["batch"];
}
void set_batch(int v) {
    std::unique_lock lk(rw);                   // 独占锁：等所有读者离开，期间新读者也进不来
    config["batch"] = v;
}

int main() {
    auto t0 = std::chrono::steady_clock::now();
    std::vector<std::thread> ts;
    for (int i = 0; i < 4; ++i) ts.emplace_back([] { read_batch(); });
    for (auto& t : ts) t.join();
    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("4 个读者各读 100ms，总耗时 %.2f s（换成 std::mutex）\n", dt);
    set_batch(64);
    std::printf("写入后 batch = %d\n", read_batch());
}

#include <atomic>
#include <cstdio>
#include <thread>
#include <vector>

std::atomic<int> balance{100};
std::atomic<int> retries{0};

// 扣款：只有余额足够才扣。"读-判断-写"三步用 CAS 合成一次原子提交
bool withdraw(int amount) {
    int old = balance.load();
    while (true) {
        if (old < amount) return false;
        // 若 balance 仍等于 old，就写入 old - amount；否则把最新值写回 old，重新判断
        if (balance.compare_exchange_weak(old, old - amount)) return true;
        retries.fetch_add(1);
    }
}

int main() {
    std::atomic<int> ok{0};
    std::vector<std::thread> ts;
    for (int i = 0; i < 8; ++i)
        ts.emplace_back([&] { for (int k = 0; k < 5; ++k) if (withdraw(3)) ok.fetch_add(1); });
    for (auto& t : ts) t.join();
    std::printf("成功扣款 %d 次，余额 %d，CAS 重试 %d 次\n", ok.load(), balance.load(), retries.load());
    std::printf("atomic<int> lock-free: %d\n", (int)balance.is_lock_free());
}

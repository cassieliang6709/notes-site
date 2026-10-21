#include <condition_variable>
#include <cstdio>
#include <mutex>
#include <queue>
#include <thread>

std::mutex m;
std::condition_variable cv;
std::queue<int> q;
bool done = false;

void producer() {
    for (int i = 1; i <= 5; ++i) {
        {
            std::lock_guard<std::mutex> g(m);   // 改队列必须持锁，否则消费者可能看到一半的状态
            q.push(i);
        }
        cv.notify_one();                        // 放锁后再通知，被唤醒的线程不用立刻又阻塞在锁上
    }
    { std::lock_guard<std::mutex> g(m); done = true; }
    cv.notify_all();                            // 结束信号要叫醒所有消费者
}

void consumer(int id) {
    int got = 0;
    while (true) {
        std::unique_lock<std::mutex> lk(m);
        // wait 会原子地"放锁 + 睡眠"，醒来时重新拿锁；谓词版本在循环里重查条件，防虚假唤醒
        cv.wait(lk, [] { return !q.empty() || done; });
        if (q.empty()) break;                   // done 且队列空：退出
        q.pop();                                // 判空和取出在同一把锁下完成
        ++got;
    }
    std::printf("consumer %d 取到 %d 个\n", id, got);
}

int main() {
    std::thread c1(consumer, 1), c2(consumer, 2), p(producer);
    p.join(); c1.join(); c2.join();
}

#include <cstdio>
#include <thread>

#include "greet/greet.h"

int main() {
    std::string msg;
    // 用一个线程只是为了真的依赖 Threads::Threads
    std::thread t([&] { msg = greet::hello("cmake"); });
    t.join();
    std::printf("%s\n", msg.c_str());
}

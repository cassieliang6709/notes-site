#include <cstdio>
#include <vector>

void on_heap() {
    std::vector<float> buf(10'000'000);  // 40 MB 在堆上：只受可用内存限制
    buf[9'999'999] = 2;
    std::printf("heap 40 MB ok\n");
}

void on_stack() {
    // 40 MB 在栈上，超过约 8 MB 的主线程栈；volatile 防止编译器把数组优化掉
    volatile float buf[10'000'000];
    buf[9'999'999] = 2;
    std::printf("stack 40 MB ok\n");
}

int main() {
    // 崩溃时 stdout 缓冲区来不及刷出，所以关掉缓冲，保证前面的输出能看到
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    on_heap();
    on_stack();
}

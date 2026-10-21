#include <cstdio>

int add(int a, int b);  // 只有声明：编译能过，定义要等链接器去别的 .o 里找

int main() {
    std::printf("add(2, 3) = %d\n", add(2, 3));
}

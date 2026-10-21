#include <cstdio>

int main() {
    int* a = new int[4]{10, 20, 30, 40};
    int sum = 0;
    // 经典 off-by-one：<= 会多读一个元素
    for (int i = 0; i <= 4; ++i) sum += a[i];
    std::printf("sum = %d\n", sum);
    delete[] a;
}

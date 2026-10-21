#include <cstdio>

int main() {
    float arr[6] = {0, 1, 2, 3, 4, 5};
    float* p = arr;  // 数组名在表达式里退化成首元素指针

    // 指针 +1 前进的是 sizeof(float) 个字节，而不是 1 个字节
    std::printf("sizeof(float) = %zu\n", sizeof(float));
    std::printf("(char*)(p+1) - (char*)p = %td bytes\n", (char*)(p + 1) - (char*)p);
    std::printf("p[3] = %.0f, *(p+3) = %.0f\n", p[3], *(p + 3));

    // 把这 6 个连续的 float 当成 2x3 行优先矩阵：
    // 元素 (i, j) 的位置 = i*stride0 + j*stride1，和 PyTorch 的 stride 是同一回事
    const int rows = 2, cols = 3;
    const int stride0 = cols, stride1 = 1;
    std::printf("as 2x3 (stride %d,%d):\n", stride0, stride1);
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) std::printf("%4.0f", p[i * stride0 + j * stride1]);
        std::printf("\n");
    }

    // 转置不搬数据，只交换 stride：读出来是 3x2，但内存访问变成跳着走
    std::printf("transposed 3x2 (stride %d,%d):\n", stride1, stride0);
    for (int i = 0; i < cols; ++i) {
        for (int j = 0; j < rows; ++j) std::printf("%4.0f", p[i * stride1 + j * stride0]);
        std::printf("\n");
    }
}

#include "square.h"

#define FACTOR 3  // 预处理阶段就被文本替换，编译器看不到 FACTOR 这个名字

int square_times(int x) { return x * x * FACTOR; }

int main() { return square_times(2); }  // 用退出码带出结果，省得引入 <iostream> 让 -E 输出变成几万行

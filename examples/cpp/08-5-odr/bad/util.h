#pragma once
// 非 inline 的函数定义放进头文件：每个 include 它的 .cpp 都会得到一份强定义
int square(int x) { return x * x; }

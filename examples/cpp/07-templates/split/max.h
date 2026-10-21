#pragma once
// 只有声明：调用方编译时看不到函数体，没法替调用方生成 max_of<int>
template <typename T>
T max_of(T a, T b);

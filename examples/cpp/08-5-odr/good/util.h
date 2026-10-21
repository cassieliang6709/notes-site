#pragma once
#include <cstdio>

// inline：允许多个 .cpp 各有一份定义，链接器只保留一份（要求每份完全相同）
inline int square(int x) { return x * x; }

// 模板：和 inline 一样按"可重复定义"处理，否则头文件里的模板根本没法用
template <typename T>
T cube(T x) { return x * x * x; }

// 类内定义的成员函数隐式 inline
struct Counter {
    int n = 0;
    int next() { return ++n; }
};

// static：每个 .cpp 一份私有副本，不冲突，但地址各不相同、代码重复
static int internal_helper() { return 42; }

// C++17 inline 变量：全程序只有一个对象
inline int global_calls = 0;

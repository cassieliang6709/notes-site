#!/bin/sh
mkdir -p build
/usr/bin/clang++ -std=c++20 -Wall main.cpp -o build/main && ./build/main
# 预期编译失败：展示 unique_ptr 不能拷贝时编译器的报错
/usr/bin/clang++ -std=c++20 copy_error.cpp -o build/copy_error

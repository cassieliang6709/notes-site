#!/bin/sh
mkdir -p build
/usr/bin/clang++ -std=c++20 -Wall main.cpp -o build/main && ./build/main
# span 不延长数据寿命：扩容后的悬空访问，ASan 当场报错
/usr/bin/clang++ -std=c++20 -g -fsanitize=address dangling.cpp -o build/dangling_asan && ./build/dangling_asan
# 绑定到临时对象：看编译器能否提前警告
/usr/bin/clang++ -std=c++20 -Wall -g -fsanitize=address temp.cpp -o build/temp_asan && ./build/temp_asan

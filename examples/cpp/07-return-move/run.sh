#!/bin/sh
mkdir -p build
# return std::move(local) 会阻止返回值优化，-Wall 下 clang 直接警告
/usr/bin/clang++ -std=c++20 -Wall -c pm.cpp -o build/pm.o

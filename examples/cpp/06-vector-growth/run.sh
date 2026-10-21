#!/bin/sh
set -e
mkdir -p build
/usr/bin/clang++ -std=c++20 -Wall main.cpp -o build/main
./build/main
# 用 ASan 抓扩容后旧迭代器的 use-after-free
/usr/bin/clang++ -std=c++20 -g -fsanitize=address stale.cpp -o build/stale_asan
./build/stale_asan || true

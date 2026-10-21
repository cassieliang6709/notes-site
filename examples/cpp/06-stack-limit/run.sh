#!/bin/sh
mkdir -p build
echo "ulimit -s = $(ulimit -s) KB"
/usr/bin/clang++ -std=c++20 -Wall main.cpp -o build/main
./build/main
echo "exit=$?"

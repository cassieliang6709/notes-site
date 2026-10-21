#!/bin/sh
set -e
mkdir -p build
/usr/bin/clang++ -std=c++20 -Wall main.cpp -o build/main
./build/main

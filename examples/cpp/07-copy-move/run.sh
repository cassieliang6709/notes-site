#!/bin/sh
set -e
mkdir -p build
/usr/bin/clang++ -std=c++20 -Wall main.cpp -o build/main
./build/main
/usr/bin/clang++ -std=c++20 -Wall no_noexcept.cpp -o build/no_noexcept
./build/no_noexcept

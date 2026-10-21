#!/bin/sh
set -x
mkdir -p build
/usr/bin/clang++ -std=c++20 -E square.cpp -o build/square.ii
/usr/bin/clang++ -std=c++20 -O1 -S square.cpp -o build/square.s
/usr/bin/clang++ -std=c++20 -O1 -c square.cpp -o build/square.o
/usr/bin/clang++ build/square.o -o build/square

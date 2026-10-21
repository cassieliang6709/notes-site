#!/bin/sh
mkdir -p build
CXX="/usr/bin/clang++ -std=c++20"
$CXX -c mathlib.cpp -o build/mathlib.o
$CXX -c main.cpp -o build/main.o
echo '$ nm build/mathlib.o'; nm build/mathlib.o
echo '$ nm build/main.o';    nm build/main.o
echo '$ link ok';  $CXX build/main.o build/mathlib.o -o build/app && ./build/app
echo '$ compile error'; $CXX -c bad_compile.cpp -o build/bad.o
echo '$ link error';    $CXX build/main.o -o build/app_missing

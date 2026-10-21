#!/bin/sh
mkdir -p build
CXX="/usr/bin/clang++ -std=c++20"
$CXX -Wall main.cpp -o build/main && ./build/main
echo '$ deduction error'
$CXX -c deduce_error.cpp -o build/deduce_error.o
echo '$ nm: every instantiation is a separate symbol'
$CXX -c main.cpp -o build/main.o && nm -C build/main.o | grep -E 'max_of|add_kernel'
nm -m build/main.o | grep -E 'max_of'
echo '$ template defined in .cpp, used from another .cpp'
$CXX -c split/max.cpp -o build/max.o
$CXX -c split/main.cpp -o build/split_main.o
nm -C build/max.o | grep max_of || echo '(max.o: no max_of symbol)'
$CXX build/split_main.o build/max.o -o build/split_app
echo '$ with explicit instantiation'
$CXX -c split/max_explicit.cpp -o build/max_explicit.o
nm -C build/max_explicit.o | grep max_of
$CXX build/split_main.o build/max_explicit.o -o build/split_app && ./build/split_app

#!/bin/sh
mkdir -p build
CXX="/usr/bin/clang++ -std=c++20"
echo '$ [1] header without include guard'
$CXX -c guard/main.cpp -o build/guard.o
echo '$ [1] with #pragma once'
$CXX -c guard_fixed/main.cpp -o build/guard_fixed.o && echo ok

echo '$ [2] non-inline function defined in header'
$CXX -c bad/a.cpp -o build/bad_a.o
$CXX -c bad/b.cpp -o build/bad_b.o
$CXX -c bad/main.cpp -o build/bad_main.o
nm -m build/bad_a.o | grep square
nm -m build/bad_b.o | grep square
$CXX build/bad_a.o build/bad_b.o build/bad_main.o -o build/bad_app

echo '$ [3] inline / template / in-class / static / inline variable'
$CXX -Wall -c good/a.cpp -o build/good_a.o
$CXX -Wall -c good/b.cpp -o build/good_b.o
$CXX -Wall -c good/main.cpp -o build/good_main.o
nm -m build/good_a.o | grep -E 'square|cube|Counter|internal_helper|global_calls'
$CXX build/good_a.o build/good_b.o build/good_main.o -o build/good_app && ./build/good_app

echo '$ [4] ODR violation: different inline definitions, -O0'
$CXX -O0 violation/a.cpp violation/b.cpp violation/main.cpp -o build/odr_O0 && ./build/odr_O0
echo '$ [4] link order b.cpp first'
$CXX -O0 violation/b.cpp violation/a.cpp violation/main.cpp -o build/odr_O0_rev && ./build/odr_O0_rev
echo '$ [4] -O2'
$CXX -O2 violation/a.cpp violation/b.cpp violation/main.cpp -o build/odr_O2 && ./build/odr_O2

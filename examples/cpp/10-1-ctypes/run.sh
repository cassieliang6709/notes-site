#!/bin/sh
mkdir -p build
/usr/bin/clang++ -std=c++20 -O2 -dynamiclib fastmath.cpp -o build/libfastmath.dylib
nm build/libfastmath.dylib | grep ' T '
../../.venv/bin/python demo.py

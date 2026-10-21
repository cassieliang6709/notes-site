#!/bin/sh
set -e
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
./build/demo
cmake -S . -B build-debug -DCMAKE_BUILD_TYPE=Debug
cmake --build build-debug
./build-debug/demo

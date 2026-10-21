#!/bin/sh
# 绝对路径：-D 传入的相对路径不按当前 shell 目录解释
CMAKE=$PWD/../../.venv/bin/cmake
PY=$PWD/../../.venv/bin/python
export CXX=/usr/bin/clang++
rm -rf build build-fail

echo "== 1. 不告诉 CMake pybind11 在哪"
$CMAKE -S . -B build-fail -DPython_EXECUTABLE=$PY 2>&1 | grep -v '^-- '

echo "== 2. 用 python -m pybind11 --cmakedir 设置 pybind11_DIR"
echo "cmakedir = $($PY -m pybind11 --cmakedir)"
$CMAKE -S . -B build -DPython_EXECUTABLE=$PY -Dpybind11_DIR=$($PY -m pybind11 --cmakedir)
$CMAKE --build build -v
ls build | grep basics

echo "== 3. import"
$PY demo.py

echo "== 4. 不指定 Python_EXECUTABLE：FindPython 挑中了 PATH 里另一个 Python"
rm -rf build-wrongpy
$CMAKE -S . -B build-wrongpy -Dpybind11_DIR=$($PY -m pybind11 --cmakedir) 2>&1 | grep 'Found Python'
$CMAKE --build build-wrongpy > /dev/null
ls build-wrongpy | grep basics
$PY -c "import sys; sys.path.insert(0, 'build-wrongpy'); import basics" 2>&1 | tail -1

echo "== 5. pybind11 的 cmakedir 也可以放进 CMAKE_PREFIX_PATH"
rm -rf build-prefix
$CMAKE -S . -B build-prefix -DPython_EXECUTABLE=$PY -DCMAKE_PREFIX_PATH=$($PY -m pybind11 --cmakedir) | grep pybind11_DIR

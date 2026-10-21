#!/bin/sh
PY=../../.venv/bin/python
mkdir -p build
# 扩展模块的后缀要和解释器匹配（这里是 .cpython-312-darwin.so），否则 import 不认
EXT=$($PY -c "import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX'))")
# -undefined dynamic_lookup：Python C API 符号不在链接时解析，import 时由解释器进程提供
/usr/bin/clang++ -std=c++20 -O2 -shared -fPIC $($PY -m pybind11 --includes) \
    -undefined dynamic_lookup basics.cpp -o build/basics$EXT
ls build
$PY demo.py

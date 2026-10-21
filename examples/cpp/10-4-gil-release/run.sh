#!/bin/sh
PY=../../.venv/bin/python
mkdir -p build
EXT=$($PY -c "import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX'))")
/usr/bin/clang++ -std=c++20 -O2 -shared -fPIC $($PY -m pybind11 --includes) \
    -undefined dynamic_lookup gil.cpp -o build/gil$EXT
$PY demo.py

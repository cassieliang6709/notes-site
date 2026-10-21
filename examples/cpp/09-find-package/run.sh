#!/bin/sh
# 用绝对路径：-D 传入的相对路径不是按当前 shell 目录解释的，FindPython 找不到就悄悄换成 PATH 里别的解释器
CMAKE=$PWD/../../.venv/bin/cmake
PY=$PWD/../../.venv/bin/python
export CXX=/usr/bin/clang++
rm -rf build-greet build-app build-app2 build-fail build-nohint install

echo "== 1. 构建并安装 greet 到 ./install"
$CMAKE -S greet -B build-greet -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=$PWD/install > /dev/null
$CMAKE --build build-greet > /dev/null
$CMAKE --install build-greet > /dev/null
find install -type f | sort

echo "== 2. 不告诉 CMake 去哪找：配置失败"
$CMAKE -S app -B build-fail -DPython_EXECUTABLE=$PY

echo "== 3. 用 CMAKE_PREFIX_PATH 指向安装前缀"
$CMAKE -S app -B build-app -DCMAKE_PREFIX_PATH=$PWD/install -DPython_EXECUTABLE=$PY
$CMAKE --build build-app
./build-app/app
$CMAKE --build build-app --target pyinfo

echo "== 4. 用 greet_DIR 直接指向 greetConfig.cmake 所在目录"
$CMAKE -S app -B build-app2 -Dgreet_DIR=$PWD/install/lib/cmake/greet -DPython_EXECUTABLE=$PY | grep 'greet_'

echo "== 5. 要求的版本比已安装的高"
$CMAKE -S app -B build-app2 -DGREET_MIN_VERSION=2.0 2>&1 | grep -v '^-- '
# 失败后缓存里的 greet_DIR 被改写成 NOTFOUND，下一次配置要重新指定
grep '^greet_DIR' build-app2/CMakeCache.txt

echo "== 6. 一个根本没装的包（LibTorch）"
$CMAKE -S app -B build-app2 -Dgreet_DIR=$PWD/install/lib/cmake/greet -DGREET_MIN_VERSION=1.0 -DWANT_TORCH=ON 2>&1 | grep -v '^-- '

echo "== 6b. Module 模式找不到（OpenMP）"
$CMAKE -S app -B build-app2 -DWANT_TORCH=OFF -DWANT_OPENMP=ON 2>&1 | grep -v '^-- '

echo "== 7. 不指定 Python_EXECUTABLE：FindPython 自己挑"
$CMAKE -S app -B build-nohint -DCMAKE_PREFIX_PATH=$PWD/install 2>&1 | grep 'Found Python'

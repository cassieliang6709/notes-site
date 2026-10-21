#!/bin/sh
rm -rf build && mkdir -p build
CXX="/usr/bin/clang++ -std=c++20"
$CXX -c overloads.cpp -o build/overloads.o
echo '$ nm build/overloads.o | grep " T "'; nm build/overloads.o | grep ' T '
echo '$ nm -C build/overloads.o | grep " T "'; nm -C build/overloads.o | grep ' T '
echo '$ c++filt __ZN3ops5scaleEfi'; c++filt __ZN3ops5scaleEfi

echo '### 源码兼容 != 二进制兼容'
$CXX -dynamiclib lib_v1.cpp -install_name @rpath/libadd.dylib -o build/libadd.dylib
$CXX -include add_v1.h app.cpp -Lbuild -ladd -Wl,-rpath,@executable_path -o build/app
./build/app
# 用 v2 原地替换 dylib，但不重新编译 app，模拟"升级了库、没重装扩展"
$CXX -dynamiclib lib_v2.cpp -install_name @rpath/libadd.dylib -o build/libadd.dylib
echo '$ nm build/libadd.dylib | grep add'; nm build/libadd.dylib | grep add
./build/app
echo "exit=$?"
echo '### 按 v2 头文件重新编译 app：源码没改，重新编译即可'
$CXX -include add_v2.h app.cpp -Lbuild -ladd -Wl,-rpath,@executable_path -o build/app
./build/app

#!/bin/sh
rm -rf build && mkdir -p build/lib
CXX="/usr/bin/clang++ -std=c++20"
$CXX -c vec.cpp -o build/vec.o

echo '### 静态库：.a 只是 .o 的打包'
ar rcs build/lib/libvec.a build/vec.o
ar t build/lib/libvec.a
# 直接把 .a 写进命令行：链接器从中挑出用得到的 .o 复制进可执行文件
$CXX main.cpp build/lib/libvec.a -o build/app_static && ./build/app_static
echo '$ otool -L build/app_static'; otool -L build/app_static

echo '### 动态库：install name 写成 @rpath/...，把"去哪找"推迟到可执行文件决定'
$CXX -dynamiclib vec.cpp -install_name @rpath/libvec.dylib -o build/lib/libvec.dylib
$CXX main.cpp -Lbuild/lib -lvec -Wl,-rpath,@executable_path/lib -o build/app_dyn
./build/app_dyn
echo '$ otool -L build/app_dyn'; otool -L build/app_dyn
echo '$ otool -l build/app_dyn | grep -A2 LC_RPATH'; otool -l build/app_dyn | grep -A2 LC_RPATH

echo '### 运行时装载错误：把 dylib 挪走'
mkdir -p build/elsewhere && mv build/lib/libvec.dylib build/elsewhere/
./build/app_dyn
echo "exit=$?"

echo '### DYLD_LIBRARY_PATH：直接运行能生效'
DYLD_LIBRARY_PATH=$PWD/build/elsewhere ./build/app_dyn
echo '### 经过 /bin/sh（SIP 保护的系统程序）就被清掉了'
DYLD_LIBRARY_PATH=$PWD/build/elsewhere /bin/sh -c 'echo "in sh: DYLD_LIBRARY_PATH=[$DYLD_LIBRARY_PATH]"; ./build/app_dyn'

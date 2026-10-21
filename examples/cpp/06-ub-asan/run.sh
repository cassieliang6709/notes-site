#!/bin/sh
mkdir -p build
# 不开 sanitizer：UB 不一定崩，常常"安静地算错"
/usr/bin/clang++ -std=c++20 -g oob.cpp -o build/oob && ./build/oob
/usr/bin/clang++ -std=c++20 -O2 oob.cpp -o build/oob_o2 && ./build/oob_o2
/usr/bin/clang++ -std=c++20 -g dangling.cpp -o build/dangling && ./build/dangling
# 开 ASan：第一次越界 / 访问已释放内存就报错并以非 0 退出
/usr/bin/clang++ -std=c++20 -g -fsanitize=address oob.cpp -o build/oob_asan && ./build/oob_asan
/usr/bin/clang++ -std=c++20 -g -fsanitize=address dangling.cpp -o build/dangling_asan && ./build/dangling_asan

#!/bin/sh
# 多线程同步示例：逐个编译运行。deadlock 的死锁版本需手动运行 ./build/deadlock bad（Ctrl+C 结束）
set -e
cd "$(dirname "$0")"
mkdir -p build
CXX="/usr/bin/clang++ -std=c++20 -O2 -pthread"
echo "== race -O0"
/usr/bin/clang++ -std=c++20 -O0 -pthread race.cpp -o build/race_O0
./build/race_O0
echo "== race -O2"
$CXX race.cpp -o build/race
./build/race
for f in condvar deadlock cas rwlock rwlock_mutex spinlock false_sharing release_acquire; do
    echo "== $f"
    $CXX $f.cpp -o build/$f
    ./build/$f
done
echo "== tsan"
/usr/bin/clang++ -std=c++20 -g -fsanitize=thread tsan.cpp -o build/tsan
./build/tsan 2>&1 | head -12 || true

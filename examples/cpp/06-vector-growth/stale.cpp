#include <cstdio>
#include <vector>

int main() {
    std::vector<int> v = {1, 2, 3, 4};
    int& first = v[0];   // 引用和指针一样，指向的是旧缓冲区
    v.push_back(5);      // size == capacity，触发扩容，旧缓冲区被释放
    std::printf("first = %d\n", first);
}

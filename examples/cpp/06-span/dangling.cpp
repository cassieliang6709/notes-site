#include <cstdio>
#include <span>
#include <vector>

int main() {
    std::vector<int> v = {1, 2, 3, 4};
    std::span<int> s = v;
    // span 不拥有数据：vector 扩容后 span 仍指着旧缓冲区
    v.push_back(5);
    std::printf("s[0] = %d\n", s[0]);
}

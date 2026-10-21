#include <cstdio>
#include <vector>

// 移动构造故意不标 noexcept：vector 扩容时无法保证"出错能回滚"，只好退回拷贝
struct M {
    M() {}
    M(const M&) { std::puts("  copy"); }
    M(M&&) { std::puts("  move"); }
};

int main() {
    std::vector<M> v;
    v.reserve(1);
    v.emplace_back();
    std::puts("grow:");
    v.emplace_back();
}

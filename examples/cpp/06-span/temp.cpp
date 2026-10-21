#include <span>
#include <vector>

std::vector<int> make() { return {1, 2, 3, 4}; }

int main() {
    // 临时 vector 在这一行结束时析构，span 立刻悬空
    std::span<const int> s = make();
    return s[0];
}

#include <memory>

int main() {
    auto p = std::make_unique<int>(1);
    auto q = p;  // 故意写错：unique_ptr 不能拷贝
}

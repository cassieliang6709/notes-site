#include <cstdio>
#include <memory>
#include <string>
#include <utility>
#include <vector>

// 不写析构 / 拷贝 / 移动：每个成员自己管自己的资源，编译器生成的版本就是正确的
struct Layer {
    std::string name;
    std::vector<float> weight;          // 可拷贝、可移动
    std::unique_ptr<float[]> scratch;   // 只能移动 -> 整个 Layer 自动变成只能移动
};

int main() {
    Layer a{"fc1", std::vector<float>(1024, 0.5f), std::make_unique<float[]>(256)};
    const float* old_data = a.weight.data();

    Layer b = std::move(a);  // 编译器生成的移动构造：逐成员移动
    std::printf("b.name = %s, b.weight.size() = %zu\n", b.name.c_str(), b.weight.size());
    std::printf("weight buffer reused (no copy): %s\n", b.weight.data() == old_data ? "yes" : "no");
    std::printf("a.weight.size() = %zu, a.scratch is %s\n", a.weight.size(), a.scratch ? "non-null" : "null");

    // Layer c = b;  // 打开这一行会编译失败：unique_ptr 成员让拷贝构造被隐式删除
}

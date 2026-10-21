#include <cstdio>
#include <string>
#include <utility>
#include <vector>

// 每个特殊成员函数都打印一行，用来观察编译器到底调用了哪一个
struct Noisy {
    std::string name;
    explicit Noisy(std::string n) : name(std::move(n)) { std::printf("  ctor        %s\n", name.c_str()); }
    Noisy(const Noisy& o) : name(o.name) { std::printf("  copy ctor   %s\n", name.c_str()); }
    // noexcept 很关键：vector 扩容时只有确定移动不会抛异常，才敢用移动代替拷贝
    Noisy(Noisy&& o) noexcept : name(std::move(o.name)) { std::printf("  move ctor   %s\n", name.c_str()); }
    Noisy& operator=(const Noisy& o) { name = o.name; std::printf("  copy assign %s\n", name.c_str()); return *this; }
    Noisy& operator=(Noisy&& o) noexcept { name = std::move(o.name); std::printf("  move assign %s\n", name.c_str()); return *this; }
    ~Noisy() { std::printf("  dtor        %s\n", name.empty() ? "(empty)" : name.c_str()); }
};

int main() {
    std::printf("[1] construct a\n");
    Noisy a("a");

    std::printf("[2] Noisy b = a;\n");
    Noisy b = a;

    std::printf("[3] Noisy c = std::move(a);\n");
    Noisy c = std::move(a);
    // 移动后的 a 仍是合法对象，可以析构、可以重新赋值，但内容不再可依赖
    std::printf("    a.name after move = \"%s\"\n", a.name.c_str());

    std::printf("[4] b = std::move(c);\n");
    b = std::move(c);

    std::printf("[5] push_back into vector (reserve 1, then grow)\n");
    std::vector<Noisy> v;
    v.reserve(1);
    v.push_back(Noisy("t1"));
    v.push_back(Noisy("t2"));  // 容量不够，旧元素要搬到新内存

    std::printf("[6] end of main\n");
}

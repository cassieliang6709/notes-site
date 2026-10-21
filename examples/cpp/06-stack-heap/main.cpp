#include <cstdio>

struct Tracer {
    const char* name;
    explicit Tracer(const char* n) : name(n) { std::printf("  construct %s\n", name); }
    ~Tracer() { std::printf("  destruct  %s\n", name); }
};

int main() {
    std::printf("enter main\n");
    Tracer a("a (stack)");
    {
        std::printf("enter inner scope\n");
        Tracer b("b (stack)");
        Tracer* h = new Tracer("h (heap)");  // 堆对象的生命周期不跟作用域走，必须手动 delete
        std::printf("leave inner scope\n");
        delete h;  // 去掉这一行，h 的析构永远不会运行 -> 内存泄漏
    }
    std::printf("leave main\n");
}

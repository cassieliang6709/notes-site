#include <cstdio>
#include <cstdlib>
#include <memory>
#include <new>

// 替换全局 operator new，数一数每种写法到底向堆要了几次内存
static int g_allocs = 0;
void* operator new(std::size_t n) {
    ++g_allocs;
    if (void* p = std::malloc(n)) return p;
    throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }

struct Weights { float w[16]; };

int main() {
    std::printf("sizeof(unique_ptr<Weights>) = %zu\n", sizeof(std::unique_ptr<Weights>));
    std::printf("sizeof(shared_ptr<Weights>) = %zu\n", sizeof(std::shared_ptr<Weights>));
    std::printf("sizeof(weak_ptr<Weights>)   = %zu\n", sizeof(std::weak_ptr<Weights>));

    g_allocs = 0;
    {
        // 对象和控制块分两次分配
        std::shared_ptr<Weights> a(new Weights{});
        std::printf("shared_ptr(new T): allocations = %d\n", g_allocs);
    }
    g_allocs = 0;
    {
        // 对象和控制块放在同一块内存里，一次分配
        auto b = std::make_shared<Weights>();
        std::printf("make_shared<T>():  allocations = %d\n", g_allocs);
        g_allocs = 0;
        auto c = b;  // 拷贝只改计数，不分配
        std::printf("copy shared_ptr:   allocations = %d, use_count = %ld\n", g_allocs, b.use_count());
    }
}

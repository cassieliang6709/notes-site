#include <cstdio>
#include <cstring>
#include <vector>

int main() {
    std::vector<float> v;
    // vector 对象本身只是三根指针；元素放在堆上，所以 sizeof 与元素个数无关
    std::printf("sizeof(std::vector<float>) = %zu\n", sizeof(v));
    v = {1, 2, 3};
    std::printf("sizeof after 3 elements   = %zu\n", sizeof(v));

    // 对象在栈上、元素在堆上：两个地址落在完全不同的区域
    std::printf("&v       = %p (stack)\n", static_cast<void*>(&v));
    std::printf("v.data() = %p (heap)\n", static_cast<void*>(v.data()));
    v.reserve(8);
    // 偷看 libc++ 的内部布局（实现细节，只为观察；正式代码别这么做）：三根指针依次是 begin / end / end_of_capacity
    float* raw[3];
    std::memcpy(raw, &v, sizeof(raw));
    std::printf("raw[0] == data()            ? %s\n", raw[0] == v.data() ? "yes" : "no");
    std::printf("raw[1] - raw[0] = %td (size = %zu)\n", raw[1] - raw[0], v.size());
    std::printf("raw[2] - raw[0] = %td (capacity = %zu)\n", raw[2] - raw[0], v.capacity());

    // 元素连续：相邻元素地址差正好是 sizeof(float)，可以把 data() 交给 C 接口或 kernel
    std::printf("&v[1] - &v[0] = %td bytes\n",
                reinterpret_cast<char*>(&v[1]) - reinterpret_cast<char*>(&v[0]));

    // 观察 capacity 何时变、data() 何时换地址
    std::vector<int> g;
    std::printf("\npush_back growth:\n");
    std::size_t last_cap = g.capacity();
    std::printf("  size=%2zu cap=%2zu\n", g.size(), g.capacity());
    for (int i = 0; i < 33; ++i) {
        const int* old = g.data();
        g.push_back(i);
        if (g.capacity() != last_cap) {
            std::printf("  size=%2zu cap=%2zu  data moved: %s\n", g.size(), g.capacity(),
                        (old != nullptr && old != g.data()) ? "yes" : (old ? "no" : "(first alloc)"));
            last_cap = g.capacity();
        }
    }

    // 扩容后旧指针指向已释放的内存；这里只比较地址，不解引用
    std::vector<int> w = {1, 2, 3, 4};
    const int* p = &w[0];
    std::printf("\nbefore: size=%zu cap=%zu, p == w.data() ? %s\n", w.size(), w.capacity(),
                p == w.data() ? "yes" : "no");
    w.push_back(5);
    std::printf("after : size=%zu cap=%zu, p == w.data() ? %s\n", w.size(), w.capacity(),
                p == w.data() ? "yes" : "no");

    // reserve 一次性分配好，之后 push_back 不再搬家，指针保持有效
    std::vector<int> r;
    r.reserve(1000);
    const int* r0 = r.data();
    for (int i = 0; i < 1000; ++i) r.push_back(i);
    std::printf("\nreserve(1000) then 1000 push_back: cap=%zu, data moved: %s\n", r.capacity(),
                r0 == r.data() ? "no" : "yes");

    // clear 只改 size，不还内存；想还内存要 shrink_to_fit（标准里只是请求）
    r.clear();
    std::printf("after clear: size=%zu cap=%zu\n", r.size(), r.capacity());
    r.shrink_to_fit();
    std::printf("after shrink_to_fit: size=%zu cap=%zu\n", r.size(), r.capacity());
}

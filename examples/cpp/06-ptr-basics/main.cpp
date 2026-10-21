#include <cstdio>

// 函数参数是值拷贝：想让函数改到调用方的变量，就得把"地址"或"引用"传进去
void add_one_by_value(int x) { x += 1; }
void add_one_by_pointer(int* p) { *p += 1; }
void add_one_by_ref(int& r) { r += 1; }

int main() {
    int a = 41;
    int* p = &a;   // p 里存的是 a 的地址
    int& r = a;    // r 不是新变量，只是 a 的另一个名字

    std::printf("a = %d, sizeof(a) = %zu\n", a, sizeof(a));
    std::printf("&a = %p, p = %p\n", (void*)&a, (void*)p);
    std::printf("*p = %d, sizeof(p) = %zu\n", *p, sizeof(p));
    std::printf("&r == &a ? %s\n", (&r == &a) ? "yes" : "no");

    add_one_by_value(a);
    std::printf("after by_value:   a = %d\n", a);
    add_one_by_pointer(&a);
    std::printf("after by_pointer: a = %d\n", a);
    add_one_by_ref(a);
    std::printf("after by_ref:     a = %d\n", a);

    int b = 100;
    p = &b;        // 指针可以改指向
    r = b;         // 引用不能改绑定：这一句是把 b 的值赋给 a
    std::printf("a = %d, *p = %d\n", a, *p);

    int* null_p = nullptr;  // 用 nullptr 明确表示"不指向任何对象"，解引用前要检查
    std::printf("null_p is %s\n", null_p ? "valid" : "null");
}

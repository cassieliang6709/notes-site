#include <cstdio>
#include <cstring>
#include <type_traits>

// ---- 函数模板：一份代码，编译器按用到的类型各生成一份 ----
template <typename T>
T max_of(T a, T b) {
    return a < b ? b : a;
}

// ---- 类模板：类型和编译期常数都可以当参数，N 进入类型，所以大小在编译期已知 ----
template <typename T, int N>
struct SmallVec {
    T data[N];
    constexpr int size() const { return N; }
};

// ---- 全特化：为某一个具体类型换一份实现 ----
template <typename T>
const char* type_name() { return "unknown"; }
template <> const char* type_name<float>() { return "float"; }
template <> const char* type_name<double>() { return "double"; }
template <> const char* type_name<int>() { return "int"; }

// ---- 偏特化（只有类模板能偏特化）：为"一类"类型换实现，这里是所有指针类型 ----
template <typename T>
struct Describe {
    static void print() { std::printf("value of %s\n", type_name<T>()); }
};
template <typename T>
struct Describe<T*> {
    static void print() { std::printf("pointer to %s\n", type_name<T>()); }
};

// ---- 仿 PyTorch 的 dtype 分发：运行期的 dtype 变成编译期的 scalar_t ----
enum class DType { Float32, Float64, Int32 };

// kernel 只写一次，scalar_t 由调用方决定；每种 dtype 会实例化出一份独立的机器码
template <typename scalar_t>
void add_kernel(const void* a, const void* b, void* out, int n) {
    auto pa = static_cast<const scalar_t*>(a);
    auto pb = static_cast<const scalar_t*>(b);
    auto po = static_cast<scalar_t*>(out);
    for (int i = 0; i < n; ++i) po[i] = pa[i] + pb[i];
}

// 宏把 switch 样板藏起来：每个 case 里定义同名的 scalar_t，再调用同一个 lambda
#define MY_DISPATCH(dtype, ...)                                       \
    switch (dtype) {                                                  \
        case DType::Float32: { using scalar_t = float;  __VA_ARGS__(); break; } \
        case DType::Float64: { using scalar_t = double; __VA_ARGS__(); break; } \
        case DType::Int32:   { using scalar_t = int;    __VA_ARGS__(); break; } \
    }

void add(DType dt, const void* a, const void* b, void* out, int n) {
    MY_DISPATCH(dt, [&] {
        std::printf("  dispatch -> add_kernel<%s>, sizeof(scalar_t) = %zu\n",
                    type_name<scalar_t>(), sizeof(scalar_t));
        add_kernel<scalar_t>(a, b, out, n);
    });
}

int main() {
    std::printf("[deduction]\n");
    std::printf("max_of(3, 7)            = %d\n", max_of(3, 7));          // T = int
    std::printf("max_of(2.5, 1.0)        = %g\n", max_of(2.5, 1.0));      // T = double
    std::printf("max_of<double>(1, 2.5)  = %g\n", max_of<double>(1, 2.5)); // 显式指定，int 1 被转换
    static_assert(std::is_same_v<decltype(max_of(3, 7)), int>);

    std::printf("\n[class template]\n");
    SmallVec<float, 4> v{{1, 2, 3, 4}};
    SmallVec<float, 8> w{};
    std::printf("SmallVec<float,4>: size()=%d sizeof=%zu\n", v.size(), sizeof(v));
    std::printf("SmallVec<float,8>: size()=%d sizeof=%zu\n", w.size(), sizeof(w));
    std::printf("same type? %s\n",
                std::is_same_v<decltype(v), decltype(w)> ? "yes" : "no");

    std::printf("\n[specialization]\n");
    Describe<float>::print();
    Describe<double*>::print();
    Describe<char>::print();

    std::printf("\n[dispatch]\n");
    float fa[3] = {1, 2, 3}, fb[3] = {10, 20, 30}, fo[3];
    add(DType::Float32, fa, fb, fo, 3);
    std::printf("  out = %g %g %g\n", fo[0], fo[1], fo[2]);
    int ia[3] = {1, 2, 3}, ib[3] = {100, 200, 300}, io[3];
    add(DType::Int32, ia, ib, io, 3);
    std::printf("  out = %d %d %d\n", io[0], io[1], io[2]);
}

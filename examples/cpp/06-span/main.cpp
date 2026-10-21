#include <array>
#include <cstdio>
#include <span>
#include <vector>

// 接收 span 而不是 (const float*, size_t)：长度和指针绑在一起，调用方不可能传错长度
float sum(std::span<const float> xs) {
    float s = 0;
    for (float x : xs) s += x;  // span 有 begin/end，可以 range-for
    return s;
}

// 写入版本用 span<float>：非 const 元素，函数能改调用方的数据（span 不拷贝元素）
void scale(std::span<float> xs, float k) {
    for (float& x : xs) x *= k;
}

int main() {
    std::vector<float> v = {1, 2, 3, 4, 5, 6};
    float c_arr[3] = {10, 20, 30};
    std::array<float, 2> a = {100, 200};

    // 同一个函数接收三种容器，不需要模板、不需要拷贝
    std::printf("sum(vector) = %g\n", sum(v));
    std::printf("sum(C array) = %g\n", sum(c_arr));
    std::printf("sum(std::array) = %g\n", sum(a));

    std::span<float> s = v;
    std::printf("sizeof(span<float>) = %zu, sizeof(span<float, 4>) = %zu\n",
                sizeof(s), sizeof(std::span<float, 4>));
    std::printf("s.data() == v.data() ? %s, s.size() = %zu\n",
                s.data() == v.data() ? "yes" : "no", s.size());

    // subspan 是 O(1) 的视图切片，相当于 tensor 的 narrow：只改指针和长度
    std::span<float> mid = s.subspan(2, 3);
    std::printf("mid = [%g %g %g], offset = %td elements\n", mid[0], mid[1], mid[2],
                mid.data() - v.data());

    scale(mid, 10);
    std::printf("after scale(mid, 10): v = [");
    for (float x : v) std::printf(" %g", x);
    std::printf(" ]\n");
}

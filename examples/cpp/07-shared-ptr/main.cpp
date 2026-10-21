#include <cstdio>
#include <memory>

struct Weights {
    ~Weights() { std::printf("  Weights freed\n"); }
};

int main() {
    auto w = std::make_shared<Weights>();
    std::printf("after make_shared: use_count = %ld\n", w.use_count());
    {
        auto w2 = w;  // 拷贝 shared_ptr 只是计数 +1，Weights 本身不复制
        std::printf("copy into w2:      use_count = %ld\n", w.use_count());
        auto w3 = w;
        std::printf("copy into w3:      use_count = %ld\n", w.use_count());
    }
    std::printf("w2, w3 out of scope: use_count = %ld\n", w.use_count());

    auto w4 = std::move(w);  // 移动只是转交，计数不变，w 变空
    std::printf("move into w4:      use_count = %ld, w is %s\n", w4.use_count(), w ? "non-null" : "null");

    std::printf("w4.reset():\n");
    w4.reset();  // 最后一个持有者放手，计数归零才真正释放
    std::printf("end of main\n");
}

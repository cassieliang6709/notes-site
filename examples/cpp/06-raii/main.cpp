#include <cstdio>
#include <cstdlib>
#include <stdexcept>

// 把"申请/释放"绑定到对象生命周期：只要对象离开作用域（正常返回、提前 return、异常），
// 析构函数一定会运行，调用方就不需要记得写 free
class Buffer {
public:
    explicit Buffer(size_t n) : n_(n), data_(static_cast<float*>(std::malloc(n * sizeof(float)))) {
        if (!data_) throw std::bad_alloc();
        std::printf("  Buffer(%zu) malloc\n", n_);
    }
    ~Buffer() {
        std::free(data_);
        std::printf("  ~Buffer(%zu) free\n", n_);
    }
    // 两个 Buffer 共享同一块 data_ 会导致 double free，所以先禁止拷贝（下一篇讲 move）
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;

    float* data() { return data_; }
    size_t size() const { return n_; }

private:
    size_t n_;
    float* data_;
};

void work(bool fail) {
    Buffer buf(4);
    for (size_t i = 0; i < buf.size(); ++i) buf.data()[i] = float(i);
    if (fail) throw std::runtime_error("something went wrong");
    std::printf("  work done, buf[3] = %.0f\n", buf.data()[3]);
}

int main() {
    std::printf("normal path:\n");
    work(false);
    std::printf("exception path:\n");
    try {
        work(true);
    } catch (const std::exception& e) {
        std::printf("  caught: %s\n", e.what());
    }
}

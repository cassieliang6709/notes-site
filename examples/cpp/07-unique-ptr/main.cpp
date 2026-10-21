#include <cstdio>
#include <memory>
#include <utility>

struct Tensor {
    int id;
    explicit Tensor(int i) : id(i) { std::printf("  Tensor %d alloc\n", id); }
    ~Tensor() { std::printf("  Tensor %d free\n", id); }
};

// 参数按值接收 unique_ptr = 在接口上写明"调用后所有权归我"
void consume(std::unique_ptr<Tensor> t) {
    std::printf("  consume got Tensor %d\n", t->id);
}  // t 在这里析构，Tensor 随之释放

// 返回 unique_ptr = "调用方拿到所有权"，不需要写 std::move，返回值会自动移动
std::unique_ptr<Tensor> make(int id) { return std::make_unique<Tensor>(id); }

int main() {
    auto p = make(1);
    std::printf("sizeof(unique_ptr) = %zu, sizeof(raw ptr) = %zu\n", sizeof(p), sizeof(Tensor*));

    auto q = std::move(p);  // 所有权从 p 转到 q，没有任何 Tensor 被复制
    std::printf("after move: p is %s, q->id = %d\n", p ? "non-null" : "null", q->id);

    std::printf("call consume:\n");
    consume(std::move(q));
    std::printf("back in main, q is %s\n", q ? "non-null" : "null");

    auto r = make(2);
    std::printf("end of main\n");
}

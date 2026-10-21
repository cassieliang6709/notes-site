#include <cstdio>
#include <memory>

struct NodeStrong {
    const char* name;
    std::shared_ptr<NodeStrong> other;
    explicit NodeStrong(const char* n) : name(n) {}
    ~NodeStrong() { std::printf("  ~NodeStrong %s\n", name); }
};

struct NodeWeak {
    const char* name;
    std::shared_ptr<NodeWeak> next;  // 正向边：持有
    std::weak_ptr<NodeWeak> prev;    // 反向边：只观察、不让计数 +1
    explicit NodeWeak(const char* n) : name(n) {}
    ~NodeWeak() { std::printf("  ~NodeWeak %s\n", name); }
};

int main() {
    std::printf("[strong cycle]\n");
    {
        auto a = std::make_shared<NodeStrong>("A");
        auto b = std::make_shared<NodeStrong>("B");
        a->other = b;
        b->other = a;
        std::printf("  a.use_count = %ld, b.use_count = %ld\n", a.use_count(), b.use_count());
    }
    std::printf("  (left scope: no destructor ran -> leaked)\n");

    std::printf("[shared next + weak prev]\n");
    std::weak_ptr<NodeWeak> observer;
    {
        auto a = std::make_shared<NodeWeak>("A");
        auto b = std::make_shared<NodeWeak>("B");
        a->next = b;
        b->prev = a;
        observer = a;
        std::printf("  a.use_count = %ld, b.use_count = %ld\n", a.use_count(), b.use_count());
        // weak_ptr 不能直接解引用：先 lock() 换成 shared_ptr，对象已死时拿到的是空指针
        if (auto sp = b->prev.lock()) std::printf("  b->prev.lock() ok: %s\n", sp->name);
    }
    std::printf("  observer.expired() = %s\n", observer.expired() ? "true" : "false");
}

#include <cstdio>

int main() {
    int* p = new int(42);
    delete p;
    // delete 之后 p 里的地址还在，但它指向的对象已经死了：p 成了悬垂指针
    std::printf("*p = %d\n", *p);
}

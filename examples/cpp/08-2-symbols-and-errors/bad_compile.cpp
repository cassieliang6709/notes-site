int add(int a, int b);

int main() {
    return add(1, "two");  // 类型不对：编译器拿声明一对照就能发现
}

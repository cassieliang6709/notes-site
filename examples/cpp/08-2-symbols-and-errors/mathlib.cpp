// 定义 add；static 的 helper 只在本文件可见，用来对比 nm 里的大小写
static int helper(int x) { return x + 1; }

int counter = 0;  // 已初始化的全局变量 → 数据段符号

int add(int a, int b) {
    ++counter;
    return helper(a) + b - 1;
}

template <typename T>
T max_of(T a, T b) { return a < b ? b : a; }

int main() {
    // 两个实参推出的 T 不一致（int vs double），推导失败；模板推导不做隐式转换
    return max_of(1, 2.5);
}

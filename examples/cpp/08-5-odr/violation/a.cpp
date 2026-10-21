// 两个 .cpp 各自"内联定义"了同名函数，但内容不同：违反 ODR，编译器和链接器都不报错
inline int scale() { return 2; }
int from_a() { return scale(); }

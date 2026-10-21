#include "shape.h"
#include "tensor.h"   // tensor.h 又 include 了一次 shape.h，Shape 在同一个 .cpp 里被定义两遍
int main() { Tensor t{{2, 3}, nullptr}; return t.shape.rows; }

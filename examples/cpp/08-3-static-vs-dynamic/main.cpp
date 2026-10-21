#include <cstdio>
#include "vec.h"

int main() {
    float a[] = {1, 2, 3}, b[] = {4, 5, 6};
    std::printf("dot = %.1f\n", dot(a, b, 3));
}

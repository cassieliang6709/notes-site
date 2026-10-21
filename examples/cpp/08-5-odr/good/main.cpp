#include <cstdio>
#include "util.h"
int use_a();
int use_b();
int main() {
    int a = use_a(), b = use_b();
    std::printf("use_a = %d, use_b = %d, global_calls = %d\n", a, b, global_calls);
}

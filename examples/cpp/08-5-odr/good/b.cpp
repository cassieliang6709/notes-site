#include "util.h"
int use_b() {
    ++global_calls;
    std::printf("b.cpp: &internal_helper = %p, &global_calls = %p\n",
                reinterpret_cast<void*>(&internal_helper), static_cast<void*>(&global_calls));
    return square(4) + cube(3);
}

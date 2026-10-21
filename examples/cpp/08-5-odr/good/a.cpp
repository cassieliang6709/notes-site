#include "util.h"
int use_a() {
    ++global_calls;
    Counter c;
    c.next();
    std::printf("a.cpp: &internal_helper = %p, &global_calls = %p\n",
                reinterpret_cast<void*>(&internal_helper), static_cast<void*>(&global_calls));
    return square(3) + cube(2) + c.next();
}

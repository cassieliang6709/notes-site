// extern "C"：让符号名就是 "sum_f32"，ctypes 才能按字符串查到；C++ 名字会被 mangle
extern "C" {

double sum_f32(const float* x, long n) {
    double s = 0.0;  // 用 double 累加，减少 float 求和的舍入误差
    for (long i = 0; i < n; ++i) s += x[i];
    return s;
}

void scale_inplace(float* x, long n, float k) {
    for (long i = 0; i < n; ++i) x[i] *= k;
}

}

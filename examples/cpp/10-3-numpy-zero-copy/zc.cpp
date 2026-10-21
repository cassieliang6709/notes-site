#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <cstdint>

namespace py = pybind11;

// 默认 flags = forcecast：dtype 不对时 pybind11 会悄悄转换成一个新数组
void scale_default(py::array_t<float> a, float k) {
    auto r = a.mutable_unchecked();  // unchecked：跳过每次访问的边界检查，热循环里才快
    for (py::ssize_t i = 0; i < r.size(); ++i) r(i) *= k;
}

// c_style：要求行优先连续；不满足时同样会生成连续的副本
void scale_c(py::array_t<float, py::array::c_style> a, float k) {
    float* p = a.mutable_data();  // 连续才能放心当一维指针用
    for (py::ssize_t i = 0; i < a.size(); ++i) p[i] *= k;
}

// 把数据地址交给 Python，用来判断 C++ 看到的是不是原来那块内存
std::uintptr_t addr_default(py::array_t<float> a) { return reinterpret_cast<std::uintptr_t>(a.data()); }
std::uintptr_t addr_c(py::array_t<float, py::array::c_style> a) { return reinterpret_cast<std::uintptr_t>(a.data()); }

PYBIND11_MODULE(zc, m) {
    m.def("scale_default", &scale_default);
    m.def("scale_c", &scale_c);
    // noconvert：宁可报 TypeError，也不要偷偷拷贝——原地修改的接口应该这样写
    m.def("scale_strict", &scale_c, py::arg("a").noconvert(), py::arg("k"));
    m.def("addr_default", &addr_default);
    m.def("addr_c", &addr_c);
}

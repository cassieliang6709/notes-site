#include <pybind11/pybind11.h>
#include <cstdint>

namespace py = pybind11;

// 纯 C++ 计算：不碰任何 Python 对象，所以可以安全地放掉 GIL
static std::uint64_t spin(std::uint64_t n) {
    std::uint64_t x = 0;
    for (std::uint64_t i = 0; i < n; ++i) x = x * 6364136223846793005ULL + i;  // 有依赖链，编译器没法把循环优化掉
    return x;
}

std::uint64_t work_hold(std::uint64_t n) { return spin(n); }

std::uint64_t work_release(std::uint64_t n) {
    std::uint64_t r;
    {
        py::gil_scoped_release release;  // 析构时自动重新拿回 GIL，异常路径也不会漏
        r = spin(n);
    }
    return r;  // 返回值要转换成 Python int，此时必须已经持有 GIL
}

PYBIND11_MODULE(gil, m) {
    m.def("work_hold", &work_hold);
    m.def("work_release", &work_release);
    // 另一种写法：用 call_guard 让整个函数体在无 GIL 状态下运行
    m.def("work_guard", &spin, py::call_guard<py::gil_scoped_release>());
}

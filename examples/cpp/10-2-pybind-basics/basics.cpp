#include <pybind11/pybind11.h>
#include <pybind11/stl.h>  // 让 std::vector <-> list 自动转换；不 include 就会报类型无法转换
#include <string>
#include <vector>

namespace py = pybind11;

int add(int a, int b) { return a + b; }

// 一个有状态的 C++ 对象：Python 侧拿到的是包装，真正的数据在 C++ 堆上
class Counter {
public:
    explicit Counter(std::string name) : name_(std::move(name)) {}
    void add(int k) { total_ += k; history_.push_back(k); }
    int total() const { return total_; }
    const std::vector<int>& history() const { return history_; }
    std::string repr() const { return "<Counter " + name_ + " total=" + std::to_string(total_) + ">"; }
private:
    std::string name_;
    int total_ = 0;
    std::vector<int> history_;
};

// 模块名必须和编译出来的文件名前缀一致，否则 import 时找不到 PyInit_basics
PYBIND11_MODULE(basics, m) {
    m.doc() = "pybind11 最小例子";
    m.def("add", &add, "两个整数相加", py::arg("a"), py::arg("b") = 1);

    py::class_<Counter>(m, "Counter")
        .def(py::init<std::string>())
        .def("add", &Counter::add)
        .def_property_readonly("total", &Counter::total)
        .def("history", &Counter::history)  // 返回时会把 vector 拷贝成新的 list
        .def("__repr__", &Counter::repr);
}

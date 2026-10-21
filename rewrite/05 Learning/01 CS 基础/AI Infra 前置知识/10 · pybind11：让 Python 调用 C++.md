---
title: pybind11：让 Python 调用 C++
description: ctypes、pybind11 绑定与 CMake 构建、numpy 零拷贝、释放 GIL
updated: 2026-10-22
tags:
  - C++
  - Python
  - AI-Infra
  - PyTorch
---

# pybind11：让 Python 调用 C++

> **前置知识**：[[05 Learning/01 CS 基础/AI Infra 前置知识/06 · C++ 指针、连续内存与 RAII|C++ 指针与连续内存]]、[[05 Learning/01 CS 基础/AI Infra 前置知识/08 · 编译、链接与动态库|extern "C" 与动态库]]、[[05 Learning/01 CS 基础/AI Infra 前置知识/09 · 最小 CMake 项目|CMake 与 find_package]]、[[05 Learning/01 CS 基础/AI Infra 前置知识/04 · Python 并发：GIL、线程、进程与 asyncio|GIL]]、numpy 的 dtype 与 stride。

> [!abstract] 要点
> - ctypes 不用编译胶水代码，但签名手写，写错不报错只出错值；pybind11 由 C++ 类型自动生成绑定，有类型检查，能绑定类
> - 真实项目用 CMake 构建扩展：`find_package(pybind11 CONFIG REQUIRED)` + `pybind11_add_module`，`pybind11_DIR` 取 `python -m pybind11 --cmakedir`，并显式指定 `Python_EXECUTABLE`，否则可能编出别的 Python 版本的模块
> - `py::array_t` 能零拷贝读写 numpy 内存，前提是 dtype 匹配（按需还要连续）；不满足时默认**悄悄拷贝**，原地修改丢失，用 `noconvert()` 改成报错
> - 纯 C++ 计算段用 `py::gil_scoped_release` 释放 GIL，多线程才能并行
> - PyTorch 自定义算子同理：`torch.utils.cpp_extension` 替你推出编译参数，`TORCH_LIBRARY` 注册进 dispatcher

例子在 `examples/cpp/10-*/`（每个目录一个 `run.sh`），输出均为 macOS（Apple Silicon）、Python 3.12、pybind11 3.1、numpy 2.5、CMake 4.4 上的实际结果。

## 1. 为什么要跨语言

Python 逐元素循环很慢：每一步都要做类型检查、引用计数和解释器分派，每个 float 都是一个堆上的对象。C++ 循环直接对连续内存做机器指令，但写接口繁琐。所以 numpy、PyTorch、vLLM 都是**底层算子用 C++/CUDA、接口用 Python**，中间那层叫绑定（binding）：把 Python 对象转成 C++ 参数，调用，再把结果转回 Python 对象。绑定本身有开销，所以要让一次调用做足够多的工作（传整个数组，而不是在 Python 里逐元素调 C++）。

## 2. ctypes：调用 C 接口的动态库

`ctypes` 是标准库，能加载动态库并按符号名调用函数。C++ 侧用 `extern "C"` 导出，避免名字被 mangle：

```cpp
extern "C" {
double sum_f32(const float* x, long n) {
    double s = 0.0;  // 用 double 累加，减少 float 求和的舍入误差
    for (long i = 0; i < n; ++i) s += x[i];
    return s;
}
void scale_inplace(float* x, long n, float k) { for (long i = 0; i < n; ++i) x[i] *= k; }
}
```

```python
lib = ctypes.CDLL("build/libfastmath.dylib")
# ctypes 不读头文件，签名全靠手写；不写 restype 时默认把返回值当 int
lib.sum_f32.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_long]
lib.sum_f32.restype = ctypes.c_double
a = np.arange(5, dtype=np.float32)
ptr = a.ctypes.data_as(ctypes.POINTER(ctypes.c_float))  # numpy 缓冲区地址，不拷贝
print("sum   =", lib.sum_f32(ptr, a.size))
lib.scale_inplace(ptr, a.size, 10.0); print("a     =", a)
lib.sum_f32.restype = ctypes.c_int  # 故意写错
print("wrong =", lib.sum_f32(ptr, a.size))
```

```text
sum   = 10.0
a     = [ 0. 10. 20. 30. 40.]
wrong = -1023311840
```

`scale_inplace` 改的就是 numpy 的内存。最后一行是陷阱：`restype` 写错时不报错，读到的是无关数据，连跑三次分别是 `-356098912`、`-758748064`、`1757698752`。ctypes 适合调用现成的 C 库，接口一多就容易写错。

```quiz
单选：ctypes 里把 `restype` 错写成 `c_int`（实际返回 `double`），会怎样？
- [ ] 抛出 `TypeError`，提示返回值类型不匹配
- [ ] 自动把 double 转成 int，得到 `10`
- [x] 不报错，返回一个无意义的整数，每次可能不同
> ctypes 看不到 C++ 签名，只按声明的 `restype` 解释返回值。arm64 上 double 放在浮点寄存器，按 int 读的是另一个寄存器的残留值。
> 没有类型信息可查，所以既不报错，也不会做数值转换。
```

## 3. pybind11：绑定函数和类

pybind11 是只有头文件的 C++ 库，写一个 `PYBIND11_MODULE` 就能编译出可 `import` 的扩展模块：

```cpp
#include <pybind11/stl.h>  // 让 std::vector 自动转成 list
class Counter {
public:
    explicit Counter(std::string name);
    void add(int k);          // total_ += k，并记进 history_
    int total() const;
    const std::vector<int>& history() const;
    std::string repr() const;  // 以上实现略，见例子源码
};

// 模块名必须和文件名前缀一致，否则 import 时找不到 PyInit_basics
PYBIND11_MODULE(basics, m) {
    m.def("add", &add, "两个整数相加", py::arg("a"), py::arg("b") = 1);
    py::class_<Counter>(m, "Counter")
        .def(py::init<std::string>())
        .def("add", &Counter::add)
        .def_property_readonly("total", &Counter::total)
        .def("history", &Counter::history)
        .def("__repr__", &Counter::repr);
}
```

```sh
EXT=$(python -c "import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX'))")  # .cpython-312-darwin.so
clang++ -std=c++20 -O2 -shared -fPIC $(python -m pybind11 --includes) \
    -undefined dynamic_lookup basics.cpp -o build/basics$EXT
```

`-undefined dynamic_lookup` 是 macOS 需要的：Python C API 符号（如 `PyBaseObject_Type`）不在链接时解析，`import` 时由正在运行的解释器提供。去掉它，链接器报 `Undefined symbols ... "_PyBaseObject_Type"`。Linux 链接共享库默认允许未定义符号，不需要这个参数。

`import basics` 时，Python 在 `sys.path` 的每个目录里找 `basics` 加上本解释器认的后缀，3.12 在本机认的是 `importlib.machinery.EXTENSION_SUFFIXES` = `['.cpython-312-darwin.so', '.abi3.so', '.so']`；找到后用 `dlopen` 加载，再调用其中的 `PyInit_basics` 拿到模块对象。所以文件名前缀必须和 `PYBIND11_MODULE` 的名字一致：把同一个文件改名成 `other.cpython-312-darwin.so` 再 `import other`，实测报 `ImportError: dynamic module does not define module export function (PyInit_other)`。

```python
print(basics.add(2, 3), basics.add(a=10))
c = basics.Counter("clicks"); c.add(3); c.add(4)
print(c, c.total, c.history())
basics.add("2", 3)
```

```text
5 11
<Counter clicks total=7> 7 [3, 4]
TypeError: add(): incompatible function arguments. The following argument types are supported:
```

对比 ctypes：签名从 C++ 类型自动推出，传错类型直接 `TypeError`，类和属性也能绑定。代价是要编译，且扩展和 Python 版本绑定（后缀里的 `cpython-312`）。

```quiz
多选：关于上面的扩展，哪些说法正确？
- [x] 扩展文件名前缀必须是 `basics`，与 `PYBIND11_MODULE(basics, m)` 一致
- [x] `c.history()` 返回的是拷贝出来的新 list，对它 append 不影响 C++ 对象
- [ ] Python 3.11 也能直接 import 这个 `.cpython-312-darwin.so`
- [ ] 给 `int` 参数传 `"2"` 时，pybind11 会自动转成整数
> import 时 Python 按文件名找 `PyInit_<模块名>`，两边必须一致。`stl.h` 按值转换，实测 append 后再调 `c.history()` 仍是 `[1]`。
> 扩展依赖具体 Python 版本的 C API，后缀不对不会被识别。str 不会被隐式转成 int，实际输出就是 `TypeError`。
```

## 4. 用 CMake 构建扩展：`pybind11_add_module`

第 3 节那条 `clang++` 命令要自己凑齐四样东西：Python 和 pybind11 的头文件路径、扩展后缀、`-shared -fPIC`、macOS 上的 `-undefined dynamic_lookup`。换 Linux、换 Python 版本、多几个源文件，命令都得跟着改。真实项目（PyTorch、vLLM 的 C++ 部分）都交给 CMake：pybind11 安装时自带 CMake 的 Config 文件，提供 `pybind11_add_module` 这个函数，上面四样由它负责。机制就是 [[05 Learning/01 CS 基础/AI Infra 前置知识/09 · 最小 CMake 项目|最小 CMake 项目]] 第 6 节的 `find_package` Config 模式。

例子在 `examples/cpp/10-5-pybind-cmake/`，源码直接复用 `10-2-pybind-basics/basics.cpp`，只换构建方式：

```cmake
cmake_minimum_required(VERSION 3.20)
project(pybind_cmake_demo LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# 先自己找 Python：Development.Module 只要头文件，不要求 libpython，
# 扩展模块本来就不该链接 libpython（符号由运行它的解释器提供）
find_package(Python 3.12 COMPONENTS Interpreter Development.Module REQUIRED)

# pybind11 是 pip 包，自带 pybind11Config.cmake，所以走 Config 模式
find_package(pybind11 CONFIG REQUIRED)

# 复用 10-2 的源码：代码不变，只换构建方式
pybind11_add_module(basics ../10-2-pybind-basics/basics.cpp)
```

### 4.1 让 CMake 找到 pybind11

pip 把 pybind11 的 Config 文件装在 `site-packages/pybind11/share/cmake/pybind11/` 下，这不在 CMake 默认搜索的任何前缀里，所以直接配置会失败（路径缩写：`<venv>` 是示例 venv，`.` 是例子目录）：

```text
$ cmake -S . -B build-fail -DPython_EXECUTABLE=<venv>/bin/python
CMake Error at CMakeLists.txt:15 (find_package):
  Could not find a package configuration file provided by "pybind11" with any
  of the following names:

    pybind11.cps
    pybind11Config.cmake
    pybind11-config.cmake

  Add the installation prefix of "pybind11" to CMAKE_PREFIX_PATH or set
  "pybind11_DIR" to a directory containing one of the above files.  If
  "pybind11" provides a separate development package or SDK, be sure it has
  been installed.
```

`python -m pybind11 --cmakedir` 打印的正是 `pybind11Config.cmake` 所在目录，用它设置 `pybind11_DIR`：

```text
$ python -m pybind11 --cmakedir
<venv>/lib/python3.12/site-packages/pybind11/share/cmake/pybind11
$ cmake -S . -B build -DPython_EXECUTABLE=<venv>/bin/python -Dpybind11_DIR=$(python -m pybind11 --cmakedir)
-- The CXX compiler identification is AppleClang 21.0.0.21000101
...
-- Found Python: <venv>/bin/python (found suitable version "3.12.12", minimum required is "3.12") found components: Interpreter Development.Module
-- Performing Test HAS_FLTO_THIN
-- Performing Test HAS_FLTO_THIN - Success
-- Performing Test HAS_FLTO
-- Performing Test HAS_FLTO - Success
-- Found pybind11: <venv>/lib/python3.12/site-packages/pybind11/include (found version "3.1.0")
-- pybind11_DIR = <venv>/lib/python3.12/site-packages/pybind11/share/cmake/pybind11
-- pybind11_VERSION = 3.1.0
-- Configuring done (5.1s)
```

用哪个 `python` 跑 `-m pybind11 --cmakedir`，就拿到哪个环境里的 pybind11，所以这一步也要用项目的 venv。把同一个目录放进 `CMAKE_PREFIX_PATH` 也能找到（实测得到同样的 `pybind11_DIR`），因为 CMake 会在前缀本身下面找 `pybind11Config.cmake`。

### 4.2 构建出了什么

```text
$ cmake --build build -v
[ 50%] Building CXX object CMakeFiles/basics.dir/.../10-2-pybind-basics/basics.cpp.o
/usr/bin/clang++ -Dbasics_EXPORTS -isystem ~/.local/share/uv/python/cpython-3.12-macos-aarch64-none/include/python3.12 -isystem <venv>/lib/python3.12/site-packages/pybind11/include -O3 -DNDEBUG -std=gnu++20 -arch arm64 -fPIC -fvisibility=hidden -flto ... -c .../10-2-pybind-basics/basics.cpp
[100%] Linking CXX shared module basics.cpython-312-darwin.so
/usr/bin/clang++ -O3 -DNDEBUG -arch arm64 -bundle -Wl,-headerpad_max_install_names -Xlinker -undefined -Xlinker dynamic_lookup -flto -o basics.cpython-312-darwin.so "CMakeFiles/basics.dir/.../basics.cpp.o"
/usr/bin/strip -x ./build/basics.cpython-312-darwin.so
[100%] Built target basics
$ python demo.py
loaded from: basics.cpython-312-darwin.so
5 11
<Counter clicks total=7> 7 [3, 4]
```

（Python 头文件在 uv 管理的 CPython 目录下，因为这个 venv 是基于 uv 的 Python 建的。）和第 3 节的手写命令逐项对照：

| | 手写 `clang++`（第 3 节） | `pybind11_add_module` |
|---|---|---|
| 头文件 | `$(python -m pybind11 --includes)` | `find_package(Python)` 和 `pybind11` 提供，用 `-isystem` 加入，这些头文件里的警告不会刷屏 |
| 扩展后缀 | 手动查 `EXT_SUFFIX` | 自动：`basics.cpython-312-darwin.so` |
| 库类型 | `-shared` | `-bundle`：CMake 的 `MODULE` 库，只能被 `dlopen` 加载、不能被别的程序链接，正是扩展模块的用法 |
| 未定义的 Python 符号 | 手写 `-undefined dynamic_lookup` | 自动加上（`-Xlinker -undefined -Xlinker dynamic_lookup`） |
| 符号可见性 | 默认导出所有非 static 函数 | `-fvisibility=hidden`：自己的函数不再导出（见下面的 `nm`） |
| 优化 | `-O2` | Release 下 `-O3 -DNDEBUG`，加 `-flto`（配置时先测试编译器支持），并用 `strip -x` 去掉本地符号减小体积 |

用 `nm -gU` 看两个 `.so` 导出了哪些符号：

```text
$ nm -gU 10-2-pybind-basics/build/basics.cpython-312-darwin.so     # 手写命令
0000000000000798 T _PyInit_basics
0000000000000790 T __Z3addii
0000000000014654 T __ZN7Counter3addEi
0000000000003a00 T __ZN8pybind1117error_already_set23m_fetched_error_deleterEPNS_6detail25error_fetch_and_normalizeE
0000000000014740 T __ZNK7Counter4reprEv
0000000000014730 T __ZNK7Counter5totalEv
0000000000014738 T __ZNK7Counter7historyEv
0000000000023121 S __ZNSt3__119piecewise_constructE
$ nm -gU 10-5-pybind-cmake/build/basics.cpython-312-darwin.so      # pybind11_add_module
0000000000000f38 T _PyInit_basics
0000000000006998 T __ZN8pybind1117error_already_set23m_fetched_error_deleterEPNS_6detail25error_fetch_and_normalizeE
```

Python 只需要 `PyInit_basics` 这一个入口。手写版本把 `add(int, int)`、`Counter::add` 等也导出了：这些符号对 Python 没用，还增加了和同一进程里其他库同名符号冲突的机会。pybind11 自己的命名空间在头文件里已经标成隐藏，所以手写版本漏出来的主要是你自己的函数。体积也从 291456 字节降到 199184 字节（LTO、strip 和隐藏符号共同的结果）。

源码一行没改，`import` 结果和第 3 节完全一样。区别在于：换到 Linux 它会改用 `-shared` 和 `.cpython-312-x86_64-linux-gnu.so` 这类后缀，换 Python 版本只需换 `Python_EXECUTABLE`，加源文件只改 `pybind11_add_module` 那一行。

### 4.3 坑：CMake 选中了另一个 Python

不传 `-DPython_EXECUTABLE`，其余不变：

```text
$ cmake -S . -B build-wrongpy -Dpybind11_DIR=$(python -m pybind11 --cmakedir)
-- Found Python: /opt/homebrew/Frameworks/Python.framework/Versions/3.14/bin/python3.14 (found suitable version "3.14.8", minimum required is "3.12") found components: Interpreter Development.Module
$ cmake --build build-wrongpy
$ ls build-wrongpy | grep basics
basics.cpython-314-darwin.so
$ python -c "import sys; sys.path.insert(0, 'build-wrongpy'); import basics"
ModuleNotFoundError: No module named 'basics'
```

配置和构建都成功，`FindPython` 在 `PATH` 里找到 Homebrew 的 3.14（满足"≥ 3.12"），于是编出了 `cpython-314` 的模块。venv 的 3.12 只认 `.cpython-312-darwin.so` 后缀，看不到这个文件，报的是 `ModuleNotFoundError` 而不是版本不匹配，很容易误以为是 `sys.path` 写错了。规则：**编译扩展时总是显式传 `Python_EXECUTABLE`（绝对路径），并且和之后运行它的解释器是同一个**；遇到 `No module named` 时先 `ls` 一下文件名里的 `cpython-3xx` 对不对。

```quiz
单选：用 `pybind11_add_module` 构建成功，目录里有 `fastops.cpython-311-darwin.so`，但在项目 venv（Python 3.12）里 `import fastops` 报 `ModuleNotFoundError`。最可能的原因是？
- [ ] 忘了在 C++ 里写 `PYBIND11_MODULE(fastops, m)`
- [x] 配置时 CMake 选中了 Python 3.11，扩展按 3.11 编译，3.12 不认这个后缀
- [ ] `pybind11_DIR` 指错了目录
- [ ] macOS 上必须把 `.so` 改名成 `.dylib` 才能 import
> 文件名里的 `cpython-311` 说明扩展是为 3.11 编的。3.12 只找 `.cpython-312-darwin.so` 等自己的后缀，看不到这个文件，所以报找不到模块。修法是配置时显式传 `Python_EXECUTABLE`。
> 漏写 `PYBIND11_MODULE` 时文件能被找到，报的是缺少初始化函数的 `ImportError`；`pybind11_DIR` 错了在配置阶段就失败，不会构建成功；扩展模块在 macOS 上就是 `.so` 后缀，改成 `.dylib` 反而找不到。
```

```quiz
多选：和第 3 节的手写 `clang++` 命令相比，`pybind11_add_module` 自动做了哪些事？
- [x] 根据找到的 Python 生成正确的扩展后缀
- [x] 在 macOS 上加 `-undefined dynamic_lookup`，让 Python C API 符号在 import 时解析
- [x] 用 `-fvisibility=hidden` 让自己写的函数（如 `add`）不再被导出
- [ ] 把扩展链接到 `libpython`，这样不依赖运行它的解释器
> 后缀、未定义符号的处理、符号可见性都在上面 `-v` 的真实命令和 `nm` 输出里能看到。
> 链接命令里没有 libpython：扩展模块用的是加载它的那个解释器进程里的符号，CMakeLists 里也只要了 `Development.Module`（头文件），没要 `Development.Embed`。
```

## 5. `py::array_t` 与零拷贝

`py::array_t<T>` 接收 numpy 数组，`data()` / `mutable_data()` 给出底层指针，`mutable_unchecked()` 提供不做边界检查、按 stride 寻址的访问。条件满足时 C++ 拿到的就是 numpy 那块内存，称为**零拷贝**（zero-copy）。

```cpp
// 默认 flags 含 forcecast：dtype 不对时会悄悄转换成新数组
void scale_default(py::array_t<float> a, float k) {
    auto r = a.mutable_unchecked();  // 跳过逐元素边界检查，热循环才快
    for (py::ssize_t i = 0; i < r.size(); ++i) r(i) *= k;
}
// c_style：要求行优先连续，不满足时生成连续副本
void scale_c(py::array_t<float, py::array::c_style> a, float k) {
    float* p = a.mutable_data();  // 连续才能当一维指针用
    for (py::ssize_t i = 0; i < a.size(); ++i) p[i] *= k;
}
// noconvert：宁可报 TypeError 也不偷偷拷贝
m.def("scale_strict", &scale_c, py::arg("a").noconvert(), py::arg("k"));
```

另外导出两个返回 `a.data()` 地址的函数，与 Python 侧 `arr.ctypes.data` 比较，判断是不是同一块内存。实验结果：

```text
== 1. float32 且连续：零拷贝，原地修改可见
same buffer: True
a = [ 0. 10. 20. 30.]
== 2. dtype 不匹配（float64）：默认 forcecast 会拷贝，修改丢失
same buffer: False
b = [0. 1. 2. 3.]
== 3. 非连续（步长切片）+ c_style：拷贝成连续副本，修改丢失
v.flags.c_contiguous: False  same buffer: False
base = [0. 1. 2. 3. 4. 5. 6. 7.]
== 4. 非连续 + 默认 flags：不拷贝，按 stride 访问，修改可见
same buffer: True
base = [ 0.  1. 20.  3. 40.  5. 60.  7.]
== 5. noconvert：不满足条件直接报错
float64 -> TypeError
strided -> TypeError
list -> TypeError
float32 contiguous -> ok [ 0. 10. 20. 30.]
== 6. 只读数组：写之前 pybind11 会检查 writeable
ValueError: array is not writeable
```

| 输入 | `array_t<float>` | `array_t<float, c_style>` | 加 `noconvert()` |
|---|---|---|---|
| float32、连续 | 零拷贝 | 零拷贝 | 零拷贝 |
| float64 | 拷贝，修改丢失 | 拷贝，修改丢失 | `TypeError` |
| float32、非连续 | 零拷贝，按 stride | 拷贝，修改丢失 | `TypeError` |
| Python list | 拷贝 | 拷贝 | `TypeError` |

最危险的是第 2、3 种：**没有报错，原地修改却丢了**。原地修改的接口应加 `noconvert()`，或在 C++ 里检查 dtype 和 stride 后主动报错。第 4 种正确是因为 `mutable_unchecked()` 遵守 stride；把 `mutable_data()` 当连续指针用之前必须先保证连续。

```quiz
单选：签名是 `void f(py::array_t<float> a)`，Python 传入 `np.zeros(4)` 并期望原地修改。结果是？
- [ ] 抛出 `TypeError`，因为 dtype 不匹配
- [x] 调用成功，但改的是临时 float32 副本，原数组不变
- [ ] 调用成功，原数组被修改
> `np.zeros(4)` 默认是 float64，`array_t` 默认带 `forcecast`，于是创建 float32 新数组传给 C++，返回后副本被丢弃。
> 只有加 `py::arg().noconvert()` 才会报 `TypeError`；原数组不会被修改。
```

## 6. 释放 GIL

GIL（Global Interpreter Lock）保证同一时刻只有一个线程执行 Python 字节码。调进 C++ 时线程仍**持有** GIL；如果 C++ 只做纯计算、不碰 Python 对象，就可以先放掉：

```cpp
std::uint64_t work_release(std::uint64_t n) {
    std::uint64_t r;
    {
        py::gil_scoped_release release;  // 析构时自动拿回 GIL，异常路径也不会漏
        r = spin(n);                     // 纯 C++ 循环
    }
    return r;  // 转成 Python int 时必须已持有 GIL
}
m.def("work_guard", &spin, py::call_guard<py::gil_scoped_release>());  // 整个函数无 GIL 运行
```

4 个线程各跑一份同样的计算（本机 4 个性能核）：

```text
1 thread            : 0.42s
4 threads work_hold    : 1.66s
4 threads work_release : 0.43s
4 threads work_guard   : 0.42s
```

不释放时 4 个线程排队，耗时约为单线程 4 倍；释放后真正并行。规则：释放期间不能创建、读取或修改任何 Python 对象（包括 `py::array_t` 的引用计数），要用的数据先取成裸指针。

```quiz
多选：在 `py::gil_scoped_release` 的作用域里，哪些操作安全？
- [x] 对事先取出的 `float*` 指针做循环计算
- [x] 调用只用 C++ 标准库的函数
- [ ] 构造一个 `py::list` 并 append
- [ ] 调用 `py::print` 打日志
> 无 GIL 时只能做和解释器无关的事，纯 C++ 计算和裸指针读写都可以。
> 创建 Python 对象、`py::print` 都要访问解释器状态，必须先重新获得 GIL（离开作用域或用 `py::gil_scoped_acquire`）。
```

## 7. 联系到 PyTorch 自定义算子

PyTorch 的 C++ 扩展是同一套思路，参数从 numpy 数组换成 `torch::Tensor`。下面是骨架，**本篇未运行**：

```cpp
#include <torch/extension.h>

torch::Tensor scale_cpu(const torch::Tensor& x, double k) {
    TORCH_CHECK(x.is_contiguous(), "x must be contiguous");  // 同第 5 节：先检查再拿裸指针
    auto out = torch::empty_like(x);
    // ... 用 x.data_ptr<float>() / out.data_ptr<float>() 写循环
    return out;
}
// schema 字符串声明参数和返回类型，算子出现在 torch.ops.myops 下
TORCH_LIBRARY(myops, m) { m.def("scale(Tensor x, float k) -> Tensor"); }
// 按设备注册实现；CUDA 版本可以另写一个 TORCH_LIBRARY_IMPL(myops, CUDA, m)
TORCH_LIBRARY_IMPL(myops, CPU, m) { m.impl("scale", &scale_cpu); }
```

```python
from torch.utils.cpp_extension import load
load(name="my_ops", sources=["my_ops.cpp"], is_python_module=False)  # 开发时即时编译并加载
torch.ops.myops.scale(torch.ones(4), 2.0)
# 发布时在 setup.py 里用 CppExtension / CUDAExtension + BuildExtension 打包
```

- `torch.utils.cpp_extension` 和第 4 节的 `pybind11_add_module` 是同一思路：从**当前运行的 Python 和 torch** 推出编译参数，再调用编译器。它知道 torch 的头文件目录（里面自带一份 pybind11）、Python 头文件、要链接的 `c10` / `torch` / `torch_cpu` / `torch_python` 库、扩展后缀，还会加上 `TORCH_EXTENSION_NAME` 等宏。区别只在构建工具：`load()` 生成 ninja 构建文件、在缓存目录里即时编译；`setup.py` 里的 `BuildExtension` 走 setuptools。两者都不经过 CMake。
- 因为参数取自"当前运行的 Python 和 torch"，4.3 节的坑在这里同样存在：用哪个环境构建，就只能在哪个环境里 import。
- 想用 CMake 的项目，torch 也提供 Config 文件：把 `torch.utils.cmake_prefix_path` 加进 `CMAKE_PREFIX_PATH`，再 `find_package(Torch REQUIRED)`。vLLM 就是 `setup.py` 调 CMake、CMake 再找 Torch 的结构。
- 也可以用 `PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)` 直接绑定；`TORCH_LIBRARY` 则注册进 PyTorch 的 dispatcher（按设备、autograd 等分发调用的机制），`torch.compile` 等工具也能识别。
- `.so` 链接的是当前环境的 libtorch，换 torch 版本就要重新编译，否则就是上一篇的 `undefined symbol`。

## 自测题

> [!question]- ctypes 和 pybind11 各适合什么场景？
> ctypes 不用编译胶水代码，适合调用已有的 C 接口库，但签名手写、写错不报错。pybind11 要编译扩展，但类型检查自动生成，能绑定类和 numpy 数组，适合自己写的 C++ 代码。

> [!question]- 用 CMake 构建 pybind11 扩展，配置时要传哪两个变量？各自防止什么问题？
> `pybind11_DIR=$(python -m pybind11 --cmakedir)`：pip 装的 pybind11 把 Config 文件放在 `site-packages` 里，不在 CMake 的默认搜索前缀中，不给就报找不到 `pybind11Config.cmake`。`Python_EXECUTABLE=<venv 的 python 绝对路径>`：不给时 FindPython 可能在 `PATH` 里选中另一个版本，编出 `cpython-3xx` 后缀不对的模块，运行时报 `ModuleNotFoundError`。

> [!question]- `py::array_t` 什么时候零拷贝，什么时候会悄悄拷贝？
> dtype 匹配且满足 flags 要求（如 `c_style` 要求连续）时零拷贝；dtype 不匹配（默认 forcecast）或要求连续而输入不连续时生成副本，原地修改不会反映到原数组。加 `noconvert()` 后改为抛 `TypeError`；只读数组在写入时抛 `ValueError`。

> [!question]- 为什么释放 GIL 能让多线程变快？有什么限制？
> 持有 GIL 时多个线程调用 C++ 函数也只能排队。释放后纯 C++ 计算可在多核上并行。限制是释放期间不能访问任何 Python 对象，数据要先取成裸指针，返回结果前重新获得 GIL。

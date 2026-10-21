---
title: 最小 CMake 项目
description: CMake 的 target、PUBLIC/PRIVATE、构建类型与 find_package 找依赖
updated: 2026-10-22
tags:
  - C++
  - AI-Infra
  - 编译
  - CMake
---

# 最小 CMake 项目

> **前置知识**：知道 `.cpp` → `.o` → 可执行文件的过程、`-I` 和静态库是什么（见 [[05 Learning/01 CS 基础/AI Infra 前置知识/08 · 编译、链接与动态库|编译、链接与动态库]]）。

> [!abstract] 要点
> - 构建系统负责算依赖、拼编译命令、只重编改过的文件；CMake 不直接编译，它**生成** Makefile / Ninja 文件再交给它们执行
> - 一切围绕 **target**：`add_library` / `add_executable` 定义 target，`target_*` 给它加属性
> - PRIVATE = 只有自己用；PUBLIC = 自己用，并传给链接自己的 target
> - 构建产物放在单独的 `build/` 目录；Debug 带调试信息不优化，Release 开 `-O3` 并关掉 `assert`
> - `find_package` 找别人装好的库，交回 **imported target**（如 `greet::greet`、`Threads::Threads`）；Config 模式读库自己安装的 `<Pkg>Config.cmake`，找不到就把安装前缀加进 `CMAKE_PREFIX_PATH` 或直接设 `<Pkg>_DIR`

例子在 `examples/cpp/09-cmake-minimal/`（第 1–5 节）和 `examples/cpp/09-find-package/`（第 6 节），各有一个 `run.sh`。输出是 macOS（Apple Silicon，Apple clang 21，CMake 4.4）上的实际结果，例子目录的绝对路径缩写成了 `.`，示例 venv 缩写成 `<venv>`。

## 1. 为什么需要构建系统

例子是一个小库 `vecmath`（一个 `dot` 函数）加一个调用它的程序 `demo`：

```text
09-cmake-minimal/
├── CMakeLists.txt
├── include/vecmath/vecmath.h   # 对外接口：只有 dot 的声明
├── src/detail.h                # 库内部的辅助函数
├── src/vecmath.cpp
└── app/main.cpp                # 调用 vecmath::dot
```

不用任何工具，手工构建要四条命令：

```text
$ clang++ -std=c++20 -O2 -Iinclude -Isrc -c src/vecmath.cpp -o vecmath.o
$ ar rcs libvecmath.a vecmath.o
$ clang++ -std=c++20 -O2 -Iinclude -c app/main.cpp -o main.o
$ clang++ main.o libvecmath.a -o demo
$ ./demo
NDEBUG not defined: assert() is active
dot sum = 209715200, time = 215 ms
```

能跑，但要人记住：每个文件需要哪些 `-I`（`main.cpp` 要 `include/`，却不该看到 `src/`）、库要先于程序构建、改了一个 `.cpp` 后哪些文件过期需要重编；换到 Linux（`g++`、`.so`）或 Windows（MSVC、`.dll`）选项又全变了。

**构建系统**把这些交给工具。Make 能管依赖和增量，但编译命令仍要手写。**CMake** 再往上一层：只需描述"有哪些 target、彼此什么关系"，CMake 据此**生成** Makefile 或 Ninja 文件（所以叫 meta build system），由它们调用编译器。

## 2. 最小的 `CMakeLists.txt`

```cmake
cmake_minimum_required(VERSION 3.20)
project(vecmath_demo LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 没指定构建类型时默认用 Release，避免不小心拿未优化的二进制测性能
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

add_library(vecmath STATIC src/vecmath.cpp)
# include/ 是对外接口：用 vecmath 的人也需要看到 -> PUBLIC
# src/ 是内部实现细节：只有 vecmath 自己编译时需要 -> PRIVATE
target_include_directories(vecmath
  PUBLIC  ${CMAKE_CURRENT_SOURCE_DIR}/include
  PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)

add_executable(demo app/main.cpp)
# 链接的同时会继承 vecmath 的 PUBLIC 属性，所以 demo 不用再手动加 -I
target_link_libraries(demo PRIVATE vecmath)
```

| 命令 | 作用 |
|---|---|
| `cmake_minimum_required` | 最低 CMake 版本，也决定启用哪些新行为 |
| `project` | 项目名和语言，在这里检测编译器 |
| `add_library(名字 STATIC ...)` | 定义库 target；`STATIC` 出 `.a`，`SHARED` 出 `.so` / `.dylib` |
| `add_executable(名字 ...)` | 定义可执行文件 target |
| `target_include_directories` | 加头文件搜索路径（`-I`） |
| `target_link_libraries(A 范围 B)` | A 链接 B，并继承 B 的 PUBLIC 属性 |

**target** 是一个要构建出来的东西（库或程序），身上挂着源文件、include 路径、编译选项、依赖等属性。现代 CMake 用 `target_*` 把设置挂到具体 target 上，而不是用全局的 `include_directories()`，每个 target 拿到什么都清楚可查。

```quiz
单选：CMake 和 Make 的关系是什么？
- [ ] CMake 是 Make 的新版本，可以直接调用编译器替代 Make
- [x] CMake 根据 `CMakeLists.txt` 生成 Makefile（或 Ninja 等文件），再由它们调用编译器
- [ ] CMake 只用于 Windows，Make 只用于 Linux
> CMake 是 meta build system，本例默认生成 Makefile，`build/` 目录里能看到它。
> 它不替代 Make，而是站在其上；支持多平台、多生成器正是它跨平台的来源。
```

## 3. out-of-source build

```text
$ cmake -S . -B build
-- The CXX compiler identification is AppleClang 21.0.0.21000101
-- Detecting CXX compiler ABI info - done
-- Check for working CXX compiler: /usr/bin/c++ - skipped
-- Detecting CXX compile features - done
-- Configuring done (2.9s)
-- Generating done (0.0s)
-- Build files have been written to: ./build
$ cmake --build build
[ 25%] Building CXX object CMakeFiles/vecmath.dir/src/vecmath.cpp.o
[ 50%] Linking CXX static library libvecmath.a
[ 50%] Built target vecmath
[ 75%] Building CXX object CMakeFiles/demo.dir/app/main.cpp.o
[100%] Linking CXX executable demo
[100%] Built target demo
$ ./build/demo
NDEBUG defined: assert() is compiled out
dot sum = 209715200, time = 135 ms
```

1. **配置**（configure）：`-S` 源码目录，`-B` 构建目录。CMake 检测编译器、读 `CMakeLists.txt`，在 `build/` 里生成 Makefile 和 `CMakeCache.txt`（缓存配置变量）。
2. **构建**：`cmake --build build` 调用底层工具。比直接 `make` 好在换成 Ninja 时命令不变。

产物全在 `build/`，源码目录保持干净，这叫 **out-of-source build**：删掉 `build/` 就是彻底清理，`build/`（Release）和 `build-debug/`（Debug）可以并存。

**`CMakeCache.txt`** 是每个构建目录自己的变量表。命令行 `-DNAME=VALUE` 写进这里，之后在同一目录重新配置时沿用，不用每次再传；`set(NAME 默认值 CACHE ...)` 只在缓存里还没有这个变量时生效，不会覆盖已有的值。所以"改了 `CMakeLists.txt` 里的默认值却不起作用""上次失败的查找结果一直留着"这类怪问题，第一步通常是删掉构建目录重来（第 6.6 节有一个真实例子）。

**增量构建**：只 `touch app/main.cpp` 再构建，CMake 只重编这一个文件：

```text
[ 50%] Built target vecmath
[ 75%] Building CXX object CMakeFiles/demo.dir/app/main.cpp.o
[100%] Linking CXX executable demo
[100%] Built target demo
```

## 4. PUBLIC 与 PRIVATE

用 `cmake --build build -v` 看真实的编译命令（摘关键部分）：

```text
# 编译 vecmath.cpp：PUBLIC 和 PRIVATE 的路径都有
/usr/bin/c++  -I./include -I./src -O3 -DNDEBUG -std=gnu++20 ... -c ./src/vecmath.cpp
# 编译 main.cpp：只继承到了 PUBLIC 的 include/
/usr/bin/c++  -I./include -O3 -DNDEBUG -std=gnu++20 ... -c ./app/main.cpp
```

（`-std=gnu++20` 是因为 CMake 默认开启 GNU 扩展，想要严格的 `-std=c++20` 可以加 `set(CMAKE_CXX_EXTENSIONS OFF)`。）

三个关键字的含义，以"A 的属性 X"为例：

| 关键字 | A 自己用 X 吗 | 链接 A 的 target 拿到 X 吗 | 典型场景 |
|---|---|---|---|
| `PRIVATE` | 是 | 否 | 只在 `.cpp` 里用到的头文件、库 |
| `PUBLIC` | 是 | 是 | 出现在 A 的公开头文件里的东西 |
| `INTERFACE` | 否 | 是 | 纯头文件库（自己没有 `.cpp` 要编译） |

判断标准：**使用者 `#include` 你的公开头文件时需不需要它**。`vecmath.h` 使用者必须能找到，所以 PUBLIC；`detail.h` 只被 `vecmath.cpp` 用，所以 PRIVATE，外部想依赖它也找不到。

如果把 `include/` 误写成 PRIVATE 再构建：

```text
[ 75%] Building CXX object CMakeFiles/demo.dir/app/main.cpp.o
./app/main.cpp:6:10: fatal error: 'vecmath/vecmath.h' file not found
    6 | #include "vecmath/vecmath.h"
      |          ^~~~~~~~~~~~~~~~~~~
1 error generated.
```

库自己编译成功，错误出在使用者那边：头文件路径没有传过去。

```quiz
单选：库 `A` 的公开头文件 `a.h` 里写了 `#include <fmt/core.h>`，`A` 应该怎样链接 `fmt`？
- [ ] `target_link_libraries(A PRIVATE fmt)`，因为只有 A 的代码在用 fmt
- [x] `target_link_libraries(A PUBLIC fmt)`
- [ ] `target_link_libraries(A INTERFACE fmt)`
> 使用者 `#include "a.h"` 时会间接 include `fmt/core.h`，fmt 的路径必须传给使用者，即 PUBLIC。
> 写 PRIVATE 时 A 自己能编译，使用者却找不到 `fmt/core.h`，是上面那个错误的翻版。INTERFACE 表示 A 自己不用，但 A 的 `.cpp` 同样要用到 fmt。
```

```quiz
多选：`target_link_libraries(demo PRIVATE vecmath)` 做了哪些事？
- [x] 把 `libvecmath.a` 加到 demo 的链接命令里
- [x] 让 demo 编译时拿到 vecmath 的 PUBLIC include 路径
- [x] 保证 vecmath 在 demo 之前构建
- [ ] 让 demo 编译时也能找到 vecmath 的 PRIVATE 路径 `src/`
> 一条命令同时建立了链接关系、属性传递和构建顺序：vecmath 先构建，demo 的编译命令带 `-I./include`。
> demo 的编译命令里没有 `-I./src`。这里的 PRIVATE 修饰的是 demo 对 vecmath 的依赖要不要继续往下传，和 vecmath 自己的 PRIVATE 属性是两回事。
```

## 5. Debug 与 Release

`CMAKE_BUILD_TYPE` 决定加哪组编译选项。从 `build/CMakeCache.txt` 里能查到默认值：

```text
CMAKE_CXX_FLAGS_DEBUG:STRING=-g
CMAKE_CXX_FLAGS_RELEASE:STRING=-O3 -DNDEBUG
```

- **Debug**：`-g` 调试信息、不优化（即 `-O0`），适合调试器单步、配合 ASan 查错。
- **Release**：`-O3` 优化，`-DNDEBUG` 让 `assert()` 被编译掉。
- 另有 `RelWithDebInfo`（`-O2 -g -DNDEBUG`）和 `MinSizeRel`（优化体积）。

用不同构建目录分别配置，同一份代码跑两次：

```text
$ cmake -S . -B build-debug -DCMAKE_BUILD_TYPE=Debug && cmake --build build-debug
$ ./build-debug/demo
NDEBUG not defined: assert() is active
dot sum = 209715200, time = 683 ms
$ ./build/demo
NDEBUG defined: assert() is compiled out
dot sum = 209715200, time = 135 ms
```

Debug 慢了约 5 倍，所以**测性能一定用 Release**；而 Release 里 `assert` 不执行，**不要把有副作用的代码写进 `assert(...)`**。

```quiz
单选：代码里写了 `assert(load_weights(path));`，Debug 下一切正常，Release 下模型输出全是随机值，最可能的原因是？
- [ ] Release 的 `-O3` 优化出了 bug
- [x] Release 定义了 `NDEBUG`，整个 `assert` 表达式连同 `load_weights` 调用都被删掉了
- [ ] Release 不支持 `assert`，会报编译错误
> 定义了 `NDEBUG` 时 `assert(expr)` 展开为空，`load_weights` 根本没被调用。应写成 `bool ok = load_weights(path); assert(ok);`。
> 编译器优化出 bug 的概率远小于这种误用；`assert` 在 Release 下能编译，只是不起作用。
```

## 6. find_package：使用装在别处的库

前五节的 `vecmath` 和 `demo` 在同一个 `CMakeLists.txt` 里，CMake 知道 `vecmath` 的一切。实际项目更多是依赖**已经装好的库**：系统的 pthread、某个 Python、pip 装的 pybind11、LibTorch。要用它们，需要知道头文件在哪、库文件在哪、还要加什么编译 / 链接选项，而这些在每台机器上都不一样。

`find_package(<Pkg>)` 负责把这些信息找出来，结果通常是一个 **imported target**：一个不需要 CMake 构建、但挂好了 include 路径、库文件位置等属性的 target。拿到后像链接 `vecmath` 一样 `target_link_libraries(app PRIVATE greet::greet)`，属性就按第 4 节的规则传给 `app`。

### 6.1 Module 模式与 Config 模式

`find_package` 有两种找法，区别在于"描述这个库的 `.cmake` 文件是谁写的"：

| | Module 模式 | Config 模式 |
|---|---|---|
| 读哪个文件 | `Find<Pkg>.cmake` | `<Pkg>Config.cmake` 或 `<pkg>-config.cmake` |
| 谁写的 | CMake 自带（CMake 4.4 带了 162 个），或项目自己放在 `CMAKE_MODULE_PATH` 里 | 库自己在**安装时生成** |
| 怎么得出结果 | 在常见位置**猜**头文件和库文件，做编译测试 | 直接读出安装时记录的真实路径 |
| 例子 | `Threads`、`Python`、`OpenMP`、`CUDAToolkit` | `pybind11`、`Torch`、本节的 `greet` |

不写模式时，`find_package` 先找 `Find<Pkg>.cmake`，找不到再退回 Config 模式；写了 `CONFIG` 就只走 Config 模式。现代库倾向于提供 Config 文件：由库自己说明"我装在哪、要什么选项"，比 CMake 在系统里猜可靠。

### 6.2 Config 文件从哪来：装一个库看看

例子里 `greet/` 是一个小静态库，它的 `CMakeLists.txt` 除了 `add_library`，还写了安装规则（完整见例子源码）：

```cmake
target_include_directories(greet PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)

include(GNUInstallDirs)
# EXPORT 把 target 的属性（库文件位置、PUBLIC include 路径）记下来，后面生成 greetTargets.cmake
install(TARGETS greet EXPORT greetTargets ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
# NAMESPACE 让使用者写 greet::greet：带 :: 的名字 CMake 会当 target 检查，拼错立即报错
install(EXPORT greetTargets NAMESPACE greet::
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/greet)

include(CMakePackageConfigHelpers)
# find_package(greet 1.0) 这种带版本的请求要靠 ConfigVersion 文件判断兼容性
write_basic_package_version_file(greetConfigVersion.cmake COMPATIBILITY SameMajorVersion)
install(FILES greetConfig.cmake ${CMAKE_CURRENT_BINARY_DIR}/greetConfigVersion.cmake
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/greet)
```

`$<BUILD_INTERFACE:...>` / `$<INSTALL_INTERFACE:...>` 是生成器表达式：构建时用源码里的 `include/`，安装后换成安装目录下的 `include/`，避免把本机源码路径写进安装包。

`cmake --install build-greet` 装到 `./install` 后：

```text
install/include/greet/greet.h
install/lib/cmake/greet/greetConfig.cmake
install/lib/cmake/greet/greetConfigVersion.cmake
install/lib/cmake/greet/greetTargets-release.cmake
install/lib/cmake/greet/greetTargets.cmake
install/lib/libgreet.a
```

`greetConfig.cmake` 是手写的，除注释外只有一行 `include("${CMAKE_CURRENT_LIST_DIR}/greetTargets.cmake")`。CMake 生成的 `greetTargets*.cmake` 里，关键的就几行（摘录）：

```cmake
# 连取 4 次所在目录（greet -> cmake -> lib -> install）得到安装前缀，所以整个 install/ 搬走也能用
get_filename_component(_IMPORT_PREFIX "${CMAKE_CURRENT_LIST_FILE}" PATH)
...
add_library(greet::greet STATIC IMPORTED)
set_target_properties(greet::greet PROPERTIES
  INTERFACE_INCLUDE_DIRECTORIES "${_IMPORT_PREFIX}/include"
)
...
set_target_properties(greet::greet PROPERTIES
  IMPORTED_LOCATION_RELEASE "${_IMPORT_PREFIX}/lib/libgreet.a"
  )
```

（第一行的注释是本文加的。）这就是 Config 模式的全部秘密：`find_package(greet CONFIG)` 找到并执行 `greetConfig.cmake`，后者定义出 `greet::greet` 这个 imported target。pybind11、LibTorch 的 Config 文件更长，原理相同。

### 6.3 使用方的 `CMakeLists.txt`

`app/` 用了三个外部依赖，覆盖两种模式：

```cmake
# Module 模式：CMake 自带 FindThreads.cmake，负责判断这个平台要不要 -pthread
find_package(Threads REQUIRED)

# Module 模式 + COMPONENTS：只要解释器，不要求有 Python 头文件和库
find_package(Python 3.10 COMPONENTS Interpreter REQUIRED)

# Config 模式：greet 没有 FindGreet.cmake，只能靠它自己安装的 greetConfig.cmake
set(GREET_MIN_VERSION 1.0 CACHE STRING "minimum greet version")
find_package(greet ${GREET_MIN_VERSION} CONFIG REQUIRED)

add_executable(app main.cpp)
# 链 imported target 即可：include 路径、库文件、-pthread 都由 target 自带
target_link_libraries(app PRIVATE greet::greet Threads::Threads)

# imported target 也能当命令用，CMake 会替换成解释器的绝对路径
add_custom_target(pyinfo
  COMMAND Python::Interpreter -c "import sys; print('built with', sys.version.split()[0])"
  # 不加 VERBATIM 时参数里的引号和空格交给 shell 二次解析，会被拆坏
  VERBATIM)
```

参数含义：

- **版本号**（`3.10`、`1.0`）：最低版本。Config 模式下由 `greetConfigVersion.cmake` 判断兼容；`SameMajorVersion` 表示主版本号相同且不低于请求的版本才算兼容。
- **`REQUIRED`**：找不到就报 `CMake Error` 并停止配置。不写时只给一个 `CMake Warning`，把 `<Pkg>_FOUND` 设为假，配置继续；再加 `QUIET` 连警告也不打。可选依赖用后者配合 `if(<Pkg>_FOUND)`。
- **`COMPONENTS`**：一个包里只要其中几部分。`Python` 的组件有 `Interpreter`（解释器）、`Development.Module`（编译扩展模块用的头文件）、`Development.Embed`（把 Python 嵌进 C++ 程序用的 libpython）等，只要求真正用到的，别的机器缺了没用到的部分也能配置成功。每个找到的组件对应一个 imported target，如 `Python::Interpreter`、`Python::Module`。

### 6.4 Config 模式去哪里找

不给任何提示时配置失败（`run.sh` 第 2 步）：

```text
$ cmake -S app -B build-fail -DPython_EXECUTABLE=<venv>/bin/python
...
-- Found Threads: TRUE
-- Found Python: <venv>/bin/python (found suitable version "3.12.12", minimum required is "3.10") found components: Interpreter
CMake Error at CMakeLists.txt:17 (find_package):
  Could not find a package configuration file provided by "greet" (requested
  version 1.0) with any of the following names:

    greet.cps
    greetConfig.cmake
    greet-config.cmake

  Add the installation prefix of "greet" to CMAKE_PREFIX_PATH or set
  "greet_DIR" to a directory containing one of the above files.  If "greet"
  provides a separate development package or SDK, be sure it has been
  installed.


-- Configuring incomplete, errors occurred!
```

报错已经给出了两种修法。（`.cps` 是 CMake 新支持的 Common Package Specification 格式，和 `Config.cmake` 是同一角色。）

**修法一：`CMAKE_PREFIX_PATH` 给安装前缀**，即安装时的 `CMAKE_INSTALL_PREFIX`（这里是 `./install`），不是 `greetConfig.cmake` 所在目录：

```text
$ cmake -S app -B build-app -DCMAKE_PREFIX_PATH=./install -DPython_EXECUTABLE=<venv>/bin/python
...
-- Found Threads: TRUE
-- Found Python: <venv>/bin/python (found suitable version "3.12.12", minimum required is "3.10") found components: Interpreter
-- Python_EXECUTABLE = <venv>/bin/python
-- greet_DIR = ./install/lib/cmake/greet
-- greet_VERSION = 1.2.0
-- greet::greet include  = ./install/include
-- greet::greet location = ./install/lib/libgreet.a
-- Threads::Threads type = INTERFACE_LIBRARY, link = _thr-NOTFOUND
-- Configuring done (2.4s)
...
$ cmake --build build-app
[ 50%] Building CXX object CMakeFiles/app.dir/main.cpp.o
[100%] Linking CXX executable app
[100%] Built target app
$ ./build-app/app
hello, cmake
$ cmake --build build-app --target pyinfo
built with 3.12.12
Built target pyinfo
```

CMake 在每个前缀下按固定规则拼出候选目录，常用的是这几种（`<name>` 不区分大小写，`*` 表示可以带版本号之类的后缀）：

```text
<prefix>/
<prefix>/(cmake|CMake)/
<prefix>/(lib/<arch>|lib*|share)/cmake/<name>*/      <- ./install/lib/cmake/greet 命中这一条
<prefix>/(lib/<arch>|lib*|share)/<name>*/
<prefix>/(lib/<arch>|lib*|share)/<name>*/(cmake|CMake)/
```

**修法二：`<Pkg>_DIR` 直接给出 `greetConfig.cmake` 所在目录**，跳过搜索：

```text
$ cmake -S app -B build-app2 -Dgreet_DIR=./install/lib/cmake/greet ...
-- greet_DIR = ./install/lib/cmake/greet
-- greet_VERSION = 1.2.0
```

找到之后，CMake 把结果目录写进缓存变量 `greet_DIR`，下次配置直接用，这也是上面能打印 `greet_DIR` 的原因。

前缀的搜索顺序可以用 `cmake ... --debug-find-pkg=greet` 打印出来（本机实际输出，摘录，各类之间的空行省略）：

```text
CMake Debug Log at CMakeLists.txt:17 (find_package):
  ...
  <PackageName>_ROOT CMake variable [CMAKE_FIND_USE_PACKAGE_ROOT_PATH].
    none
  CMAKE_PREFIX_PATH variable [CMAKE_FIND_USE_CMAKE_PATH].
    none
  ...
  Env variable greet_DIR [CMAKE_FIND_USE_CMAKE_ENVIRONMENT_PATH].
    none
  CMAKE_PREFIX_PATH env variable [CMAKE_FIND_USE_CMAKE_ENVIRONMENT_PATH].
    none
  Paths specified by the find_package HINTS option.
    none
  Standard system environment variables
  [CMAKE_FIND_USE_SYSTEM_ENVIRONMENT_PATH].
    /opt/miniconda3
    /opt/miniconda3/condabin
    ...
    /opt/homebrew
    /usr/local
    /usr
    /
  ...
  CMake variables defined in the Platform file
  [CMAKE_FIND_USE_CMAKE_SYSTEM_PATH].
    .../MacOSX.sdk/usr
    <venv>/lib/python3.12/site-packages/cmake/data
    /opt
    /opt/local
    /Library/Frameworks
    ...
  Paths specified by the find_package PATHS option.
    none
```

顺序是：`<Pkg>_ROOT` → `CMAKE_PREFIX_PATH`（CMake 变量）→ 环境变量 `<Pkg>_DIR`、`CMAKE_PREFIX_PATH` → `HINTS` → **`PATH` 里的每一项**（以 `bin` 结尾的取上一级，所以 `/opt/homebrew/bin` 变成前缀 `/opt/homebrew`）→ 用户包注册表 → 平台默认路径 → 系统包注册表 → `PATHS`。`<Pkg>_DIR` 不在这个列表里，因为它不是前缀：缓存里已有有效的 `<Pkg>_DIR` 时，CMake 直接用它，根本不搜索。`PATH` 这一条解释了一个常见现象：激活了 conda 环境（它的 `bin` 在 `PATH` 最前面），装在这个环境里的 CMake 包不设任何变量也能被找到；反过来，`PATH` 里有多个环境时，找到的未必是你想要的那个。

```quiz
单选：库装在 `/opt/mylib`，Config 文件是 `/opt/mylib/lib/cmake/mylib/mylibConfig.cmake`。下面哪种写法能让 `find_package(mylib CONFIG REQUIRED)` 找到它？
- [ ] `-DCMAKE_PREFIX_PATH=/opt/mylib/lib/cmake/mylib`
- [x] `-DCMAKE_PREFIX_PATH=/opt/mylib`
- [ ] `-Dmylib_DIR=/opt/mylib`
- [ ] `-DCMAKE_MODULE_PATH=/opt/mylib/lib/cmake/mylib`
> `CMAKE_PREFIX_PATH` 要的是安装前缀，CMake 会在前缀下自己拼出 `lib/cmake/mylib/` 去找。
> `mylib_DIR` 要的恰好相反，是 Config 文件所在的目录本身，给 `/opt/mylib` 是错的；`CMAKE_MODULE_PATH` 只用于找 `Find<Pkg>.cmake`，和 Config 模式无关。第一项给的是 Config 目录而不是前缀，按上面的拼法拼不出那个文件。
```

### 6.5 imported target 带了什么

上面配置时打印了 imported target 的属性：

- `greet::greet`：`INTERFACE_INCLUDE_DIRECTORIES = ./install/include`，`IMPORTED_LOCATION_RELEASE = ./install/lib/libgreet.a`。链接它时，`app` 自动得到 `-I./install/include`，链接命令里自动加上 `libgreet.a`，和第 4 节链接 `vecmath` 一样。
- `Threads::Threads`：类型是 `INTERFACE_LIBRARY`，`INTERFACE_LINK_LIBRARIES` 没有设置（打印出 `_thr-NOTFOUND`）。配置时的 `Performing Test CMAKE_HAVE_LIBC_PTHREAD - Success` 说明 macOS 的 pthread 函数就在 libc 里，什么都不用加，所以这个 target 是空的；在需要 `-pthread` 的平台上，同一个 target 会带上这个选项。使用方写法不变，平台差异由 `FindThreads.cmake` 处理，这就是用 imported target 而不是手写 `-pthread` 的原因。

imported target 的名字带 `::`，CMake 会把它当 target 检查。把 `greet::greet` 拼错成 `greet::gret` 后配置：

```text
CMake Error at CMakeLists.txt:38 (target_link_libraries):
  Target "app" links to:

    greet::gret

  but the target was not found.  Possible reasons include:

    * There is a typo in the target name.
    * A find_package call is missing for an IMPORTED target.
    * An ALIAS target is missing.
```

而写成不带命名空间的 `greet` 时，CMake 不认识这个 target，就把它当成普通库名（`-lgreet`）处理，配置**成功**，编译时才失败，并且报的是头文件问题：

```text
[ 50%] Building CXX object CMakeFiles/app.dir/main.cpp.o
./main.cpp:4:10: fatal error: 'greet/greet.h' file not found
    4 | #include "greet/greet.h"
      |          ^~~~~~~~~~~~~~~
1 error generated.
```

（这两段是把例子里那一行分别改掉后得到的。）所以导出 target 时加 `NAMESPACE`，使用时总写带 `::` 的名字。

老式的包不给 imported target，而是设置一组变量，如 `${TORCH_INCLUDE_DIRS}`、`${TORCH_LIBRARIES}`，要自己分别交给 `target_include_directories` 和 `target_link_libraries`。两种都会遇到，能用 target 时优先用 target。

```quiz
多选：`target_link_libraries(app PRIVATE greet::greet)` 里的 `greet::greet` 是 `find_package` 定义的 imported target。关于它，哪些说法正确？
- [x] 它不会被当前项目编译，只是挂着已安装库的路径等属性
- [x] `app` 会通过它拿到 `./install/include` 这个 include 路径
- [ ] 把名字拼错时，配置照样成功，到链接时才报 `library not found`
- [ ] 它只在 Config 模式下存在，Module 模式只能给变量
> imported target 描述的是已经存在的库，CMake 不构建它，只把它的 INTERFACE 属性传给链接它的 target。
> 带 `::` 的名字拼错会在配置阶段直接报 `target was not found`；不带 `::` 的名字才会被当成 `-l` 库名、拖到构建时才失败。Module 模式同样可以定义 imported target，本例的 `Threads::Threads`、`Python::Interpreter` 都来自 CMake 自带的 Find 模块。
```

### 6.6 找不到时的报错长什么样

**Config 模式，版本不满足**（`-DGREET_MIN_VERSION=2.0`）：

```text
CMake Error at CMakeLists.txt:17 (find_package):
  Could not find a configuration file for package "greet" that is compatible
  with requested version "2.0".

  The following configuration files were considered but not accepted:

    ./install/lib/cmake/greet/greetConfig.cmake, version: 1.2.0
      The version found is not compatible with the version requested.
```

这种报错说明文件**找到了**，问题在版本：要么装新版，要么检查请求的版本是否写错。

失败之后看一眼缓存：

```text
$ grep '^greet_DIR' build-app2/CMakeCache.txt
greet_DIR:PATH=greet_DIR-NOTFOUND
```

上一次配置成功时记下的 `greet_DIR` 被改写成了 `NOTFOUND`。之后即使把版本改回 1.0，也得重新给 `greet_DIR` 或 `CMAKE_PREFIX_PATH`（或删掉构建目录），否则还是找不到。

**本机根本没装的包**（`-DWANT_TORCH=ON`，执行 `find_package(Torch REQUIRED)`）：

```text
CMake Error at CMakeLists.txt:24 (find_package):
  By not providing "FindTorch.cmake" in CMAKE_MODULE_PATH this project has
  asked CMake to find a package configuration file provided by "Torch", but
  CMake did not find one.

  Could not find a package configuration file provided by "Torch" with any of
  the following names:

    Torch.cps
    torch.cps
    TorchConfig.cmake
    torch-config.cmake

  Add the installation prefix of "Torch" to CMAKE_PREFIX_PATH or set
  "Torch_DIR" to a directory containing one of the above files.  If "Torch"
  provides a separate development package or SDK, be sure it has been
  installed.
```

第一段 `By not providing "FindTorch.cmake"` 就是 6.1 的"先找 Module，找不到再退回 Config"：没写 `CONFIG`，CMake 先找了 `FindTorch.cmake`，失败后才去找 `TorchConfig.cmake`。看到这段不要去找 `FindTorch.cmake`，该做的是告诉 CMake LibTorch 的安装前缀（第 7 节）。

**Module 模式失败**长得不一样。Apple clang 不带 OpenMP 运行时，`find_package(OpenMP REQUIRED COMPONENTS CXX)`：

```text
CMake Error at <venv>/lib/python3.12/site-packages/cmake/data/share/cmake-4.4/Modules/FindPackageHandleStandardArgs.cmake:290 (message):
  Could NOT find OpenMP_CXX (missing: OpenMP_CXX_FLAGS OpenMP_CXX_LIB_NAMES)
Call Stack (most recent call first):
  .../Modules/FindPackageHandleStandardArgs.cmake:654 (_FPHSA_FAILURE_MESSAGE)
  .../Modules/FindOpenMP.cmake:736 (find_package_handle_standard_args)
  CMakeLists.txt:30 (find_package)
```

`Could NOT find X (missing: ...)` 是 Find 模块的统一格式，括号里是它没能确定的变量。修法看对应 Find 模块的文档：通常是设置它认的提示变量（如 `<Pkg>_ROOT`），或者装上缺的东西（这里缺的是 OpenMP 运行时和对应的编译选项）。

**找到了，但不是你想要的那个**。这是最隐蔽的一种，不报错。去掉 `-DPython_EXECUTABLE`：

```text
-- Found Python: /opt/homebrew/Frameworks/Python.framework/Versions/3.14/bin/python3.14 (found suitable version "3.14.8", minimum required is "3.10") found components: Interpreter
```

`FindPython` 在 `PATH` 里找到了 Homebrew 的 3.14，而不是项目 venv 的 3.12。只用解释器跑脚本时问题不大；编译 Python 扩展时就会编出 `cpython-314` 的模块，venv 里的 3.12 import 不了（[[05 Learning/01 CS 基础/AI Infra 前置知识/10 · pybind11：让 Python 调用 C++|pybind11]] 一篇有实测）。所以 `Python_EXECUTABLE` 要显式给，而且要给**绝对路径**：本例最初写成相对路径 `../../.venv/bin/python`，CMake 不按当前 shell 目录解释它，FindPython 没报错，悄悄选了 3.14。

```quiz
单选：配置时看到 `By not providing "FindTorch.cmake" in CMAKE_MODULE_PATH ... CMake did not find one.` 接着是 `Could not find a package configuration file provided by "Torch"`。最合适的处理是？
- [ ] 从网上下载一个 `FindTorch.cmake` 放进 `CMAKE_MODULE_PATH`
- [x] 把 LibTorch 的安装前缀加进 `CMAKE_PREFIX_PATH`（或把 `Torch_DIR` 设成 `TorchConfig.cmake` 所在目录）
- [ ] 把 `find_package(Torch REQUIRED)` 改成 `find_package(Torch)`，错误就没了
> 第一段只是说明 CMake 先尝试了 Module 模式。Torch 走的是 Config 模式，它自己带 `TorchConfig.cmake`，要做的是告诉 CMake 去哪找。
> 自己找来的 Find 模块是在猜路径，不如库自带的 Config 文件可靠；去掉 `REQUIRED` 只是把错误降级成警告，后面链接 Torch 的 target 仍会失败。
```

### 6.7 FetchContent：配置时下载并构建依赖

另一种做法是不依赖本机已装的库，让 CMake 在**配置阶段**下载源码，作为子项目一起构建。下面是写法示意（**本篇未运行**，运行需要联网）：

```cmake
include(FetchContent)
FetchContent_Declare(fmt
  GIT_REPOSITORY https://github.com/fmtlib/fmt.git
  GIT_TAG        11.0.2            # 固定到具体 tag，否则每次配置拿到的版本可能不同
)
FetchContent_MakeAvailable(fmt)    # 下载并 add_subdirectory，之后 fmt::fmt 就是普通 target
target_link_libraries(app PRIVATE fmt::fmt)
```

对比 `find_package`：

| | `find_package` | `FetchContent` |
|---|---|---|
| 依赖从哪来 | 本机已安装 | 配置时下载源码 |
| 依赖是否参与构建 | 否，直接用装好的二进制 | 是，和你的项目一起编译 |
| 适合 | 大型、系统级依赖（CUDA、Python、LibTorch） | 小型库、测试框架（fmt、googletest） |
| 代价 | 每台机器要先装好 | 首次配置慢，要联网，依赖的编译选项会和你的项目混在一起 |

两者可以组合：CMake 3.24 起 `FetchContent_Declare(... FIND_PACKAGE_ARGS)` 会先尝试 `find_package`，本机没有再下载。

## 7. 在 AI Infra 项目里的样子

- **PyTorch** 本体用 CMake 构建。用 LibTorch 写 C++ 程序时，官方示例是 `find_package(Torch REQUIRED)` 再 `target_link_libraries(app "${TORCH_LIBRARIES}")`：Config 模式，读的是 LibTorch 自带的 `TorchConfig.cmake`，结果以变量形式给出（6.5 节说的老式写法）。pip 装的 torch 也带这套文件，`python -c "import torch; print(torch.utils.cmake_prefix_path)"` 打印出的目录就是要加进 `CMAKE_PREFIX_PATH` 的前缀。
- **vLLM** 的 C++ / CUDA 代码在 `csrc/`，由仓库根目录的 `CMakeLists.txt` 描述；`pip install` 时 `setup.py` 调用 CMake 构建出 Python 能 import 的扩展模块。
- 读这类大 `CMakeLists.txt`：先找 `add_library` / `add_executable` 弄清有哪些 target，再顺着 `target_link_libraries` 看依赖，最后才看选项和条件分支。

把 C++ 编译成 Python 能 import 的模块，见 [[05 Learning/01 CS 基础/AI Infra 前置知识/10 · pybind11：让 Python 调用 C++|pybind11：让 Python 调用 C++]]。

## 自测题

> [!question]- `cmake -S . -B build` 和 `cmake --build build` 分别做什么？
> 前者是配置：检测编译器、读取 `CMakeLists.txt`，在 `build/` 里生成 Makefile（或其他生成器的文件）和 `CMakeCache.txt`。后者是构建：调用底层构建工具，真正编译和链接，并且只重编过期的文件。

> [!question]- 怎么判断一个 include 路径或依赖该用 PUBLIC 还是 PRIVATE？
> 看库的公开头文件是否需要它：使用者 include 你的公开头文件时会用到的，用 PUBLIC，让它传递给使用者；只在库自己的 `.cpp` 里用到的，用 PRIVATE，避免实现细节泄露给使用者。

> [!question]- Debug 和 Release 的默认编译选项有什么区别？对代码有什么影响？
> Debug 默认是 `-g`（调试信息、不优化），Release 是 `-O3 -DNDEBUG`。Release 快得多（本例约 5 倍），但定义了 `NDEBUG` 后 `assert` 被编译掉，所以测性能要用 Release，且 `assert` 里不能放有副作用的代码。

> [!question]- `find_package(Foo CONFIG REQUIRED)` 报找不到，`CMAKE_PREFIX_PATH` 和 `Foo_DIR` 应该分别填什么？为什么失败一次后要重新指定？
> `CMAKE_PREFIX_PATH` 填 Foo 的安装前缀（如 `/opt/foo`），CMake 会在前缀下拼出 `lib/cmake/Foo/` 等候选目录；`Foo_DIR` 填 `FooConfig.cmake` 所在的目录本身，跳过搜索。查找失败时 CMake 把缓存里的 `Foo_DIR` 写成 `Foo_DIR-NOTFOUND`，之前记住的路径没了，所以要重新给路径或删掉构建目录。

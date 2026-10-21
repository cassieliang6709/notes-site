cmake_minimum_required(VERSION 3.20)
project(app LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Module 模式：CMake 自带 FindThreads.cmake，负责判断这个平台要不要 -pthread
find_package(Threads REQUIRED)

# Module 模式 + COMPONENTS：只要解释器，不要求有 Python 头文件和库
find_package(Python 3.10 COMPONENTS Interpreter REQUIRED)
message(STATUS "Python_EXECUTABLE = ${Python_EXECUTABLE}")

# Config 模式：greet 没有 FindGreet.cmake，只能靠它自己安装的 greetConfig.cmake
# 最低版本做成缓存变量，方便在命令行演示版本不满足时的报错
set(GREET_MIN_VERSION 1.0 CACHE STRING "minimum greet version")
find_package(greet ${GREET_MIN_VERSION} CONFIG REQUIRED)
message(STATUS "greet_DIR = ${greet_DIR}")
message(STATUS "greet_VERSION = ${greet_VERSION}")

# 演示一个本机没装的包：CMake 没有 FindTorch.cmake，会退回 Config 模式去找 TorchConfig.cmake
option(WANT_TORCH "require LibTorch" OFF)
if(WANT_TORCH)
  find_package(Torch REQUIRED)
endif()

# 演示 Module 模式找不到时的报错：Apple clang 不带 OpenMP 运行时
option(WANT_OPENMP "require OpenMP" OFF)
if(WANT_OPENMP)
  find_package(OpenMP REQUIRED COMPONENTS CXX)
endif()

# imported target 就是一组现成的属性，打印出来看它到底带了什么
get_target_property(_inc greet::greet INTERFACE_INCLUDE_DIRECTORIES)
get_target_property(_loc greet::greet IMPORTED_LOCATION_RELEASE)
get_target_property(_thr_type Threads::Threads TYPE)
get_target_property(_thr Threads::Threads INTERFACE_LINK_LIBRARIES)
message(STATUS "greet::greet include  = ${_inc}")
message(STATUS "greet::greet location = ${_loc}")
message(STATUS "Threads::Threads type = ${_thr_type}, link = ${_thr}")

add_executable(app main.cpp)
# 链 imported target 即可：include 路径、库文件、-pthread 都由 target 自带
target_link_libraries(app PRIVATE greet::greet Threads::Threads)

# imported target 也能当命令用，CMake 会替换成解释器的绝对路径
add_custom_target(pyinfo
  COMMAND Python::Interpreter -c "import sys; print('built with', sys.version.split()[0])"
  # 不加 VERBATIM 时参数里的引号和空格交给 shell 二次解析，会被拆坏
  VERBATIM)

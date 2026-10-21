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
message(STATUS "pybind11_DIR = ${pybind11_DIR}")
message(STATUS "pybind11_VERSION = ${pybind11_VERSION}")

# 复用 10-2 的源码：代码不变，只换构建方式
pybind11_add_module(basics ../10-2-pybind-basics/basics.cpp)

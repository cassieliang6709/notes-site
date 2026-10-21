cmake_minimum_required(VERSION 3.20)
project(vecmath_demo LANGUAGES CXX)

# 写在 target 外面会影响所有 target；这里只是统一语言标准，所以放全局
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 没指定构建类型时默认用 Release，避免不小心拿未优化的二进制测性能
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

add_library(vecmath STATIC src/vecmath.cpp)
# include/ 是对外接口：用 vecmath 的人也需要看到这些头文件 -> PUBLIC
# src/ 里是内部实现细节：只有 vecmath 自己编译时需要 -> PRIVATE
target_include_directories(vecmath
  PUBLIC  ${CMAKE_CURRENT_SOURCE_DIR}/include
  PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)

add_executable(demo app/main.cpp)
# 链接的同时会继承 vecmath 的 PUBLIC 属性（include 路径），所以 demo 不用再手动加 -I
target_link_libraries(demo PRIVATE vecmath)

cmake_minimum_required(VERSION 3.20)
project(greet VERSION 1.2.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_library(greet STATIC src/greet.cpp)
# 构建时用源码里的 include/，安装后用户应该用安装目录里的 include/，
# 两个路径不同，所以用生成器表达式区分，避免把本机源码路径写进安装包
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

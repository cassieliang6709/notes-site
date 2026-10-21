# find_package(greet CONFIG) 最终执行的就是这个文件；它只需定义好 imported target
include("${CMAKE_CURRENT_LIST_DIR}/greetTargets.cmake")

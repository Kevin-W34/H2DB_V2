cmake_minimum_required(VERSION 3.22)
project(GPULibrary LANGUAGES CUDA)

find_package(CUDA REQUIRED)

set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

set(CMAKE_CUDA_FLAGS_RELEASE "${CMAKE_CUDA_FLAGS_RELEASE} -O3 -lpthread")

set(CMAKE_CUDA_FLAGS_DEBUG "${CMAKE_CUDA_FLAGS_DEBUG} -O0 -g -G")

# 设置CUDA架构
#set(CMAKE_CUDA_ARCHITECTURES 60)
#set(CMAKE_CUDA_ARCHITECTURES 61)
#set(CMAKE_CUDA_ARCHITECTURES 86)
#set(CMAKE_CUDA_ARCHITECTURES 89)
set(CMAKE_CUDA_ARCHITECTURES 120)

# --- [新增] 打印当前选择的 CUDA 架构 ---
# message(STATUS ...) 会在终端输出类似 "-- 当前选定的 CUDA 架构: 60 61" 的信息
if(CMAKE_CUDA_ARCHITECTURES)
    message(STATUS "------------------------------------------------")
    message(STATUS "【配置信息】当前选定的 CUDA 架构: ${CMAKE_CUDA_ARCHITECTURES}")
    message(STATUS "------------------------------------------------")
else()
    message(WARNING "未显式设置 CMAKE_CUDA_ARCHITECTURES，将使用编译器默认值")
endif()

# cuda源文件
file(GLOB CUDA_SOURCES
        src/*.cu
)

# 创建CUDA库
add_library(GPULibrary SHARED ${CUDA_SOURCES})

# 为这个目标启用分离编译
set_target_properties(GPULibrary PROPERTIES CUDA_SEPARABLE_COMPILATION ON)

target_include_directories(GPULibrary PUBLIC
        include
        ../data)
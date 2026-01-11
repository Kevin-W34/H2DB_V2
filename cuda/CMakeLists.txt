cmake_minimum_required(VERSION 3.22)
project(GPULibrary LANGUAGES CUDA)

find_package(CUDA REQUIRED)

set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

set(CMAKE_CUDA_FLAGS_RELEASE "${CMAKE_CUDA_FLAGS_RELEASE} -O3 -lpthread")

set(CMAKE_CUDA_FLAGS_DEBUG "${CMAKE_CUDA_FLAGS_DEBUG} -O0 -g -G")

# 设置CUDA架构
#set(CMAKE_CUDA_ARCHITECTURES 60 61)
set(CMAKE_CUDA_ARCHITECTURES 86 89)
#set(CMAKE_CUDA_ARCHITECTURES 100)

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
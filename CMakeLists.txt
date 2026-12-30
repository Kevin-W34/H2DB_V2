cmake_minimum_required(VERSION 3.22)
project(H2DB_V2)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(CMAKE_POSITION_INDEPENDENT_CODE ON)

set(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE} -O3 -lpthread")

set(CMAKE_CXX_FLAGS_DEBUG "${CMAKE_CXX_FLAGS_DEBUG} -O0 -lpthread")

find_package(TBB REQUIRED)

# These definitions must agree across the host and CUDA class layouts.
option(H2DB_ENABLE_LATENCY_STATS "Enable latency statistics" ON)
option(H2DB_SUBSTREAM_ENABLE_EVENT_STATS "Enable SUBStream event statistics" ON)
option(H2DB_SUBSTREAM_ENABLE_SERIALIZATION "Serialize CPU assist" ON)

add_library(h2db_experiment_options INTERFACE)
foreach(flag IN ITEMS
        H2DB_ENABLE_LATENCY_STATS
        H2DB_SUBSTREAM_ENABLE_EVENT_STATS
        H2DB_SUBSTREAM_ENABLE_SERIALIZATION)
    target_compile_definitions(h2db_experiment_options INTERFACE
            "${flag}=$<BOOL:${${flag}}>")
endforeach()

add_subdirectory(cuda)

# c++源文件
file(GLOB SOURCES
        src/benchmarks/*.cpp
        src/cc/*.cpp
        src/storage/*.cpp
        src/system/*.cpp
        src/utils/*.cpp
        src/tests/*.cpp
)

# 创建c++可执行文件
add_executable(H2DB main.cpp ${SOURCES})

target_link_libraries(H2DB PRIVATE TBB::tbb h2db_experiment_options)

target_link_libraries(H2DB PRIVATE GPULibrary)

target_include_directories(H2DB PUBLIC
        include/benchmarks
        include/cc
        include/storage
        include/system
        include/utils
        include/tests
        include/interface
        data)

# Explicit, untimed correctness replay against the same CPU and GPU executors.
file(GLOB CHECK_CC_SOURCES src/cc/*.cpp)
add_executable(ycsb_check EXCLUDE_FROM_ALL validation/ycsb_check.cpp
        src/system/worker.cpp src/system/workload.cpp src/utils/print.cpp ${CHECK_CC_SOURCES})
target_include_directories(ycsb_check PRIVATE $<TARGET_PROPERTY:H2DB,INCLUDE_DIRECTORIES>)
target_link_libraries(ycsb_check PRIVATE TBB::tbb h2db_experiment_options GPULibrary)

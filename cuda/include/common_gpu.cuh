#pragma once

#ifndef COMMON_GPU_CUH
#define COMMON_GPU_CUH

#include <string>

// 辅助函数，用于检查 CUDA 错误
#define CUDA_CHECK(call)	\
do { \
		cudaError_t err = call; \
		if (err != cudaSuccess) { \
			fprintf(stderr, "CUDA Error: %s at %s:%d\n", \
			cudaGetErrorString(err), __FILE__, __LINE__); \
			exit(EXIT_FAILURE); \
		} \
} while (0)

void PrintGpuMemoryUsage();

#endif //COMMON_GPU_CUH

#include "test_gpu.cuh"
#include "common_gpu.cuh"
#include <cub/cub.cuh> // CUB 头文件
#include <cuda_runtime.h>
#include <iostream>


extern "C" int run_cub_sum_test() {
	int *d_in = nullptr; // 设备输入数组
	int *d_out = nullptr; // 设备输出结果
	void *d_temp_storage = nullptr; // CUB 临时存储
	size_t temp_storage_bytes = 0; // CUB 临时存储大小

	const int num_elements = 1024;
	// const int initial_value = 1;
	std::vector initial_value(num_elements, 1);
	int host_result = 0;

	// 1. 分配设备内存
	CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&d_in), sizeof(int) * num_elements));
	CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&d_out), sizeof(int)));

	// 2. 初始化设备输入数组 (所有元素为 initial_value)
	CUDA_CHECK(cudaMemcpy(d_in, initial_value.data(), sizeof(int) * num_elements,cudaMemcpyHostToDevice));

	// 3. 确定 CUB DeviceReduce::Sum 所需的临时存储大小
	CUDA_CHECK(cub::DeviceReduce::Sum(d_temp_storage, temp_storage_bytes, d_in, d_out, num_elements));

	// 4. 分配 CUB 临时存储
	CUDA_CHECK(cudaMalloc(&d_temp_storage, temp_storage_bytes));

	// 5. 执行 CUB DeviceReduce::Sum
	CUDA_CHECK(cub::DeviceReduce::Sum(d_temp_storage, temp_storage_bytes, d_in, d_out, num_elements));

	// 6. 将结果从设备复制回主机
	CUDA_CHECK(cudaMemcpy(&host_result, d_out, sizeof(int), cudaMemcpyDeviceToHost));

	// 7. 释放设备内存
	CUDA_CHECK(cudaFree(d_in));
	CUDA_CHECK(cudaFree(d_out));
	CUDA_CHECK(cudaFree(d_temp_storage));

	// 8. 返回结果
	return host_result;
}

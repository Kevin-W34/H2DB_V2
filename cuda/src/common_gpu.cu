#include "common_gpu.cuh"

#include <iomanip>
#include <iostream>

void PrintGpuMemoryUsage() {
	size_t free_byte;
	size_t total_byte;

	// 获取显存信息
	cudaError_t cuda_status = cudaMemGetInfo(&free_byte, &total_byte);
	if (cudaSuccess != cuda_status) {
		std::cerr << "Error: cudaMemGetInfo fails, "
				<< cudaGetErrorString(cuda_status) << std::endl;
		return;
	}

	// 转换为 MB
	double to_mb = 1024.0 * 1024.0;
	double free_mb = (double) free_byte / to_mb;
	double total_mb = (double) total_byte / to_mb;
	double used_mb = total_mb - free_mb;
	std::cout << "  [Common GPU] Mem "
			<< "Used: " << std::fixed << std::setprecision(2) << used_mb << " MB"
			<< " / "
			<< "Total: " << total_mb << " MB"
			<< " (" << std::setprecision(1) << (used_mb / total_mb * 100.0) << "%)"
			<< std::endl;
}

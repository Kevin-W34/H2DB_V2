#pragma once

#include <cuda_runtime.h>
#include <algorithm>
#include <vector>
#include <stdexcept>
#include "common_gpu.cuh"
#include "ycsb_query.h"

// One slot per logical request. Separate buffers allow independent CPU / GPU
// segments to write results without sharing cache lines or racing the DMA.
class YCSBOutput {
public:
	YCSBOutput() = default;
	YCSBOutput(const YCSBOutput &) = delete;
	YCSBOutput &operator=(const YCSBOutput &) = delete;
	~YCSBOutput() {
		if (device_) CUDA_CHECK(cudaFree(device_));
		if (host_) CUDA_CHECK(cudaFreeHost(host_));
	}

	void allocate(size_t transactions, bool cpu_assist = false) {
		count_ = transactions * YCSB_REQ_PER_TXN;
		CUDA_CHECK(cudaMalloc(&device_, count_ * sizeof(YCSBSlot)));
		CUDA_CHECK(cudaMallocHost(&host_, count_ * sizeof(YCSBSlot)));
		if (cpu_assist) cpu_.resize(count_);
	}

	void begin(cudaStream_t stream) {
		CUDA_CHECK(cudaMemsetAsync(device_, 0, count_ * sizeof(YCSBSlot), stream));
		std::fill(cpu_.begin(), cpu_.end(), YCSBSlot{});
	}

	YCSBSlot *device() { return device_; }
	YCSBSlot *cpu() { return cpu_.data(); }
	const YCSBSlot *data() const { return host_; }

	void download(cudaStream_t stream) {
		CUDA_CHECK(cudaMemcpyAsync(host_, device_, count_ * sizeof(YCSBSlot),
		                           cudaMemcpyDeviceToHost, stream));
	}

	// Called after the download stream and the CPU path have completed.
	void merge_cpu() {
		for (size_t i = 0; i < cpu_.size(); ++i) {
			if (cpu_[i].state == YCSBState::Missing) continue;
			if (host_[i].state != YCSBState::Missing)
				throw std::logic_error("YCSB request executed by both devices");
			host_[i] = cpu_[i];
		}
	}

private:
	size_t count_{0};
	YCSBSlot *device_{nullptr};
	YCSBSlot *host_{nullptr};
	std::vector<YCSBSlot> cpu_;
};

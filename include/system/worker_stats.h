#pragma once

#ifndef WORKER_STATS_H
#define WORKER_STATS_H

#include <algorithm>
#include <cstdint>
#include <chrono>
#include <iostream>
#include <vector>

struct WorkerStats {
	uint64_t commits{0}; // 成功提交的事务数
	uint64_t aborts{0}; // 中止的事务数
	uint64_t total_latency{0}; // 总延迟 (us)

	// 细粒度统计 (可选，根据宏定义开启以减少开销)
	uint64_t index_time{0}; // 索引访问时间
	uint64_t commit_time{0}; // 提交阶段时间
	uint64_t wait_time{0}; // 等待锁/资源时间

	uint64_t gen_time{0}; // 生成事务时间
	uint64_t exec_time{0}; // 执行事务时间

	std::vector<double> latencies;
	std::vector<double> batch_latencies;

	void sort_latencies() {
		std::sort(batch_latencies.begin(), batch_latencies.end());
	}

	void print_latencies() const {
		if (batch_latencies.empty()) {
			std::cout << "No latency data available." << std::endl;
			return;
		}

		size_t n = batch_latencies.size();
		double p50 = batch_latencies[static_cast<size_t>(n * 0.50)];
		double p90 = batch_latencies[static_cast<size_t>(n * 0.90)];
		double p99 = batch_latencies[static_cast<size_t>(n * 0.99)];

		std::cout << "    Latency (us) -> P50: " << p50
				<< ", P90: " << p90
				<< ", P99: " << p99
				<< ", Max: " << batch_latencies.back() << std::endl;
	}
};
#endif //WORKER_STATS_H

#pragma once

#ifndef WORKLOAD_CONFIG_H
#define WORKLOAD_CONFIG_H

#include <cstdint>
#include <iomanip>
#include <iostream>
#include <string>
#include "basic_config.h"

struct alignas(16) WorkloadStats {
};

struct alignas(16) WorkloadConfig {
	size_t selected_cc;
	size_t num_threads;
	size_t num_transactions;
	size_t duration_seconds;
	size_t batch_size; // GPU 执行时的 Batch 大小
	size_t benchmark;
	float txn_rate; // neworder rate in TPCC
	size_t scale_factor; // warehouse_size for tpcc
	int gpu_device_id[MAX_GPU_SIZE];
	int gpu_device_cnt;
	bool use_gpu;
	bool tpcc_full{false}; // Full NewOrder / Payment path, selected before database setup.
	float read_ratio;
	float txn_dist;
	uint32_t ycsb_seed; // zero keeps random seeding
	WorkloadStats stats;
};

inline void print_config(const WorkloadConfig &config) {
	std::cout << "=========================================================" << std::endl;
	std::cout << "                Workload Configuration                   " << std::endl;
	std::cout << "=========================================================" << std::endl;

	// 使用 setw 对齐输出，使日志更易读
	const int width = 25;
	std::cout << std::left << std::setw(width) << "Concurrency Control:" << config.selected_cc << std::endl;
	if (config.benchmark == TPCC) {
		std::cout << std::left << std::setw(width) << "Scale Factor:" << config.scale_factor << " (Warehouses)" <<
				std::endl;
	} else if (config.benchmark == YCSB) {
		std::cout << std::left << std::setw(width) << "Scale Factor:" << config.scale_factor << " (SF)" <<
				std::endl;
	}
	std::cout << std::left << std::setw(width) << "Benchmark:" << config.benchmark << std::endl;
	std::cout << std::left << std::setw(width) << "Worker Threads:" << config.num_threads << std::endl;

	// 区分是按事务数量跑还是按时间跑
	if (config.duration_seconds > 0) {
		std::cout << std::left << std::setw(width) << "Duration:" << config.duration_seconds << " seconds" << std::endl;
	} else {
		std::cout << std::left << std::setw(width) << "Target Transactions:" << config.num_transactions << std::endl;
	}

	if (config.benchmark == TPCC) {
		std::cout << std::left << std::setw(width) << "TPC-C Mode:"
		          << (config.tpcc_full ? "full" : "simplified") << " (NewOrder + Payment)" << std::endl;
		std::cout << std::left << std::setw(width) << "Transaction Rate:" << config.txn_rate * 100.0
				<< "% (NewOrder)" << std::endl;
	} else {
		std::cout << "Zipf parameter: " << config.txn_dist << std::endl;
		std::cout << "Read Ratio: " << config.read_ratio * 100.0 << "%" << std::endl;
		std::cout << "YCSB seed: " << config.ycsb_seed << std::endl;
	}

	std::cout << std::left << std::setw(width) << "Execution Mode:" << (config.use_gpu ? "GPU / Hybrid" : "CPU Only") <<
			std::endl;

	if (config.use_gpu) {
		std::cout << std::left << std::setw(width) << "GPU Batch Size:" << config.batch_size << std::endl;
		if (config.gpu_device_cnt > 0) {
			std::cout << std::left << std::setw(width) << "GPU Device:" << config.gpu_device_id[0] << std::endl;
		}
		std::cout << std::left << std::setw(width) << "GPU Device Count:" << config.gpu_device_cnt << std::endl;
		std::cout << std::left << std::setw(width) << "GPU Device IDs:";
		for (int i = 0; i < config.gpu_device_cnt; ++i) {
			std::cout << config.gpu_device_id[i] << (i == config.gpu_device_cnt - 1 ? "" : ", ");
		}
		std::cout << std::endl;
	}
	std::cout << "=========================================================" << std::endl;
}


#endif //WORKLOAD_CONFIG_H

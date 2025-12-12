#pragma once

#ifndef TEST_TPCC_H
#define TEST_TPCC_H
#include "print.h"
#include "tpcc_database.h"
#include "tpcc_workload.h"
#include "../../data/workload_config.h"

struct WorkloadConfig;

template<typename HeaderPolicy>
void run_cpu_tpcc(const WorkloadConfig& config) {
	PrintSeparator();
	std::cout << "[Main] Creating Database..." << std::endl;
	auto db = std::make_unique<TPCCDatabase<HeaderPolicy>>(config);
	std::cout << "[Main] Creating Workload..." << std::endl;
	TPCCCPUWorkload<HeaderPolicy> workload(config, db.get());
	try {
		workload.run();
		std::cout << "[Main] Benchmark Finished." << std::endl;
	} catch (const std::exception &e) {
		std::cerr << "[Main] Fatal Error during workload execution: " << e.what() << std::endl;
	}
	PrintSeparator();
}

template<typename HeaderPolicy>
void run_gpu_tpcc(const WorkloadConfig& config) {
	PrintSeparator();
	std::cout << "[Main] Creating Database..." << std::endl;
	auto db = std::make_unique<TPCCDatabase<HeaderPolicy>>(config);
	std::cout << "[Main] Creating Workload..." << std::endl;
	TPCCGPUWorkload<HeaderPolicy> workload(config, db.get());
	try {
		workload.run();
		std::cout << "[Main] Benchmark Finished." << std::endl;
	} catch (const std::exception &e) {
		std::cerr << "[Main] Fatal Error during workload execution: " << e.what() << std::endl;
	}
	PrintSeparator();
}

void test_tpcc(const WorkloadConfig& config);

#endif //TEST_TPCC_H

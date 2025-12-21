#pragma once

#ifndef TEST_YCSB_H
#define TEST_YCSB_H

#include "print.h"
#include "ycsb_database.h"
#include "ycsb_workload.h"
#include "../../data/workload_config.h"

struct WorkloadConfig;

template<typename HeaderPolicy>
void run_cpu_ycsb(const WorkloadConfig &config) {
	PrintSeparator();
	std::cout << "[Main] Creating Database..." << std::endl;
	auto db = std::make_unique<YCSBDatabase<HeaderPolicy> >(config);
	std::cout << "[Main] Creating Workload..." << std::endl;
	YCSBCPUWorkload<HeaderPolicy> workload(config, db.get());
	try {
		workload.run();
		std::cout << "[Main] Benchmark Finished." << std::endl;
	} catch (const std::exception &e) {
		std::cerr << "[Main] Fatal Error during workload execution: " << e.what() << std::endl;
	}
	PrintSeparator();
}

template<typename HeaderPolicy>
void run_gpu_ycsb(const WorkloadConfig &config) {
	PrintSeparator();
	std::cout << "[Main] Creating Database..." << std::endl;
	auto db = std::make_unique<YCSBDatabase<HeaderPolicy> >(config);
	std::cout << "[Main] Creating Workload..." << std::endl;
	YCSBGPUWorkload<HeaderPolicy> workload(config, db.get());
	try {
		workload.run();
		std::cout << "[Main] Benchmark Finished." << std::endl;
	} catch (const std::exception &e) {
		std::cerr << "[Main] Fatal Error during workload execution: " << e.what() << std::endl;
	}
	PrintSeparator();
}

void test_ycsb(const WorkloadConfig &config);

#endif //TEST_YCSB_H

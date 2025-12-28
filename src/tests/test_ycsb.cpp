#include "test_ycsb.h"

#include "../../data/cc_config.h"
#include "cc_headers.h"
#include "print.h"
#include "ycsb_database.h"
#include "ycsb_workload.h"
#include "../../data/workload_config.h"

void test_ycsb(const WorkloadConfig &config) {
	if (config.benchmark == YCSB) {
		PrintSeparator();
		std::cout << "YCSB Benchmark System Test" << std::endl;
		PrintSeparator();

		print_config(config);

		if (!config.use_gpu) {
			if (config.selected_cc == SILO) {
				run_cpu_ycsb<SILOHeader>(config);
				std::cout << "CC Mode is SILO" << std::endl;
			} else if (config.selected_cc == ARIA) {
				run_cpu_ycsb<ARIAHeader>(config);
				std::cout << "CC Mode is ARIA" << std::endl;
			} else if (config.selected_cc == BAMBOO) {
				run_cpu_ycsb<BambooHeader>(config);
				std::cout << "CC Mode is BAMBOO" << std::endl;
			} else if (config.selected_cc == TICTOC) {
				run_cpu_ycsb<TICTOCHeader>(config);
				std::cout << "CC Mode is TICTOC" << std::endl;
			} else if (config.selected_cc == WAIT_DIE) {
				std::cout << "WAIT_DIE not supported yet" << std::endl;
			} else if (config.selected_cc == NO_WAIT) {
				run_cpu_ycsb<NOWAITHeader>(config);
				std::cout << "CC Mode is NO_WAIT" << std::endl;
			} else if (config.selected_cc == WOUND_WAIT) {
				std::cout << "WOUND_WAIT not supported yet" << std::endl;
			} else {
				std::cerr << "Unknown CPU CC Mode!" << std::endl;
			}
		} else {
			if (config.selected_cc == LTPG) {
				run_gpu_ycsb<LTPGHeader>(config);
				std::cout << "CC Mode is LTPG" << std::endl;
			} else if (config.selected_cc == GACCO) {
				run_gpu_ycsb<GACCOHeader>(config);
				std::cout << "CC Mode is GACCO" << std::endl;
			} else if (config.selected_cc == SUB) {
				run_gpu_ycsb<SUBHeader>(config);
				std::cout << "CC Mode is SUB" << std::endl;
			} else if (config.selected_cc == SUBSTREAM) {
				run_gpu_ycsb<SUBStreamHeader>(config);
				std::cout << "CC Mode is SUBStream" << std::endl;
			} else if (config.selected_cc == EPIC) {
				run_gpu_ycsb<EPICHeader>(config);
				std::cout << "CC Mode is EPIC" << std::endl;
			} else if (config.selected_cc == THEO) {
				run_gpu_ycsb<THEOHeader>(config);
				std::cout << "CC Mode is THEO" << std::endl;
			} else {
				std::cerr << "Unknown GPU CC Mode!" << std::endl;
			}
		}
	}
}

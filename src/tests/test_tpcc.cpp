#include "test_tpcc.h"

#include "../../data/cc_config.h"
#include "cc_headers.h"
#include "cc_ltpg.h"
#include "print.h"
#include "tpcc_database.h"
#include "tpcc_workload.h"
#include "../../data/workload_config.h"

void test_tpcc(const WorkloadConfig &config) {
	if (config.benchmark == TPCC) {
		PrintSeparator();
		std::cout << "TPC-C Benchmark System Test" << std::endl;
		PrintSeparator();

		print_config(config);

		if (!config.use_gpu) {
			if (config.selected_cc == SILO) {
				run_cpu_tpcc<SILOHeader>(config);
				std::cout << "CC Mode is SILO" << std::endl;
			} else if (config.selected_cc == ARIA) {
				run_cpu_tpcc<ARIAHeader>(config);
				std::cout << "CC Mode is ARIA" << std::endl;
			} else if (config.selected_cc == BAMBOO) {
				run_cpu_tpcc<BambooHeader>(config);
				std::cout << "CC Mode is BAMBOO" << std::endl;
			} else if (config.selected_cc == TICTOC) {
				run_cpu_tpcc<TICTOCHeader>(config);
				std::cout << "CC Mode is TICTOC" << std::endl;
			} else if (config.selected_cc == WAIT_DIE) {
				std::cout << "WAIT_DIE not supported yet" << std::endl;
			} else if (config.selected_cc == NO_WAIT) {
				run_cpu_tpcc<NOWAITHeader>(config);
				std::cout << "CC Mode is NO_WAIT" << std::endl;
			} else if (config.selected_cc == WOUND_WAIT) {
				std::cout << "WOUND_WAIT not supported yet" << std::endl;
			} else {
				std::cerr << "Unknown CPU CC Mode!" << std::endl;
			}
		} else {
			if (config.selected_cc == LTPG) {
				run_gpu_tpcc<LTPGHeader>(config);
				std::cout << "CC Mode is LTPG" << std::endl;
			} else if (config.selected_cc == GACCO) {
				run_gpu_tpcc<GACCOHeader>(config);
				std::cout << "CC Mode is GACCO" << std::endl;
			} else if (config.selected_cc == SUB) {
				run_gpu_tpcc<SUBHeader>(config);
				std::cout << "CC Mode is SUB" << std::endl;
			} else if (config.selected_cc == SUBSTREAM) {
				run_gpu_tpcc<SUBStreamHeader>(config);
				std::cout << "CC Mode is SUBStream" << std::endl;
			} else if (config.selected_cc == EPIC) {
				run_gpu_tpcc<EPICHeader>(config);
				std::cout << "CC Mode is EPIC" << std::endl;
			} else if (config.selected_cc == THEO) {
				run_gpu_tpcc<THEOHeader>(config);
				std::cout << "CC Mode is THEO" << std::endl;
			} else {
				std::cerr << "Unknown GPU CC Mode!" << std::endl;
			}
		}
	}
}

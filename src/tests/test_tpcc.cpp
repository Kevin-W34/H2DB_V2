#include "test_tpcc.h"

#include "cc_config.h"
#include "cc_headers.h"
#include "print.h"
#include "tpcc_database.h"
#include "tpcc_workload.h"
#include "workload_config.h"
#include <stdexcept>

namespace {
template<bool FullTPCC, class HeaderPolicy, template<class, bool> class WorkloadType>
void run_tpcc(const WorkloadConfig &config, const char *name) {
	if constexpr (FullTPCC) {
		// Reserved for full NewOrder / Payment. Never benchmark an empty implementation.
		throw std::logic_error("--tpcc-full 1: full NewOrder and Payment are not implemented yet. "
		                       "Use --tpcc-full 0 for the simplified workload.");
	} else {
		PrintSeparator();
		std::cout << "[Main] Creating Database..." << std::endl;
		auto db = std::make_unique<TPCCDatabase<HeaderPolicy, FullTPCC>>(config);
		std::cout << "[Main] Creating Workload..." << std::endl;
		WorkloadType<HeaderPolicy, FullTPCC> workload(config, db.get());
		workload.run();
		std::cout << "[Main] Benchmark Finished." << std::endl;
		PrintSeparator();
		std::cout << "CC Mode is " << name << std::endl;
	}
}

template<bool FullTPCC>
void dispatch_tpcc(const WorkloadConfig &config) {
	if (!config.use_gpu) {
		switch (config.selected_cc) {
			case SILO: return run_tpcc<FullTPCC, SILOHeader, TPCCCPUWorkload>(config, "SILO");
			case ARIA: return run_tpcc<FullTPCC, ARIAHeader, TPCCCPUWorkload>(config, "ARIA");
			case BAMBOO: return run_tpcc<FullTPCC, BambooHeader, TPCCCPUWorkload>(config, "BAMBOO");
			case TICTOC: return run_tpcc<FullTPCC, TICTOCHeader, TPCCCPUWorkload>(config, "TICTOC");
			case NO_WAIT: return run_tpcc<FullTPCC, NOWAITHeader, TPCCCPUWorkload>(config, "NO_WAIT");
			case WAIT_DIE: throw std::invalid_argument("WAIT_DIE not supported yet");
			case WOUND_WAIT: throw std::invalid_argument("WOUND_WAIT not supported yet");
			default: throw std::invalid_argument("Unknown CPU CC Mode!");
		}
	} else {
		switch (config.selected_cc) {
			case LTPG: return run_tpcc<FullTPCC, LTPGHeader, TPCCGPUWorkload>(config, "LTPG");
			case GACCO: return run_tpcc<FullTPCC, GACCOHeader, TPCCGPUWorkload>(config, "GACCO");
			case SUB: return run_tpcc<FullTPCC, SUBHeader, TPCCGPUWorkload>(config, "SUB");
			case SUBSTREAM: return run_tpcc<FullTPCC, SUBStreamHeader, TPCCGPUWorkload>(config, "SUBStream");
			case EPIC: return run_tpcc<FullTPCC, EPICHeader, TPCCGPUWorkload>(config, "EPIC");
			case THEO: return run_tpcc<FullTPCC, THEOHeader, TPCCGPUWorkload>(config, "THEO");
			default: throw std::invalid_argument("Unknown GPU CC Mode!");
		}
	}
}
} // namespace

void test_tpcc(const WorkloadConfig &config) {
	if (config.benchmark != TPCC) return;
	PrintSeparator();
	std::cout << "TPC-C Benchmark System Test" << std::endl;
	PrintSeparator();
	print_config(config);

	// The only runtime mode choice. Workers and CUDA launches use the selected type.
	if (config.tpcc_full) dispatch_tpcc<true>(config);
	else dispatch_tpcc<false>(config);
}

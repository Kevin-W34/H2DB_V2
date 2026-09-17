#include "gpu_interface.cuh"

#include <cstdlib>
#include <iostream>

#include "cc_config.h"
#include "common_gpu.cuh"
#include "EPICHandle.cuh"
#include "GPUDatabase.cuh"
#include "LTPGHandle.cuh"
#include "GACCOHandle.cuh"
#include "SUBHandle.cuh"
#include "SUBStreamHandle.cuh"
#include "THEOHandle.cuh"

namespace {
int get_configured_gpu_device_id(const WorkloadConfig &config) {
	if (config.gpu_device_cnt <= 0) {
		return 0;
	}
	return config.gpu_device_id[0];
}

void set_cuda_device(const WorkloadConfig &config) {
	if (!config.use_gpu) {
		return;
	}

	const int device_id = get_configured_gpu_device_id(config);
	int device_count = 0;
	CUDA_CHECK(cudaGetDeviceCount(&device_count));
	if (device_id < 0 || device_id >= device_count) {
		std::cerr << "[GPU] Invalid CUDA device id " << device_id
		          << ", available device count: " << device_count << std::endl;
		std::exit(EXIT_FAILURE);
	}
	CUDA_CHECK(cudaSetDevice(device_id));
}
}

extern "C" {
void init_gpu_db(const WorkloadConfig &config, void *&gpu_db_handle) {
	set_cuda_device(config);
	PrintGpuMemoryUsage();
	if (config.benchmark == TPCC) {
		gpu_db_handle = new TPCCGPUDatabase(config);
	} else if (config.benchmark == YCSB) {
		gpu_db_handle = new YCSBGPUDatabase(config);
	} else {
		std::cout << "Invalid Benchmark" << std::endl;
	}
}

void clear_gpu_db(const WorkloadConfig &config, void *gpu_db_handle) {
	set_cuda_device(config);
	if (config.benchmark == TPCC) {
		delete static_cast<TPCCGPUDatabase *>(gpu_db_handle);
	} else if (config.benchmark == YCSB) {
		delete static_cast<YCSBGPUDatabase *>(gpu_db_handle);
	} else {
		std::cout << "Invalid Benchmark" << std::endl;
	}
}

void import_tpcc_db(const WorkloadConfig &config, void *export_data,
                    TPCC_SCHEMA type, void *gpu_db_handle) {
	set_cuda_device(config);
	static_cast<TPCCGPUDatabase *>(gpu_db_handle)->import(export_data, type);
}

void import_ycsb_db(const WorkloadConfig &config, void *export_data,
                    void *gpu_db_handle) {
	set_cuda_device(config);
	static_cast<YCSBGPUDatabase *>(gpu_db_handle)->import(export_data);
}

void init_clast_index(const WorkloadConfig &config, void *gpu_handle) {
	set_cuda_device(config);
	if (config.benchmark == TPCC) {
		static_cast<TPCCGPUDatabase *>(gpu_handle)->init_clast_index();
	} else if (config.benchmark == YCSB) {
		std::cout << "This is the unique task of TPCC" << std::endl;
	} else {
		std::cout << "Invalid Benchmark" << std::endl;
	}
}

void init_gpu(const WorkloadConfig &config, void *&gpu_handle) {
	if (config.use_gpu) {
		set_cuda_device(config);
		if (config.selected_cc == LTPG) {
			gpu_handle = new LTPGHandle(config);
		} else if (config.selected_cc == GACCO) {
			gpu_handle = new GACCOHandle(config);
		} else if (config.selected_cc == SUB) {
			gpu_handle = new SUBHandle(config);
		} else if (config.selected_cc == SUBSTREAM) {
			gpu_handle = new SUBStreamHandle(config);
		} else if (config.selected_cc == EPIC) {
			gpu_handle = new EPICHandle(config);
		} else if (config.selected_cc == THEO) {
			gpu_handle = new THEOHandle(config);
		} else {
			std::cout << "Invalid CC" << std::endl;
		}
	}
}

void clear_gpu(const WorkloadConfig &config, void *gpu_handle) {
	if (config.use_gpu) {
		set_cuda_device(config);
		if (config.selected_cc == LTPG) {
			delete static_cast<LTPGHandle *>(gpu_handle);
		} else if (config.selected_cc == GACCO) {
			delete static_cast<GACCOHandle *>(gpu_handle);
		} else if (config.selected_cc == SUB) {
			delete static_cast<SUBHandle *>(gpu_handle);
		} else if (config.selected_cc == SUBSTREAM) {
			delete static_cast<SUBStreamHandle *>(gpu_handle);
		} else if (config.selected_cc == EPIC) {
			delete static_cast<EPICHandle *>(gpu_handle);
		} else if (config.selected_cc == THEO) {
			delete static_cast<THEOHandle *>(gpu_handle);
		} else {
			std::cout << "Invalid CC" << std::endl;
		}
	}
}

void print_gpu_stats(const WorkloadConfig &config, void *gpu_handle) {
	if (config.use_gpu) {
		set_cuda_device(config);
		if (config.selected_cc == LTPG) {
			static_cast<LTPGHandle *>(gpu_handle)->print_stats();
		} else if (config.selected_cc == GACCO) {
			static_cast<GACCOHandle *>(gpu_handle)->print_stats();
		} else if (config.selected_cc == SUB) {
			static_cast<SUBHandle *>(gpu_handle)->print_stats();
		} else if (config.selected_cc == SUBSTREAM) {
			static_cast<SUBStreamHandle *>(gpu_handle)->print_stats();
		} else if (config.selected_cc == EPIC) {
			static_cast<EPICHandle *>(gpu_handle)->print_stats();
		} else if (config.selected_cc == THEO) {
			static_cast<THEOHandle *>(gpu_handle)->print_stats();
		} else {
			std::cout << "Invalid CC" << std::endl;
		}
	}
}

void import_tpcc_queries(const WorkloadConfig &config, void *export_queries,
                         TPCC_OP type, void *gpu_handle) {
	if (config.use_gpu) {
		set_cuda_device(config);
		if (config.selected_cc == LTPG) {
			static_cast<LTPGHandle *>(gpu_handle)->import_tpcc(export_queries, type);
		} else if (config.selected_cc == GACCO) {
			static_cast<GACCOHandle *>(gpu_handle)->import_tpcc(export_queries, type);
		} else if (config.selected_cc == SUB) {
			static_cast<SUBHandle *>(gpu_handle)->import_tpcc(export_queries, type);
		} else if (config.selected_cc == SUBSTREAM) {
			static_cast<SUBStreamHandle *>(gpu_handle)->import_tpcc(export_queries, type);
		} else if (config.selected_cc == EPIC) {
			static_cast<EPICHandle *>(gpu_handle)->import_tpcc(export_queries, type);
		} else if (config.selected_cc == THEO) {
			static_cast<THEOHandle *>(gpu_handle)->import_tpcc(export_queries, type);
		} else {
			std::cout << "Invalid CC" << std::endl;
		}
	}
}

void import_ycsb_queries(const WorkloadConfig &config, void *export_queries,
                         void *gpu_handle) {
	if (config.use_gpu) {
		set_cuda_device(config);
		if (config.selected_cc == LTPG) {
			static_cast<LTPGHandle *>(gpu_handle)->import_ycsb(export_queries);
		} else if (config.selected_cc == GACCO) {
			static_cast<GACCOHandle *>(gpu_handle)->import_ycsb(export_queries);
		} else if (config.selected_cc == SUB) {
			// static_cast<SUBHandle *>(gpu_handle)->import_ycsb(export_queries);
			std::cout << "Unsupported currently" << std::endl;
		} else if (config.selected_cc == SUBSTREAM) {
			static_cast<SUBStreamHandle *>(gpu_handle)->import_ycsb(export_queries);
		} else if (config.selected_cc == EPIC) {
			static_cast<EPICHandle *>(gpu_handle)->import_ycsb(export_queries);
		} else if (config.selected_cc == THEO) {
			static_cast<THEOHandle *>(gpu_handle)->import_ycsb(export_queries);
		} else {
			std::cout << "Invalid CC" << std::endl;
		}
	}
}

bool set_substream_acceptance(const WorkloadConfig &config, void *gpu_handle,
                              const uint8_t *accepted, uint32_t count) {
	if (!config.use_gpu || config.selected_cc != SUBSTREAM || gpu_handle == nullptr)
		return false;
	return static_cast<SUBStreamHandle *>(gpu_handle)->set_acceptance(accepted, count);
}

void run_gpu(const WorkloadConfig &config, void *gpu_handle, void *gpu_db_handle) {
	if (config.use_gpu) {
		set_cuda_device(config);
		if (config.selected_cc == LTPG) {
			static_cast<LTPGHandle *>(gpu_handle)->run(gpu_db_handle);
		} else if (config.selected_cc == GACCO) {
			static_cast<GACCOHandle *>(gpu_handle)->run(gpu_db_handle);
		} else if (config.selected_cc == SUB) {
			static_cast<SUBHandle *>(gpu_handle)->run(gpu_db_handle);
		} else if (config.selected_cc == SUBSTREAM) {
			static_cast<SUBStreamHandle *>(gpu_handle)->run(gpu_db_handle);
		} else if (config.selected_cc == EPIC) {
			static_cast<EPICHandle *>(gpu_handle)->run(gpu_db_handle);
		} else if (config.selected_cc == THEO) {
			static_cast<THEOHandle *>(gpu_handle)->run(gpu_db_handle);
		} else {
			std::cout << "Invalid CC" << std::endl;
		}
	}
}

void get_gpu_results(const WorkloadConfig &config, void *gpu_handle,
                     uint32_t &commit, uint32_t &abort) {
	if (config.use_gpu) {
		set_cuda_device(config);
		if (config.selected_cc == LTPG) {
			static_cast<LTPGHandle *>(gpu_handle)->get_results(commit, abort);
		} else if (config.selected_cc == GACCO) {
			static_cast<GACCOHandle *>(gpu_handle)->get_results(commit, abort);
		} else if (config.selected_cc == SUB) {
			static_cast<SUBHandle *>(gpu_handle)->get_results(commit, abort);
		} else if (config.selected_cc == SUBSTREAM) {
			static_cast<SUBStreamHandle *>(gpu_handle)->get_results(commit, abort);
		} else if (config.selected_cc == EPIC) {
			static_cast<EPICHandle *>(gpu_handle)->get_results(commit, abort);
		} else if (config.selected_cc == THEO) {
			static_cast<THEOHandle *>(gpu_handle)->get_results(commit, abort);
		} else {
			std::cout << "Invalid CC" << std::endl;
		}
	}
}
}

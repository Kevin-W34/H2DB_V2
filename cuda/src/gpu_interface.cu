#include "gpu_interface.cuh"

#include <cstdlib>
#include <stdexcept>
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

template<bool FullTPCC>
void run_gpu_batch(const WorkloadConfig &config, void *gpu_handle, void *gpu_db_handle) {
	if (config.use_gpu) {
		set_cuda_device(config);
		if (config.selected_cc == LTPG) {
			static_cast<LTPGHandle *>(gpu_handle)->run<FullTPCC>(gpu_db_handle);
		} else if (config.selected_cc == GACCO) {
			static_cast<GACCOHandle *>(gpu_handle)->run<FullTPCC>(gpu_db_handle);
		} else if (config.selected_cc == SUB) {
			static_cast<SUBHandle *>(gpu_handle)->run<FullTPCC>(gpu_db_handle);
		} else if (config.selected_cc == SUBSTREAM) {
			static_cast<SUBStreamHandle *>(gpu_handle)->run<FullTPCC>(gpu_db_handle);
		} else if (config.selected_cc == EPIC) {
			static_cast<EPICHandle *>(gpu_handle)->run<FullTPCC>(gpu_db_handle);
		} else if (config.selected_cc == THEO) {
			static_cast<THEOHandle *>(gpu_handle)->run<FullTPCC>(gpu_db_handle);
		} else {
			std::cout << "Invalid CC" << std::endl;
		}
	}
}

// Full mode remains unavailable even for direct callers of the CUDA bridge.
template<>
void run_gpu_batch<true>(const WorkloadConfig &, void *, void *) {
	throw std::logic_error("Full TPC-C GPU execution is not implemented yet");
}

template void run_gpu_batch<false>(const WorkloadConfig &, void *, void *);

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

// Untimed validation only. Copy the authoritative rows and return CPU shard count.
size_t export_ycsb_db(const WorkloadConfig &config, void *target, void *gpu_db_handle) {
	set_cuda_device(config);
	CUDA_CHECK(cudaDeviceSynchronize());
	auto *db = static_cast<YCSBGPUDatabase *>(gpu_db_handle);
	auto *rows = static_cast<YCSB_Table *>(target);
	const size_t n = config.scale_factor * YCSB_SF_UNIT_SIZE;
#if H2DB_YCSB_ENABLE_SHARD_MIGRATION_EXPERIMENT
	const size_t shards = (n + H2DB_YCSB_MIGRATION_SHARD_ROWS - 1) / H2DB_YCSB_MIGRATION_SHARD_ROWS;
#endif
#if H2DB_YCSB_ENABLE_OOC_EXPERIMENT
	if (db->ooc_active()) {
		db->ooc_flush();
		std::copy_n(db->get_ycsb_cpu(), n, rows);
		return std::count(db->shard_owner, db->shard_owner + shards, 1u);
	}
#endif
	CUDA_CHECK(cudaMemcpy(rows, db->get_ycsb(), n * sizeof(*rows), cudaMemcpyDeviceToHost));
	size_t host_shards = 0;
#if H2DB_YCSB_ENABLE_SHARD_MIGRATION_EXPERIMENT
	if (config.selected_cc == SUBSTREAM) {
		for (size_t shard = 0; shard < shards; ++shard) {
			if (!db->shard_owner[shard]) continue;
			++host_shards;
			const size_t first = shard * H2DB_YCSB_MIGRATION_SHARD_ROWS;
			const size_t count = std::min<size_t>(H2DB_YCSB_MIGRATION_SHARD_ROWS, n - first);
#if H2DB_YCSB_MIGRATION_FULL_ROWS
			std::copy_n(db->get_ycsb_cpu() + first, count, rows + first);
#else
			for (size_t j = first; j < first + count; ++j) rows[j].txn_id = db->shard_versions[j];
#endif
		}
	}
#endif
	return host_shards;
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

void run_gpu(const WorkloadConfig &config, void *gpu_handle, void *gpu_db_handle) {
	// Compatibility entry point for YCSB and untyped callers. TPC-C workers
	// call run_gpu_batch<FullTPCC> directly and never test the mode per batch.
	if (config.benchmark == TPCC && config.tpcc_full)
		return run_gpu_batch<true>(config, gpu_handle, gpu_db_handle);
	run_gpu_batch<false>(config, gpu_handle, gpu_db_handle);
}

const YCSBSlot *get_gpu_ycsb_results(const WorkloadConfig &config, void *gpu_handle) {
	if (config.benchmark != YCSB || !gpu_handle) return nullptr;
	switch (config.selected_cc) {
		case SUBSTREAM: return static_cast<SUBStreamHandle *>(gpu_handle)->ycsb_results();
		case GACCO: return static_cast<GACCOHandle *>(gpu_handle)->ycsb_results();
		case EPIC: return static_cast<EPICHandle *>(gpu_handle)->ycsb_results();
		case LTPG: return static_cast<LTPGHandle *>(gpu_handle)->ycsb_results();
		default: return nullptr;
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

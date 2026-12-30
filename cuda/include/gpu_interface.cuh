#pragma once

#ifndef GPU_INTERFACE_CUH
#define GPU_INTERFACE_CUH
#include <vector>

#include <cstdint>

#include "tpcc_config.h"
#include "workload_config.h"
#include "ycsb_query.h"

// C++ workers bind their TPC-C mode once, before entering the batch loop.
template<bool FullTPCC>
void run_gpu_batch(const WorkloadConfig &config, void *gpu_handle, void *gpu_db_handle);

#ifdef __cplusplus
extern "C" {
#endif

void init_gpu_db(const WorkloadConfig &config, void *&gpu_db_handle);

void clear_gpu_db(const WorkloadConfig &config, void *gpu_db_handle);

void import_tpcc_db(const WorkloadConfig &config, void *export_data,
                    TPCC_SCHEMA type, void *gpu_db_handle);

void import_ycsb_db(const WorkloadConfig &config, void *export_data,
                    void *gpu_db_handle);

// Untimed validation only. Copy the authoritative rows and return CPU shard count.
size_t export_ycsb_db(const WorkloadConfig &config, void *target, void *gpu_db_handle);

void init_clast_index(const WorkloadConfig &config, void *gpu_handle);

void init_gpu(const WorkloadConfig &config, void *&gpu_handle);

void clear_gpu(const WorkloadConfig &config, void *gpu_handle);

void print_gpu_stats(const WorkloadConfig &config, void *gpu_handle);

void import_tpcc_queries(const WorkloadConfig &config, void *export_queries,
                         TPCC_OP type, void *gpu_handle);

// SUBStream: queues batch-local frequency analysis and destination planning.
// Does not migrate rows or change shared ownership. One pending batch per handle;
// keep query storage valid and do not reuse the handle until run_gpu() completes.
void import_ycsb_queries(const WorkloadConfig &config, void *export_queries,
                         void *gpu_handle);

// SUBStream YCSB: caller must serialize runs on a shared database. Reconcile
// planned destinations with the latest owner and migrate only inside this call.
void run_gpu(const WorkloadConfig &config, void *gpu_handle, void *gpu_db_handle);

// Batch-local results in original request order, valid until the next run.
const YCSBSlot *get_gpu_ycsb_results(const WorkloadConfig &config, void *gpu_handle);

void get_gpu_results(const WorkloadConfig &config, void *gpu_handle,
                     uint32_t &commit, uint32_t &abort);
#ifdef __cplusplus
}
#endif

#endif //GPU_INTERFACE_CUH

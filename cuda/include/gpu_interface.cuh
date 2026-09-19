#pragma once

#ifndef GPU_INTERFACE_CUH
#define GPU_INTERFACE_CUH
#include <vector>

#include <cstdint>

#include "tpcc_config.h"
#include "workload_config.h"

#ifdef __cplusplus
extern "C" {
#endif

void init_gpu_db(const WorkloadConfig &config, void *&gpu_db_handle);

void clear_gpu_db(const WorkloadConfig &config, void *gpu_db_handle);

void import_tpcc_db(const WorkloadConfig &config, void *export_data,
                    TPCC_SCHEMA type, void *gpu_db_handle);

void import_ycsb_db(const WorkloadConfig &config, void *export_data,
                    void *gpu_db_handle);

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

// Final 0/1 acceptance indexed by batch-local txn_id, consumed by the next run.
// Copies input; call on the handle owner thread before run_gpu(). False means
// disabled/unsupported/invalid input; callers must not ignore a false result.
bool set_substream_acceptance(const WorkloadConfig &config, void *gpu_handle,
                              const uint8_t *accepted, uint32_t count);

// SUBStream YCSB: caller must serialize runs on a shared database. Reconcile
// planned destinations with the latest owner and migrate only inside this call.
void run_gpu(const WorkloadConfig &config, void *gpu_handle, void *gpu_db_handle);

void get_gpu_results(const WorkloadConfig &config, void *gpu_handle,
                     uint32_t &commit, uint32_t &abort);
#ifdef __cplusplus
}
#endif

#endif //GPU_INTERFACE_CUH

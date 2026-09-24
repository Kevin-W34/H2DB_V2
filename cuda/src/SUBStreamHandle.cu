#include "SUBStreamHandle.cuh"

#include <chrono>
#include <thread>
#include <type_traits>
#include <cub/cub.cuh>

#include "common_gpu.cuh"
#include "cooperative_groups.h"
#include "gpu_interface.cuh"
#include "cooperative_groups/scan.h"

namespace {
template <typename Fn>
void launch_segmented_threads(uint32_t row_count, uint32_t thread_count, Fn &&fn)
{
	if (row_count == 0)
	{
		return;
	}

	const uint32_t worker_count = std::max<uint32_t>(1, std::min(row_count, thread_count));
	const uint32_t rows_per_worker = (row_count + worker_count - 1) / worker_count;
	std::vector<std::thread> workers;
	workers.reserve(worker_count);

	for (uint32_t worker_idx = 0; worker_idx < worker_count; ++worker_idx)
	{
		const uint32_t row_begin = worker_idx * rows_per_worker;
		const uint32_t row_end = std::min(row_count, row_begin + rows_per_worker);
		if (row_begin >= row_end)
		{
			break;
		}
		workers.emplace_back([row_begin, row_end, &fn]()
							 { fn(row_begin, row_end); });
	}

	for (auto &worker : workers)
	{
		worker.join();
	}
}

inline uint32_t default_cpu_worker_count()
{
	const uint32_t hw_threads = std::thread::hardware_concurrency();
	return hw_threads == 0 ? 4u : hw_threads;
}
} // namespace

#if H2DB_YCSB_ENABLE_SHARD_MIGRATION_EXPERIMENT
// Payload columns are immutable in the committed SUBStream YCSB executor.
// The CPU mirrors accepted txn_id results; only returning CPU shards need H2D.
__global__ void restore_ycsb_shard_versions(YCSB_Table *table, size_t rows,
    const uint32_t *shards, const uint32_t *versions, size_t count)
{
    const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count * H2DB_YCSB_MIGRATION_SHARD_ROWS) return;
    const size_t key = shards[i / H2DB_YCSB_MIGRATION_SHARD_ROWS] * H2DB_YCSB_MIGRATION_SHARD_ROWS
        + i % H2DB_YCSB_MIGRATION_SHARD_ROWS;
    if (key < rows) table[key].txn_id = versions[i];
}
__global__ void classify_ycsb_shards(const uint32_t *num_unique,
    const uint32_t *keys, const uint32_t *counts, const uint32_t *offsets,
    const SUBStream_ycsb_update_tuple *requests, uint32_t *target)
{
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= *num_unique || counts[i] <= H2DB_YCSB_MIGRATION_ACCESS_THRESHOLD) return;
    // RLE counts still include READs for offsets and execution. Only UPDATEs
    // contribute to hotness; stop once the strict threshold decision is known.
    uint32_t updates = 0;
    const uint32_t begin = offsets[i];
    for (uint32_t j = 0; j < counts[i]; ++j) {
        updates += requests[begin + j].is_update;
        if (updates > H2DB_YCSB_MIGRATION_ACCESS_THRESHOLD) {
            atomicExch(target + keys[i] / H2DB_YCSB_MIGRATION_SHARD_ROWS, 1u);
            break;
        }
    }
}
__global__ void mask_ycsb_shard_kernel(const uint32_t *num_unique,
    const uint32_t *keys, uint32_t *filter, const uint32_t *owner)
{
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < *num_unique)
        filter[i] = owner[keys[i] / H2DB_YCSB_MIGRATION_SHARD_ROWS] ? 0u : 0xffffffffu;
}
#endif

SUBStreamHandle::SUBStreamHandle(const WorkloadConfig &config)
	: config_(config), batch_size_(config.batch_size),
	  neworder_size_(config.batch_size * config.txn_rate),
	  payment_size_(config.batch_size - config.batch_size * config.txn_rate),
	  tbl_warehouse_size_(config.scale_factor),
	  tbl_district_size_(config.scale_factor * DIST_PER_WH),
	  tbl_customer_size_(config.scale_factor * DIST_PER_WH * CUST_PER_DIST),
	  tbl_history_size_(config.scale_factor * DIST_PER_WH * CUST_PER_DIST),
	  tbl_neworder_size_(config.scale_factor * DIST_PER_WH * CUST_PER_DIST),
	  tbl_order_size_(config.scale_factor * DIST_PER_WH * CUST_PER_DIST),
	  tbl_orderline_size_(config.scale_factor * DIST_PER_WH * OL_PER_DIST),
	  tbl_stock_size_(config.scale_factor * MAX_ITEMS),
	  tbl_item_size_(MAX_ITEMS),
	  tbl_ycsb_size(config.scale_factor * YCSB_SF_UNIT_SIZE)
{
	CUDA_CHECK(cudaStreamCreate(&copy_stream_));
	CUDA_CHECK(cudaStreamCreate(&exec_stream_));
	CUDA_CHECK(cudaMallocHost(&txn_aux_h_, sizeof(SUBStream_Txn_Aux)));
	txn_aux_h_->commit_cnt = 0;
	txn_aux_h_->abort_cnt = 0;
	CUDA_CHECK(cudaMalloc(&txn_aux_h_->order_id, tbl_district_size_ * sizeof(uint32_t)));
	CUDA_CHECK(cudaMalloc(&txn_aux_h_->neworder_id, tbl_district_size_ * sizeof(uint32_t)));
	CUDA_CHECK(cudaMalloc(&txn_aux_h_->history_id, tbl_district_size_ * sizeof(uint32_t)));
	CUDA_CHECK(cudaMalloc(&txn_aux_h_->orderline_id, tbl_district_size_ * sizeof(uint32_t)));
	CUDA_CHECK(cudaMalloc(&txn_aux_h_->query_offset, batch_size_ * sizeof(uint32_t)));
	CUDA_CHECK(cudaMalloc(&txn_aux_d_, sizeof(SUBStream_Txn_Aux)));
	CUDA_CHECK(cudaMemcpy(txn_aux_d_, txn_aux_h_,
						  sizeof(SUBStream_Txn_Aux), cudaMemcpyHostToDevice));

	if (config_.benchmark == TPCC)
	{
		CUDA_CHECK(cudaMalloc(&neworder_query_d_, neworder_size_ * sizeof(TPCC_Neworder_query)));
		CUDA_CHECK(cudaMalloc(&payment_query_d_, payment_size_ * sizeof(TPCC_Payment_query)));
		CUDA_CHECK(cudaMalloc(&neworder_results_d_, neworder_size_ * sizeof(SUBStream_neworder_result)));
		CUDA_CHECK(cudaMalloc(&payment_results_d_, payment_size_ * sizeof(SUBStream_payment_result)));

		neworder_results_h_ = new SUBStream_neworder_result[neworder_size_];
		payment_results_h_ = new SUBStream_payment_result[payment_size_];

		CUDA_CHECK(cudaStreamCreate(&warehouse_stream_));
		CUDA_CHECK(cudaStreamCreate(&district_stream_));
		CUDA_CHECK(cudaStreamCreate(&customer_stream_));
#if H2DB_SUBSTREAM_ENABLE_CUSTOMER_VALIDATION
		CUDA_CHECK(cudaMallocHost(&txn_valid_h_, batch_size_ * sizeof(uint8_t)));
		CUDA_CHECK(cudaMalloc(&txn_valid_d_, batch_size_ * sizeof(uint8_t)));
		CUDA_CHECK(cudaMallocHost(&rejected_count_h_, sizeof(uint32_t)));
		CUDA_CHECK(cudaMalloc(&rejected_count_d_, sizeof(uint32_t)));
		*rejected_count_h_ = 0;
		CUDA_CHECK(cudaStreamCreateWithFlags(&customer_validate_stream_, cudaStreamNonBlocking));
		CUDA_CHECK(cudaEventCreateWithFlags(&customer_prepare_ready_, cudaEventDisableTiming));
#endif
		CUDA_CHECK(cudaStreamCreate(&stock_stream_));
#ifndef ENABLE_CPU
		CUDA_CHECK(cudaMalloc(&warehouse_update_keys_d_, batch_size_ * sizeof(uint32_t)));
		CUDA_CHECK(cudaMalloc(&warehouse_update_keys_d_sorted_, batch_size_ * sizeof(uint32_t)));
		CUDA_CHECK(cudaMalloc(&warehouse_update_keys_d_uni_, batch_size_ * sizeof(uint32_t)));
		CUDA_CHECK(cudaMalloc(&warehouse_num_runs_d_out_, sizeof(uint32_t)));
		CUDA_CHECK(cudaMalloc(&warehouse_update_results_d_,
							  batch_size_ * sizeof(SUBStream_warehouse_update_tuple)));
		CUDA_CHECK(cudaMalloc(&warehouse_update_results_d_sorted_,
							  batch_size_ * sizeof(SUBStream_warehouse_update_tuple)));
		CUDA_CHECK(cudaMalloc(&warehouse_update_results_d_uni_,
							  batch_size_ * sizeof(SUBStream_warehouse_update_tuple)));
		CUDA_CHECK(cudaMalloc(&warehouse_counts_d_,
							  batch_size_ * sizeof(uint32_t)));
		CUDA_CHECK(cudaMalloc(&warehouse_offsets_d_,
							  batch_size_ * sizeof(uint32_t)));

		CUDA_CHECK(cudaMalloc(&district_update_keys_d_, batch_size_ * sizeof(uint32_t)));
		CUDA_CHECK(cudaMalloc(&district_update_keys_d_sorted_, batch_size_ * sizeof(uint32_t)));
		CUDA_CHECK(cudaMalloc(&district_update_keys_d_uni_, batch_size_ * sizeof(uint32_t)));
		CUDA_CHECK(cudaMalloc(&district_num_runs_d_out_, sizeof(uint32_t)));
		CUDA_CHECK(cudaMalloc(&district_update_results_d_,
							  batch_size_ * sizeof(SUBStream_district_update_tuple)));
		CUDA_CHECK(cudaMalloc(&district_update_results_d_sorted_,
							  batch_size_ * sizeof(SUBStream_district_update_tuple)));
		CUDA_CHECK(cudaMalloc(&district_update_results_d_uni_,
							  batch_size_ * sizeof(SUBStream_district_update_tuple)));
		CUDA_CHECK(cudaMalloc(&district_counts_d_,
							  batch_size_ * sizeof(uint32_t)));
		CUDA_CHECK(cudaMalloc(&district_offsets_d_,
							  batch_size_ * sizeof(uint32_t)));
#endif
		CUDA_CHECK(cudaMalloc(&customer_update_keys_d_, batch_size_ * sizeof(uint32_t)));
		CUDA_CHECK(cudaMalloc(&customer_update_keys_d_sorted_, batch_size_ * sizeof(uint32_t)));
		CUDA_CHECK(cudaMalloc(&customer_update_keys_d_uni_, batch_size_ * sizeof(uint32_t)));
		CUDA_CHECK(cudaMalloc(&customer_num_runs_d_out_, sizeof(uint32_t)));
		CUDA_CHECK(cudaMalloc(&customer_update_results_d_,
							  batch_size_ * sizeof(SUBStream_customer_update_tuple)));
		CUDA_CHECK(cudaMalloc(&customer_update_results_d_sorted_,
							  batch_size_ * sizeof(SUBStream_customer_update_tuple)));
		CUDA_CHECK(cudaMalloc(&customer_update_results_d_uni_,
							  batch_size_ * sizeof(SUBStream_customer_update_tuple)));
		CUDA_CHECK(cudaMalloc(&customer_counts_d_,
							  batch_size_ * sizeof(uint32_t)));
		CUDA_CHECK(cudaMalloc(&customer_offsets_d_,
							  batch_size_ * sizeof(uint32_t)));

		CUDA_CHECK(cudaMalloc(&stock_update_keys_d_, neworder_size_ * 16 * sizeof(uint32_t)));
		CUDA_CHECK(cudaMalloc(&stock_update_keys_d_sorted_, neworder_size_ * 16 * sizeof(uint32_t)));
		CUDA_CHECK(cudaMalloc(&stock_update_keys_d_uni_, neworder_size_ * 16 * sizeof(uint32_t)));
		CUDA_CHECK(cudaMalloc(&stock_num_runs_d_out_, sizeof(uint32_t)));
		CUDA_CHECK(cudaMalloc(&stock_update_results_d_,
							  neworder_size_ * 16 * sizeof(SUBStream_stock_update_tuple)));
		CUDA_CHECK(cudaMalloc(&stock_update_results_d_sorted_,
							  neworder_size_ * 16 * sizeof(SUBStream_stock_update_tuple)));
		CUDA_CHECK(cudaMalloc(&stock_update_results_d_uni_,
							  neworder_size_ * 16 * sizeof(SUBStream_stock_update_tuple)));
		CUDA_CHECK(cudaMalloc(&stock_counts_d_,
							  neworder_size_ * 16 * sizeof(uint32_t)));
		CUDA_CHECK(cudaMalloc(&stock_offsets_d_,
							  neworder_size_ * 16 * sizeof(uint32_t)));

#ifndef ENABLE_CPU
		cub::DeviceRadixSort::SortPairs(
			warehouse_sort_temp_storage_, warehouse_sort_temp_storage_bytes_,
			warehouse_update_keys_d_, warehouse_update_keys_d_sorted_,
			warehouse_update_results_d_, warehouse_update_results_d_sorted_,
			batch_size_, 0, sizeof(uint32_t) * 8, warehouse_stream_);
		CUDA_CHECK(cudaMalloc(&warehouse_sort_temp_storage_, warehouse_sort_temp_storage_bytes_));
		cub::DeviceRadixSort::SortPairs(
			district_sort_temp_storage_, district_sort_temp_storage_bytes_,
			district_update_keys_d_, district_update_keys_d_sorted_,
			district_update_results_d_, district_update_results_d_sorted_,
			neworder_size_, 0, sizeof(uint32_t) * 8, district_stream_);
		CUDA_CHECK(cudaMalloc(&district_sort_temp_storage_, district_sort_temp_storage_bytes_));
#endif
		cub::DeviceRadixSort::SortPairs(
			customer_sort_temp_storage_, customer_sort_temp_storage_bytes_,
			customer_update_keys_d_, customer_update_keys_d_sorted_,
			customer_update_results_d_, customer_update_results_d_sorted_,
			batch_size_, 0, sizeof(uint32_t) * 8, customer_stream_);
		CUDA_CHECK(cudaMalloc(&customer_sort_temp_storage_, customer_sort_temp_storage_bytes_));
		cub::DeviceRadixSort::SortPairs(
			stock_sort_temp_storage_, stock_sort_temp_storage_bytes_,
			stock_update_keys_d_, stock_update_keys_d_sorted_,
			stock_update_results_d_, stock_update_results_d_sorted_,
			neworder_size_ * 16, 0, sizeof(uint32_t) * 8, stock_stream_);
		CUDA_CHECK(cudaMalloc(&stock_sort_temp_storage_, stock_sort_temp_storage_bytes_));

		cub::ConstantInputIterator<uint32_t> constant_one(1);
#ifndef ENABLE_CPU
		cub::DeviceReduce::ReduceByKey(
			warehouse_reduce_temp_storage_, warehouse_reduce_temp_storage_bytes_,
			warehouse_update_keys_d_sorted_, warehouse_update_keys_d_uni_,
			constant_one, customer_counts_d_, // values_in, values_out
			warehouse_num_runs_d_out_,
			cub::Sum(), batch_size_, warehouse_stream_);
		CUDA_CHECK(cudaMalloc(&warehouse_reduce_temp_storage_, warehouse_reduce_temp_storage_bytes_));
		cub::DeviceReduce::ReduceByKey(
			district_reduce_temp_storage_, district_reduce_temp_storage_bytes_,
			district_update_keys_d_sorted_, district_update_keys_d_uni_,
			constant_one, district_counts_d_,
			district_num_runs_d_out_,
			cub::Sum(), batch_size_, district_stream_);
		CUDA_CHECK(cudaMalloc(&district_reduce_temp_storage_, district_reduce_temp_storage_bytes_));
#endif
		cub::DeviceReduce::ReduceByKey(
			customer_reduce_temp_storage_, customer_reduce_temp_storage_bytes_,
			customer_update_keys_d_sorted_, customer_update_keys_d_uni_,
			constant_one, customer_counts_d_, // values_in, values_out
			customer_num_runs_d_out_,
			cub::Sum(), batch_size_, customer_stream_);
		CUDA_CHECK(cudaMalloc(&customer_reduce_temp_storage_, customer_reduce_temp_storage_bytes_));
		cub::DeviceReduce::ReduceByKey(
			stock_reduce_temp_storage_, stock_reduce_temp_storage_bytes_,
			stock_update_keys_d_sorted_, stock_update_keys_d_uni_,
			constant_one, stock_counts_d_,
			stock_num_runs_d_out_,
			cub::Sum(), neworder_size_ * 16, stock_stream_);
		CUDA_CHECK(cudaMalloc(&stock_reduce_temp_storage_, stock_reduce_temp_storage_bytes_));

#ifndef ENABLE_CPU
		cub::DeviceScan::ExclusiveSum(
			warehouse_scan_temp_storage_, warehouse_scan_temp_storage_bytes_,
			warehouse_counts_d_, warehouse_offsets_d_,
			batch_size_, warehouse_stream_);
		CUDA_CHECK(cudaMalloc(&warehouse_scan_temp_storage_, warehouse_scan_temp_storage_bytes_));
		cub::DeviceScan::ExclusiveSum(
			district_scan_temp_storage_, district_scan_temp_storage_bytes_,
			district_counts_d_, district_offsets_d_,
			batch_size_, district_stream_);
		CUDA_CHECK(cudaMalloc(&district_scan_temp_storage_, district_scan_temp_storage_bytes_));
#endif

		cub::DeviceScan::ExclusiveSum(
			customer_scan_temp_storage_, customer_scan_temp_storage_bytes_,
			customer_counts_d_, customer_offsets_d_,
			batch_size_, customer_stream_);
		CUDA_CHECK(cudaMalloc(&customer_scan_temp_storage_, customer_scan_temp_storage_bytes_));
		cub::DeviceScan::ExclusiveSum(
			stock_scan_temp_storage_, stock_scan_temp_storage_bytes_,
			stock_counts_d_, stock_offsets_d_,
			neworder_size_ * 16, stock_stream_);
		CUDA_CHECK(cudaMalloc(&stock_scan_temp_storage_, stock_scan_temp_storage_bytes_));

#if H2DB_SUBSTREAM_ENABLE_EVENT_STATS
		CUDA_CHECK(cudaEventCreate(&start_flatten_cust));
		CUDA_CHECK(cudaEventCreate(&stop_flatten_cust));
		CUDA_CHECK(cudaEventCreate(&start_flatten_stock));
		CUDA_CHECK(cudaEventCreate(&stop_flatten_stock));
		CUDA_CHECK(cudaEventCreate(&start_prepare_cust));
		CUDA_CHECK(cudaEventCreate(&stop_prepare_cust));
		CUDA_CHECK(cudaEventCreate(&start_prepare_stock));
		CUDA_CHECK(cudaEventCreate(&stop_prepare_stock));
		CUDA_CHECK(cudaEventCreate(&start_exec_cust));
		CUDA_CHECK(cudaEventCreate(&stop_exec_cust));
		CUDA_CHECK(cudaEventCreate(&start_exec_stock));
		CUDA_CHECK(cudaEventCreate(&stop_exec_stock));
#endif
	}
	else if (config_.benchmark == YCSB)
	{
#ifdef ENABLE_CPU
		std::cout << "  [SUBStreamHandle] enable sssr" << std::endl;
#endif
#ifndef ENABLE_CPU
		std::cout << "  [SUBStreamHandle] disable sssr" << std::endl;
#endif
		CUDA_CHECK(cudaMallocHost(&ycsb_query_filter_h_, batch_size_ * sizeof(YCSB_query)));
		CUDA_CHECK(cudaMalloc(&ycsb_query_d_, batch_size_ * sizeof(YCSB_query)));
		CUDA_CHECK(cudaMalloc(&ycsb_results_d_, batch_size_ * sizeof(SUBStream_ycsb_result)));

		ycsb_results_h_ = new SUBStream_ycsb_result[batch_size_];
		CUDA_CHECK(cudaStreamCreate(&ycsb_stream_));
#if H2DB_YCSB_ENABLE_SHARD_MIGRATION_EXPERIMENT
		const size_t shards = (tbl_ycsb_size + H2DB_YCSB_MIGRATION_SHARD_ROWS - 1) / H2DB_YCSB_MIGRATION_SHARD_ROWS;
		ycsb_shard_count_ = shards;
		CUDA_CHECK(cudaMallocHost(&ycsb_shard_target_, shards * sizeof(uint32_t)));
		CUDA_CHECK(cudaMalloc(&ycsb_shard_target_d_, shards * sizeof(uint32_t)));
#if !H2DB_YCSB_MIGRATION_FULL_ROWS
#if H2DB_YCSB_ENABLE_OOC_EXPERIMENT
        if (tbl_ycsb_size * sizeof(YCSB_Table) <= H2DB_YCSB_GPU_TABLE_LIMIT_MB * 1024ULL * 1024ULL)
#endif
        {
		CUDA_CHECK(cudaMallocHost(&ycsb_migration_ids_h_, shards * sizeof(uint32_t)));
		CUDA_CHECK(cudaMalloc(&ycsb_migration_ids_d_, shards * sizeof(uint32_t)));
		const size_t state_bytes = shards * H2DB_YCSB_MIGRATION_SHARD_ROWS * sizeof(uint32_t);
		CUDA_CHECK(cudaMallocHost(&ycsb_migration_values_h_, state_bytes));
		CUDA_CHECK(cudaMalloc(&ycsb_migration_values_d_, state_bytes));
        }
#endif
		CUDA_CHECK(cudaStreamCreateWithFlags(&ycsb_migration_stream_, cudaStreamNonBlocking));
#endif

		CUDA_CHECK(cudaMalloc(&ycsb_update_keys_d_, batch_size_ * YCSB_REQ_PER_TXN * sizeof(uint32_t)));
		CUDA_CHECK(cudaMalloc(&ycsb_update_keys_d_sorted_, batch_size_ * YCSB_REQ_PER_TXN * sizeof(uint32_t)));
		CUDA_CHECK(cudaMallocHost(&ycsb_update_keys_h_sorted_, batch_size_ * YCSB_REQ_PER_TXN * sizeof(uint32_t)));
		CUDA_CHECK(cudaMalloc(&ycsb_update_results_d_,
							  batch_size_ * YCSB_REQ_PER_TXN * sizeof(SUBStream_ycsb_update_tuple)));
		CUDA_CHECK(cudaMalloc(&ycsb_update_results_d_sorted_,
							  batch_size_ * YCSB_REQ_PER_TXN * sizeof(SUBStream_ycsb_update_tuple)));
		CUDA_CHECK(cudaMallocHost(&ycsb_update_results_h_sorted_,
								  batch_size_ * YCSB_REQ_PER_TXN * sizeof(SUBStream_ycsb_update_tuple)));
		CUDA_CHECK(cudaMalloc(&ycsb_offsets_d_,
							  batch_size_ * YCSB_REQ_PER_TXN * sizeof(uint32_t)));

		CUDA_CHECK(cudaMalloc(&ycsb_unique_keys_out_d_, batch_size_ * YCSB_REQ_PER_TXN * sizeof(uint32_t)));
		CUDA_CHECK(cudaMalloc(&ycsb_unique_keys_counts_out_d_, batch_size_ * YCSB_REQ_PER_TXN * sizeof(uint32_t)));
		CUDA_CHECK(cudaMalloc(&ycsb_unique_keys_counts_out_filter_d_, batch_size_ * YCSB_REQ_PER_TXN * sizeof(uint32_t)));
		CUDA_CHECK(cudaMalloc(&ycsb_num_unique_out_d_, sizeof(uint32_t)));

		popular_ycsb_threshold = SUBSTREAM_POPULAR_KEY_THRESHOLD;
		CUDA_CHECK(cudaEventCreateWithFlags(&mask_ycsb_popular_key_event, cudaEventDisableTiming));

		CUDA_CHECK(cudaMallocHost(&ycsb_unique_keys_out_h_,
								  batch_size_ * YCSB_REQ_PER_TXN * sizeof(uint32_t)));
		CUDA_CHECK(cudaMallocHost(&ycsb_unique_keys_counts_out_h_,
								  batch_size_ * YCSB_REQ_PER_TXN * sizeof(uint32_t)));
		CUDA_CHECK(cudaMallocHost(&ycsb_unique_keys_counts_out_filter_h_,
								  batch_size_ * YCSB_REQ_PER_TXN * sizeof(uint32_t)));
		CUDA_CHECK(cudaMallocHost(&ycsb_num_unique_out_h_, sizeof(uint32_t)));

		cub::DeviceRunLengthEncode::Encode(
			ycsb_encode_temp_storage_, ycsb_encode_temp_storage_bytes_,
			ycsb_update_keys_d_sorted_, ycsb_unique_keys_out_d_,
			ycsb_unique_keys_counts_out_d_, ycsb_num_unique_out_d_,
			batch_size_ * YCSB_REQ_PER_TXN, ycsb_stream_);
		CUDA_CHECK(cudaMalloc(&ycsb_encode_temp_storage_, ycsb_encode_temp_storage_bytes_));

		cub::DeviceRadixSort::SortPairs(
			ycsb_sort_temp_storage_, ycsb_sort_temp_storage_bytes_,
			ycsb_update_keys_d_, ycsb_update_keys_d_sorted_,
			ycsb_update_results_d_, ycsb_update_results_d_sorted_,
			batch_size_ * YCSB_REQ_PER_TXN, 0, sizeof(uint32_t) * 8, ycsb_stream_);
		CUDA_CHECK(cudaMalloc(&ycsb_sort_temp_storage_, ycsb_sort_temp_storage_bytes_));

		cub::DeviceScan::ExclusiveSum(
			ycsb_scan_temp_storage_, ycsb_scan_temp_storage_bytes_,
			ycsb_unique_keys_counts_out_d_, ycsb_offsets_d_,
			batch_size_ * YCSB_REQ_PER_TXN, ycsb_stream_);
		CUDA_CHECK(cudaMalloc(&ycsb_scan_temp_storage_, ycsb_scan_temp_storage_bytes_));

#ifdef SUBSTREAM_YCSB_BREAKDOWN
		CUDA_CHECK(cudaEventCreate(&ycsb_profile_stage_start_));
		CUDA_CHECK(cudaEventCreate(&ycsb_profile_flatten_end_));
		CUDA_CHECK(cudaEventCreate(&ycsb_profile_sort_end_));
		CUDA_CHECK(cudaEventCreate(&ycsb_profile_rle_end_));
		CUDA_CHECK(cudaEventCreate(&ycsb_profile_scan_end_));
		CUDA_CHECK(cudaEventCreate(&ycsb_profile_filter_start_));
		CUDA_CHECK(cudaEventCreate(&ycsb_profile_filter_end_));
		CUDA_CHECK(cudaEventCreate(&ycsb_profile_exec_start_));
		CUDA_CHECK(cudaEventCreate(&ycsb_profile_exec_end_));
#endif
	}
	else
	{
	}

	clear_auxiliary_struct();
	PrintGpuMemoryUsage();
}

SUBStreamHandle::~SUBStreamHandle()
{
	CUDA_CHECK(cudaFree(txn_aux_h_->order_id));
	CUDA_CHECK(cudaFree(txn_aux_h_->neworder_id));
	CUDA_CHECK(cudaFree(txn_aux_h_->history_id));
	CUDA_CHECK(cudaFree(txn_aux_h_->orderline_id));
	CUDA_CHECK(cudaFree(txn_aux_h_->query_offset));
	CUDA_CHECK(cudaFreeHost(txn_aux_h_));
	CUDA_CHECK(cudaFree(txn_aux_d_));

	CUDA_CHECK(cudaStreamDestroy(copy_stream_));
	CUDA_CHECK(cudaStreamDestroy(exec_stream_));

	if (config_.benchmark == TPCC)
	{
		CUDA_CHECK(cudaFree(neworder_query_d_));
		CUDA_CHECK(cudaFree(payment_query_d_));
		CUDA_CHECK(cudaFree(neworder_results_d_));
		CUDA_CHECK(cudaFree(payment_results_d_));

		delete[] neworder_results_h_;
		delete[] payment_results_h_;

		CUDA_CHECK(cudaStreamDestroy(warehouse_stream_));
		CUDA_CHECK(cudaStreamDestroy(district_stream_));
		CUDA_CHECK(cudaStreamDestroy(customer_stream_));
#if H2DB_SUBSTREAM_ENABLE_CUSTOMER_VALIDATION
		CUDA_CHECK(cudaStreamDestroy(customer_validate_stream_));
		CUDA_CHECK(cudaFree(txn_valid_d_));
		CUDA_CHECK(cudaFreeHost(txn_valid_h_));
		CUDA_CHECK(cudaFree(rejected_count_d_));
		CUDA_CHECK(cudaFreeHost(rejected_count_h_));
		CUDA_CHECK(cudaEventDestroy(customer_prepare_ready_));
#endif
		CUDA_CHECK(cudaStreamDestroy(stock_stream_));

#ifndef ENABLE_CPU
		CUDA_CHECK(cudaFree(warehouse_update_keys_d_));
		CUDA_CHECK(cudaFree(warehouse_update_keys_d_sorted_));
		CUDA_CHECK(cudaFree(warehouse_update_keys_d_uni_));
		CUDA_CHECK(cudaFree(warehouse_update_results_d_));
		CUDA_CHECK(cudaFree(warehouse_update_results_d_sorted_));
		CUDA_CHECK(cudaFree(warehouse_update_results_d_uni_));
		CUDA_CHECK(cudaFree(warehouse_num_runs_d_out_));
		CUDA_CHECK(cudaFree(warehouse_counts_d_));
		CUDA_CHECK(cudaFree(warehouse_offsets_d_));

		CUDA_CHECK(cudaFree(district_update_keys_d_));
		CUDA_CHECK(cudaFree(district_update_keys_d_sorted_));
		CUDA_CHECK(cudaFree(district_update_keys_d_uni_));
		CUDA_CHECK(cudaFree(district_update_results_d_));
		CUDA_CHECK(cudaFree(district_update_results_d_sorted_));
		CUDA_CHECK(cudaFree(district_update_results_d_uni_));
		CUDA_CHECK(cudaFree(district_num_runs_d_out_));
		CUDA_CHECK(cudaFree(district_counts_d_));
		CUDA_CHECK(cudaFree(district_offsets_d_));
#endif

		CUDA_CHECK(cudaFree(customer_update_keys_d_));
		CUDA_CHECK(cudaFree(customer_update_keys_d_sorted_));
		CUDA_CHECK(cudaFree(customer_update_keys_d_uni_));
		CUDA_CHECK(cudaFree(customer_update_results_d_));
		CUDA_CHECK(cudaFree(customer_update_results_d_sorted_));
		CUDA_CHECK(cudaFree(customer_update_results_d_uni_));
		CUDA_CHECK(cudaFree(customer_num_runs_d_out_));
		CUDA_CHECK(cudaFree(customer_counts_d_));
		CUDA_CHECK(cudaFree(customer_offsets_d_));

		CUDA_CHECK(cudaFree(stock_update_keys_d_));
		CUDA_CHECK(cudaFree(stock_update_keys_d_sorted_));
		CUDA_CHECK(cudaFree(stock_update_keys_d_uni_));
		CUDA_CHECK(cudaFree(stock_update_results_d_));
		CUDA_CHECK(cudaFree(stock_update_results_d_sorted_));
		CUDA_CHECK(cudaFree(stock_update_results_d_uni_));
		CUDA_CHECK(cudaFree(stock_num_runs_d_out_));
		CUDA_CHECK(cudaFree(stock_counts_d_));
		CUDA_CHECK(cudaFree(stock_offsets_d_));

#ifndef ENABLE_CPU
		CUDA_CHECK(cudaFree(warehouse_sort_temp_storage_));
		CUDA_CHECK(cudaFree(district_sort_temp_storage_));
#endif
		CUDA_CHECK(cudaFree(customer_sort_temp_storage_));
		CUDA_CHECK(cudaFree(stock_sort_temp_storage_));

#ifndef ENABLE_CPU
		CUDA_CHECK(cudaFree(warehouse_reduce_temp_storage_));
		CUDA_CHECK(cudaFree(district_reduce_temp_storage_));
#endif
		CUDA_CHECK(cudaFree(customer_reduce_temp_storage_));
		CUDA_CHECK(cudaFree(stock_reduce_temp_storage_));

#ifndef ENABLE_CPU
		CUDA_CHECK(cudaFree(warehouse_scan_temp_storage_));
		CUDA_CHECK(cudaFree(district_scan_temp_storage_));
#endif
		CUDA_CHECK(cudaFree(customer_scan_temp_storage_));
		CUDA_CHECK(cudaFree(stock_scan_temp_storage_));

#if H2DB_SUBSTREAM_ENABLE_EVENT_STATS
		CUDA_CHECK(cudaEventDestroy(start_flatten_cust));
		CUDA_CHECK(cudaEventDestroy(stop_flatten_cust));
		CUDA_CHECK(cudaEventDestroy(start_flatten_stock));
		CUDA_CHECK(cudaEventDestroy(stop_flatten_stock));
		CUDA_CHECK(cudaEventDestroy(start_prepare_cust));
		CUDA_CHECK(cudaEventDestroy(stop_prepare_cust));
		CUDA_CHECK(cudaEventDestroy(start_prepare_stock));
		CUDA_CHECK(cudaEventDestroy(stop_prepare_stock));
		CUDA_CHECK(cudaEventDestroy(start_exec_cust));
		CUDA_CHECK(cudaEventDestroy(stop_exec_cust));
		CUDA_CHECK(cudaEventDestroy(start_exec_stock));
		CUDA_CHECK(cudaEventDestroy(stop_exec_stock));
#endif
	}
	else if (config_.benchmark == YCSB)
	{
		CUDA_CHECK(cudaFreeHost(ycsb_query_filter_h_));
		CUDA_CHECK(cudaFree(ycsb_query_d_));
		CUDA_CHECK(cudaFree(ycsb_results_d_));

		delete[] ycsb_results_h_;

		CUDA_CHECK(cudaStreamDestroy(ycsb_stream_));
#if H2DB_YCSB_ENABLE_SHARD_MIGRATION_EXPERIMENT
		CUDA_CHECK(cudaStreamSynchronize(ycsb_migration_stream_));
		CUDA_CHECK(cudaStreamDestroy(ycsb_migration_stream_));
#if !H2DB_YCSB_MIGRATION_FULL_ROWS
		if (ycsb_migration_ids_h_) CUDA_CHECK(cudaFreeHost(ycsb_migration_ids_h_));
		if (ycsb_migration_ids_d_) CUDA_CHECK(cudaFree(ycsb_migration_ids_d_));
		if (ycsb_migration_values_h_) CUDA_CHECK(cudaFreeHost(ycsb_migration_values_h_));
		if (ycsb_migration_values_d_) CUDA_CHECK(cudaFree(ycsb_migration_values_d_));
#endif
		CUDA_CHECK(cudaFree(ycsb_shard_target_d_));
		CUDA_CHECK(cudaFreeHost(ycsb_shard_target_));
#endif

		CUDA_CHECK(cudaFree(ycsb_update_keys_d_));
		CUDA_CHECK(cudaFree(ycsb_update_keys_d_sorted_));
		CUDA_CHECK(cudaFreeHost(ycsb_update_keys_h_sorted_));
		CUDA_CHECK(cudaFree(ycsb_update_results_d_));
		CUDA_CHECK(cudaFree(ycsb_update_results_d_sorted_));
		CUDA_CHECK(cudaFreeHost(ycsb_update_results_h_sorted_));
		CUDA_CHECK(cudaFree(ycsb_offsets_d_));

		CUDA_CHECK(cudaFree(ycsb_unique_keys_out_d_));
		CUDA_CHECK(cudaFree(ycsb_unique_keys_counts_out_d_));
		CUDA_CHECK(cudaFree(ycsb_unique_keys_counts_out_filter_d_));
		CUDA_CHECK(cudaFree(ycsb_num_unique_out_d_));

		CUDA_CHECK(cudaFreeHost(ycsb_unique_keys_out_h_));
		CUDA_CHECK(cudaFreeHost(ycsb_unique_keys_counts_out_h_));
		CUDA_CHECK(cudaFreeHost(ycsb_unique_keys_counts_out_filter_h_));
		CUDA_CHECK(cudaFreeHost(ycsb_num_unique_out_h_));

		CUDA_CHECK(cudaFree(ycsb_encode_temp_storage_));
		CUDA_CHECK(cudaFree(ycsb_sort_temp_storage_));
		CUDA_CHECK(cudaFree(ycsb_scan_temp_storage_));

#ifdef SUBSTREAM_YCSB_BREAKDOWN
		CUDA_CHECK(cudaEventDestroy(ycsb_profile_stage_start_));
		CUDA_CHECK(cudaEventDestroy(ycsb_profile_flatten_end_));
		CUDA_CHECK(cudaEventDestroy(ycsb_profile_sort_end_));
		CUDA_CHECK(cudaEventDestroy(ycsb_profile_rle_end_));
		CUDA_CHECK(cudaEventDestroy(ycsb_profile_scan_end_));
		CUDA_CHECK(cudaEventDestroy(ycsb_profile_filter_start_));
		CUDA_CHECK(cudaEventDestroy(ycsb_profile_filter_end_));
		CUDA_CHECK(cudaEventDestroy(ycsb_profile_exec_start_));
		CUDA_CHECK(cudaEventDestroy(ycsb_profile_exec_end_));
#endif
		CUDA_CHECK(cudaEventDestroy(mask_ycsb_popular_key_event));
	}
	else
	{
	}

	PrintGpuMemoryUsage();
}

void SUBStreamHandle::import_tpcc(void *export_queries, TPCC_OP type)
{
	auto start = std::chrono::high_resolution_clock::now();
	if (type == TPCC_OP::NEWORDER)
	{
		neworder_query_h_ = static_cast<TPCC_Neworder_query *>(export_queries);
		CUDA_CHECK(cudaMemcpyAsync(neworder_query_d_, export_queries,
								   neworder_size_ * sizeof(TPCC_Neworder_query), cudaMemcpyHostToDevice, copy_stream_));
	}
	else if (type == TPCC_OP::PAYMENT)
	{
		payment_query_h_ = static_cast<TPCC_Payment_query *>(export_queries);
		CUDA_CHECK(cudaMemcpyAsync(payment_query_d_, export_queries,
								   payment_size_ * sizeof(TPCC_Payment_query), cudaMemcpyHostToDevice, copy_stream_));
	}
	else
	{
		std::cout << "Unsupported type" << std::endl;
	}
	auto stop = std::chrono::high_resolution_clock::now();
	copy_time_ += std::chrono::duration_cast<std::chrono::microseconds>(stop - start).count();
}

void SUBStreamHandle::import_ycsb(void *export_queries)
{
	auto start = std::chrono::high_resolution_clock::now();

	ycsb_query_h_ = static_cast<YCSB_query *>(export_queries);
	CUDA_CHECK(cudaMemcpyAsync(ycsb_query_d_, export_queries,
							   batch_size_ * sizeof(YCSB_query), cudaMemcpyHostToDevice, ycsb_stream_));

#ifdef SUBSTREAM_YCSB_BREAKDOWN
	current_ycsb_profile_ = {};
#ifdef ENABLE_CPU
	current_ycsb_profile_.cpu_assist_enabled = true;
#else
	current_ycsb_profile_.cpu_assist_enabled = false;
#endif
#ifdef ENABLE_OVERLAP
	current_ycsb_profile_.overlap_enabled = true;
#else
	current_ycsb_profile_.overlap_enabled = false;
#endif
#endif

#ifdef ENABLE_CPU
#ifdef SUBSTREAM_YCSB_BREAKDOWN
	current_ycsb_profile_.t_batch_start = std::chrono::high_resolution_clock::now();
	current_ycsb_profile_.has_batch_start = true;
#endif
	// Batch-local analysis and target planning only; no database state is touched.
	detect_ycsb();
#endif

	auto stop = std::chrono::high_resolution_clock::now();
	copy_time_ += std::chrono::duration_cast<std::chrono::microseconds>(stop - start).count();
}

#ifdef SUBSTREAM_YCSB_BREAKDOWN
namespace
{
	double GetYCSBBreakdownPercentile(std::vector<double> samples, double ratio)
	{
		if (samples.empty())
			return 0.0;
		std::sort(samples.begin(), samples.end());
		size_t idx = static_cast<size_t>(ratio * static_cast<double>(samples.size() - 1));
		return samples[idx];
	}
}

void SUBStreamHandle::finalize_ycsb_breakdown()
{
	if (!current_ycsb_profile_.has_batch_start)
		return;

	auto event_us = [](cudaEvent_t start_event, cudaEvent_t stop_event)
	{
		float temp_ms = 0.0f;
		CUDA_CHECK(cudaEventElapsedTime(&temp_ms, start_event, stop_event));
		return static_cast<double>(temp_ms) * 1000.0;
	};

	current_ycsb_profile_.flatten_us = event_us(ycsb_profile_stage_start_, ycsb_profile_flatten_end_);
	current_ycsb_profile_.sort_us = event_us(ycsb_profile_flatten_end_, ycsb_profile_sort_end_);
	current_ycsb_profile_.rle_us = event_us(ycsb_profile_sort_end_, ycsb_profile_rle_end_);

	if (current_ycsb_profile_.has_scan)
	{
		current_ycsb_profile_.scan_us = event_us(ycsb_profile_rle_end_, ycsb_profile_scan_end_);
	}
	if (current_ycsb_profile_.has_filter)
	{
		current_ycsb_profile_.filter_us = event_us(ycsb_profile_filter_start_, ycsb_profile_filter_end_);
		current_ycsb_profile_.gpu_offset_filter_start_us =
			event_us(ycsb_profile_stage_start_, ycsb_profile_filter_start_);
	}
	if (current_ycsb_profile_.has_detect)
	{
		current_ycsb_profile_.detect_total_us = event_us(ycsb_profile_stage_start_, ycsb_profile_filter_end_);
	}
	if (current_ycsb_profile_.has_exec)
	{
		current_ycsb_profile_.gpu_exec_us = event_us(ycsb_profile_exec_start_, ycsb_profile_exec_end_);
		current_ycsb_profile_.gpu_offset_exec_start_us =
			event_us(ycsb_profile_stage_start_, ycsb_profile_exec_start_);
	}

	if (!current_ycsb_profile_.cpu_assist_enabled && current_ycsb_profile_.num_unique == 0)
	{
		CUDA_CHECK(cudaMemcpy(&current_ycsb_profile_.num_unique,
							  ycsb_num_unique_out_d_, sizeof(uint32_t), cudaMemcpyDeviceToHost));
	}

	current_ycsb_profile_.total_wall_us =
		static_cast<double>(std::chrono::duration_cast<std::chrono::microseconds>(
								current_ycsb_profile_.t_batch_end - current_ycsb_profile_.t_batch_start)
								.count());

	ycsb_profile_history_.push_back(current_ycsb_profile_);
}

void SUBStreamHandle::print_ycsb_breakdown() const
{
	if (ycsb_profile_history_.empty())
		return;

	auto collect = [&](auto getter)
	{
		std::vector<double> values;
		values.reserve(ycsb_profile_history_.size());
		for (const auto &profile : ycsb_profile_history_)
		{
			values.push_back(getter(profile));
		}
		return values;
	};

	auto print_row = [](const char *label, std::vector<double> values)
	{
		if (values.empty())
			return;
		std::cout << std::left << std::setw(24) << label
				  << std::setw(12) << GetYCSBBreakdownPercentile(values, 0.50)
				  << std::setw(12) << GetYCSBBreakdownPercentile(values, 0.90)
				  << std::setw(12) << GetYCSBBreakdownPercentile(values, 0.99)
				  << std::setw(12) << *std::max_element(values.begin(), values.end()) << std::endl;
	};

	const auto total_requests = static_cast<double>(batch_size_ * YCSB_REQ_PER_TXN);

	std::cout << "\n================= SUBSTREAM YCSB BREAKDOWN (N=" << ycsb_profile_history_.size() << ") =================" << std::endl;
	std::cout << std::fixed << std::setprecision(1);
	std::cout << std::left << std::setw(24) << "Metric"
			  << std::setw(12) << "P50"
			  << std::setw(12) << "P90"
			  << std::setw(12) << "P99"
			  << std::setw(12) << "Max" << std::endl;
	std::cout << "--------------------------------------------------------------------" << std::endl;

	print_row("Detect Total (GPU)", collect([](const auto &p)
											{ return p.detect_total_us; }));
	print_row("Flatten (GPU)", collect([](const auto &p)
									   { return p.flatten_us; }));
	print_row("Sort (GPU)", collect([](const auto &p)
									{ return p.sort_us; }));
	print_row("RLE (GPU)", collect([](const auto &p)
								   { return p.rle_us; }));
	print_row("Scan (GPU)", collect([](const auto &p)
									{ return p.scan_us; }));
	print_row("Filter (GPU)", collect([](const auto &p)
									  { return p.filter_us; }));
	print_row("GPU Exec", collect([](const auto &p)
								  { return p.gpu_exec_us; }));
	print_row("CPU Copy Wait", collect([](const auto &p)
									   { return p.copy_wait_us; }));
	print_row("CPU Assist", collect([](const auto &p)
									{ return p.cpu_assist_us; }));
	print_row("GPU Sync Wait", collect([](const auto &p)
									   { return p.sync_us; }));
	print_row("Total Wall", collect([](const auto &p)
									{ return p.total_wall_us; }));

	std::cout << "--------------------------------------------------------------------" << std::endl;
	print_row("Unique Keys", collect([](const auto &p)
									 { return static_cast<double>(p.num_unique); }));
	print_row("Hot Keys Offloaded", collect([](const auto &p)
											{ return static_cast<double>(p.offloaded_hot_keys); }));
	print_row("Hot Accesses", collect([](const auto &p)
									  { return static_cast<double>(p.offloaded_accesses); }));
	print_row("Hot Access %", collect([&](const auto &p)
									  { return total_requests == 0.0 ? 0.0 : 100.0 * static_cast<double>(p.offloaded_accesses) / total_requests; }));

	const auto &last = ycsb_profile_history_.back();
	const double gpu_total = last.flatten_us + last.sort_us + last.rle_us + last.scan_us +
							 last.filter_us + last.gpu_exec_us;
	const double cpu_total = last.copy_wait_us + last.cpu_assist_us;
	const double serial_total = gpu_total + cpu_total;
	const double hidden_time = std::max(0.0, serial_total - last.total_wall_us);
	const double overlap_ratio = serial_total > 0.0 ? hidden_time * 100.0 / serial_total : 0.0;

	std::cout << "\n================= YCSB OVERLAP ANALYSIS (LATEST BATCH) =================" << std::endl;
	std::cout << "CPU assist enabled     : " << (last.cpu_assist_enabled ? "yes" : "no") << std::endl;
	std::cout << "Overlap enabled        : " << (last.overlap_enabled ? "yes" : "no") << std::endl;
	std::cout << "Theoretical Serial Time: " << serial_total << " us" << std::endl;
	std::cout << "Actual Measured Time   : " << last.total_wall_us << " us" << std::endl;
	std::cout << "Time Hidden by Overlap : " << hidden_time << " us" << std::endl;
	std::cout << "Overlap Efficiency     : " << overlap_ratio << "%" << std::endl;
	std::cout << "Latest Unique Keys     : " << last.num_unique << std::endl;
	std::cout << "Latest Hot Keys        : " << last.offloaded_hot_keys << std::endl;
	std::cout << "Latest Hot Accesses    : " << last.offloaded_accesses << std::endl;

	std::cout << "\n================= YCSB TIMELINE DATA (CSV FORMAT) =================" << std::endl;
	std::cout << "Event_Label,Offset_us,Category,Type" << std::endl;

	auto get_cpu_offset = [&](const auto &time_point)
	{
		return std::chrono::duration_cast<std::chrono::microseconds>(time_point - last.t_batch_start).count();
	};

	if (last.has_gpu_exec_launch)
	{
		std::cout << "CPU_Launch_GPU_Exec," << get_cpu_offset(last.t_gpu_exec_launch)
				  << ",CPU_Launch,Point" << std::endl;
	}
	if (last.has_copy_wait)
	{
		std::cout << "CPU_Copy_Wait_Start," << get_cpu_offset(last.t_copy_wait_start)
				  << ",CPU_Copy,Range_Start" << std::endl;
		std::cout << "CPU_Copy_Wait_End," << get_cpu_offset(last.t_copy_wait_end)
				  << ",CPU_Copy,Range_End" << std::endl;
	}
	if (last.has_cpu_assist)
	{
		std::cout << "CPU_Assist_Start," << get_cpu_offset(last.t_cpu_assist_start)
				  << ",CPU_Assist,Range_Start" << std::endl;
		std::cout << "CPU_Assist_End," << get_cpu_offset(last.t_cpu_assist_end)
				  << ",CPU_Assist,Range_End" << std::endl;
	}

	std::cout << "GPU_Start_Flatten,0,GPU_Exec,Range_Start" << std::endl;
	std::cout << "GPU_End_Flatten," << last.flatten_us << ",GPU_Exec,Range_End" << std::endl;
	std::cout << "GPU_Start_Sort," << last.flatten_us << ",GPU_Exec,Range_Start" << std::endl;
	std::cout << "GPU_End_Sort," << (last.flatten_us + last.sort_us) << ",GPU_Exec,Range_End" << std::endl;
	std::cout << "GPU_Start_RLE," << (last.flatten_us + last.sort_us) << ",GPU_Exec,Range_Start" << std::endl;
	std::cout << "GPU_End_RLE," << (last.flatten_us + last.sort_us + last.rle_us) << ",GPU_Exec,Range_End" << std::endl;

	if (last.has_scan)
	{
		const double scan_start = last.flatten_us + last.sort_us + last.rle_us;
		std::cout << "GPU_Start_Scan," << scan_start << ",GPU_Exec,Range_Start" << std::endl;
		std::cout << "GPU_End_Scan," << (scan_start + last.scan_us) << ",GPU_Exec,Range_End" << std::endl;
	}
	if (last.has_filter)
	{
		std::cout << "GPU_Start_Filter," << last.gpu_offset_filter_start_us << ",GPU_Exec,Range_Start" << std::endl;
		std::cout << "GPU_End_Filter," << (last.gpu_offset_filter_start_us + last.filter_us)
				  << ",GPU_Exec,Range_End" << std::endl;
	}
	if (last.has_exec)
	{
		std::cout << "GPU_Start_Exec," << last.gpu_offset_exec_start_us << ",GPU_Exec,Range_Start" << std::endl;
		std::cout << "GPU_End_Exec," << (last.gpu_offset_exec_start_us + last.gpu_exec_us)
				  << ",GPU_Exec,Range_End" << std::endl;
	}

	std::cout << "Batch_End," << last.total_wall_us << ",Batch,Point" << std::endl;
}
#endif

void SUBStreamHandle::print_stats()
{
	auto print_percentiles = [](const std::vector<double> &samples, const char *label)
	{
		if (samples.empty())
			return;
		const size_t n = samples.size();
		const auto p50 = samples[static_cast<size_t>(0.50 * static_cast<double>(n - 1))];
		const auto p90 = samples[static_cast<size_t>(0.90 * static_cast<double>(n - 1))];
		const auto p99 = samples[static_cast<size_t>(0.99 * static_cast<double>(n - 1))];
		std::cout << "  [SUBStreamHandle] " << label << " Latency (us) -> P50: " << p50
				  << ", P90: " << p90
				  << ", P99: " << p99
				  << ", Max: " << samples.back() << std::endl;
	};

	if (batch_cnt_ > 0)
	{
		std::cout << "  [SUBStreamHandle] copy time cost: " << copy_time_ / batch_cnt_ << " μs" << std::endl;
		std::cout << "  [SUBStreamHandle] exec time cost: " << exec_time_ / batch_cnt_ << " μs" << std::endl;
		std::cout << "  [SUBStreamHandle] avg commit cnt: " << total_commit_cnt_ / batch_cnt_ << std::endl;
		std::cout << "  [SUBStreamHandle] avg abort cnt : " << total_abort_cnt_ / batch_cnt_ << std::endl;
	}
#ifdef SUBSTREAM_YCSB_BREAKDOWN
	if (batch_cnt_ > 0 && config_.benchmark == YCSB)
	{
		print_ycsb_breakdown();
	}
#endif
#if H2DB_SUBSTREAM_ENABLE_EVENT_STATS
	std::sort(time_exec.begin(), time_exec.end());
	std::sort(time_cpu_exec.begin(), time_cpu_exec.end());

	print_percentiles(time_exec, "exec");
	print_percentiles(time_cpu_exec, "cpu exec");

	if (batch_cnt_ > 0)
	{
		if (config_.benchmark == TPCC)
		{
			std::sort(time_flatten_cust.begin(), time_flatten_cust.end());
			std::sort(time_prepare_cust.begin(), time_prepare_cust.end());
			std::sort(time_exec_cust.begin(), time_exec_cust.end());
			print_percentiles(time_flatten_cust, "flatten cust");
			print_percentiles(time_prepare_cust, "prepare cust");
			print_percentiles(time_exec_cust, "exec cust");

			if (neworder_size_ > 0)
			{
				std::sort(time_flatten_stock.begin(), time_flatten_stock.end());
				std::sort(time_prepare_stock.begin(), time_prepare_stock.end());
				std::sort(time_exec_stock.begin(), time_exec_stock.end());
				print_percentiles(time_flatten_stock, "flatten stock");
				print_percentiles(time_prepare_stock, "prepare stock");
				print_percentiles(time_exec_stock, "exec stock");
			}
			PrintOverlapAnalysis(profile_history);
		}
		else
		{
		}
	}
#endif
}

void SUBStreamHandle::run(void *gpu_db_handle)
{
	auto start = std::chrono::high_resolution_clock::now();
	if (config_.benchmark == TPCC)
	{
		auto tpcc_db = static_cast<TPCCGPUDatabase *>(gpu_db_handle);
		CUDA_CHECK(cudaStreamSynchronize(copy_stream_));
		tpcc_async_gpu_process(tpcc_db);
	}
	else if (config_.benchmark == YCSB)
	{
		auto ycsb_db = static_cast<YCSBGPUDatabase *>(gpu_db_handle);
#if H2DB_YCSB_ENABLE_SHARD_MIGRATION_EXPERIMENT
		apply_ycsb_shard_migration(ycsb_db);
#else
		CUDA_CHECK(cudaStreamSynchronize(copy_stream_));
#endif
		ycsb_async_gpu_process(ycsb_db);
	}
	else
	{
	}
	// Count once per completed batch, including YCSB and validation-disabled runs.
	commit_cnt_ = batch_size_;
#if H2DB_SUBSTREAM_ENABLE_CUSTOMER_VALIDATION
	if (config_.benchmark == TPCC && payment_size_ > 0)
		commit_cnt_ = batch_size_ - *rejected_count_h_;
#endif
	abort_cnt_ = batch_size_ - commit_cnt_;
	total_commit_cnt_ += commit_cnt_;
	total_abort_cnt_ += abort_cnt_;

	auto stop = std::chrono::high_resolution_clock::now();
	exec_time_ += std::chrono::duration_cast<std::chrono::microseconds>(stop - start).count();
#if H2DB_SUBSTREAM_ENABLE_EVENT_STATS
	time_exec.push_back(std::chrono::duration_cast<std::chrono::microseconds>(stop - start).count());
#endif
	++batch_cnt_;
	clear_auxiliary_struct();
}

void SUBStreamHandle::get_results(uint32_t &commit_cnt, uint32_t &abort_cnt)
{
	commit_cnt = commit_cnt_;
	abort_cnt = abort_cnt_;
}

void SUBStreamHandle::clear_auxiliary_struct()
{
	if (config_.benchmark == TPCC)
	{
		CUDA_CHECK(cudaMemsetAsync(neworder_query_d_, 0,
								   neworder_size_ * sizeof(TPCC_Neworder_query), copy_stream_));
		CUDA_CHECK(cudaMemsetAsync(payment_query_d_, 0,
								   payment_size_ * sizeof(TPCC_Payment_query), copy_stream_));

#ifndef ENABLE_CPU
		CUDA_CHECK(cudaMemsetAsync(warehouse_counts_d_, 0,
								   batch_size_ * sizeof(uint32_t), copy_stream_));
		CUDA_CHECK(cudaMemsetAsync(warehouse_offsets_d_, 0,
								   batch_size_ * sizeof(uint32_t), copy_stream_));
		CUDA_CHECK(cudaMemsetAsync(warehouse_num_runs_d_out_, 0,
								   sizeof(uint32_t), copy_stream_));

		CUDA_CHECK(cudaMemsetAsync(district_counts_d_, 0,
								   batch_size_ * sizeof(uint32_t), copy_stream_));
		CUDA_CHECK(cudaMemsetAsync(district_offsets_d_, 0,
								   batch_size_ * sizeof(uint32_t), copy_stream_));
		CUDA_CHECK(cudaMemsetAsync(district_num_runs_d_out_, 0,
								   sizeof(uint32_t), copy_stream_));
#endif
		CUDA_CHECK(cudaMemsetAsync(customer_counts_d_, 0,
								   batch_size_ * sizeof(uint32_t), copy_stream_));
		CUDA_CHECK(cudaMemsetAsync(customer_offsets_d_, 0,
								   batch_size_ * sizeof(uint32_t), copy_stream_));
		CUDA_CHECK(cudaMemsetAsync(customer_num_runs_d_out_, 0,
								   sizeof(uint32_t), copy_stream_));

		CUDA_CHECK(cudaMemsetAsync(stock_counts_d_, 0,
								   neworder_size_ * 16 * sizeof(uint32_t), copy_stream_));
		CUDA_CHECK(cudaMemsetAsync(stock_offsets_d_, 0,
								   neworder_size_ * 16 * sizeof(uint32_t), copy_stream_));
		CUDA_CHECK(cudaMemsetAsync(stock_num_runs_d_out_, 0,
								   sizeof(uint32_t), copy_stream_));
	}
	else if (config_.benchmark == YCSB)
	{
		CUDA_CHECK(cudaMemsetAsync(ycsb_query_d_, 0,
								   batch_size_ * sizeof(YCSB_query), ycsb_stream_));
		CUDA_CHECK(cudaMemsetAsync(ycsb_update_keys_d_, 0,
								   batch_size_ * YCSB_REQ_PER_TXN * sizeof(uint32_t), ycsb_stream_));
		CUDA_CHECK(cudaMemsetAsync(ycsb_unique_keys_counts_out_d_, 0,
								   batch_size_ * YCSB_REQ_PER_TXN * sizeof(uint32_t), ycsb_stream_));
		CUDA_CHECK(cudaMemsetAsync(ycsb_offsets_d_, 0,
								   batch_size_ * YCSB_REQ_PER_TXN * sizeof(uint32_t), ycsb_stream_));
		CUDA_CHECK(cudaMemsetAsync(ycsb_num_unique_out_d_, 0,
								   sizeof(uint32_t), ycsb_stream_));
		CUDA_CHECK(cudaMemsetAsync(ycsb_unique_keys_counts_out_filter_d_, 0xff,
								   batch_size_ * YCSB_REQ_PER_TXN * sizeof(uint32_t), ycsb_stream_));
	}
	else
	{
	}
}

#if H2DB_SUBSTREAM_ENABLE_CUSTOMER_VALIDATION
void SUBStreamHandle::validate_tpcc_customer(TPCCGPUDatabase *tpcc_db)
{
	CUDA_CHECK(cudaStreamWaitEvent(customer_validate_stream_, customer_prepare_ready_, 0));
	if (batch_size_ > 0) {
		validate_customer_balance_kernel<<<(batch_size_ + 255) / 256, 256, 0,
			customer_validate_stream_>>>(
			customer_num_runs_d_out_, customer_update_keys_d_uni_,
			customer_counts_d_, customer_offsets_d_,
			customer_update_results_d_sorted_, tpcc_db->get_customer(),
			txn_valid_d_, rejected_count_d_, H2DB_SUBSTREAM_CUSTOMER_BALANCE_MIN);
		CUDA_CHECK(cudaGetLastError());
	}
	// Common path transfers only four bytes. Fetch the full mask only on rejection.
	CUDA_CHECK(cudaMemcpyAsync(rejected_count_h_, rejected_count_d_,
		sizeof(uint32_t), cudaMemcpyDeviceToHost, customer_validate_stream_));
}
#endif

void SUBStreamHandle::prepare_tpcc_kernel(TPCCGPUDatabase *tpcc_db)
{
#ifndef ENABLE_CPU
	cub::DeviceRadixSort::SortPairs(
		warehouse_sort_temp_storage_, warehouse_sort_temp_storage_bytes_,
		warehouse_update_keys_d_, warehouse_update_keys_d_sorted_,
		warehouse_update_results_d_, warehouse_update_results_d_sorted_,
		batch_size_, 0, sizeof(uint32_t) * 8, warehouse_stream_);
	cub::DeviceRadixSort::SortPairs(
		district_sort_temp_storage_, district_sort_temp_storage_bytes_,
		district_update_keys_d_, district_update_keys_d_sorted_,
		district_update_results_d_, district_update_results_d_sorted_,
		batch_size_, 0, sizeof(uint32_t) * 8, district_stream_);
#endif
#if H2DB_SUBSTREAM_ENABLE_EVENT_STATS
	current_profile.t_prepare_cust_start = std::chrono::high_resolution_clock::now();
	CUDA_CHECK(cudaEventRecord(start_prepare_cust, customer_stream_));
#endif
	cub::DeviceRadixSort::SortPairs(
		customer_sort_temp_storage_, customer_sort_temp_storage_bytes_,
		customer_update_keys_d_, customer_update_keys_d_sorted_,
		customer_update_results_d_, customer_update_results_d_sorted_,
		batch_size_, 0, sizeof(uint32_t) * 8, customer_stream_);
	if (neworder_size_ > 0)
	{
#if H2DB_SUBSTREAM_ENABLE_EVENT_STATS
		current_profile.t_prepare_stock_start = std::chrono::high_resolution_clock::now();
		CUDA_CHECK(cudaEventRecord(start_prepare_stock, stock_stream_));
#endif
		cub::DeviceRadixSort::SortPairs(
			stock_sort_temp_storage_, stock_sort_temp_storage_bytes_,
			stock_update_keys_d_, stock_update_keys_d_sorted_,
			stock_update_results_d_, stock_update_results_d_sorted_,
			neworder_size_ * 16, 0, sizeof(uint32_t) * 8, stock_stream_);
	}

	cub::ConstantInputIterator<uint32_t> constant_one(1);
#ifndef ENABLE_CPU
	cub::DeviceReduce::ReduceByKey(
		warehouse_reduce_temp_storage_, warehouse_reduce_temp_storage_bytes_,
		warehouse_update_keys_d_sorted_, warehouse_update_keys_d_uni_,
		constant_one, warehouse_counts_d_,
		warehouse_num_runs_d_out_,
		cub::Sum(), batch_size_, warehouse_stream_);
	cub::DeviceReduce::ReduceByKey(
		district_reduce_temp_storage_, district_reduce_temp_storage_bytes_,
		district_update_keys_d_sorted_, district_update_keys_d_uni_,
		constant_one, district_counts_d_,
		district_num_runs_d_out_,
		cub::Sum(), batch_size_, district_stream_);
#endif
	cub::DeviceReduce::ReduceByKey(
		customer_reduce_temp_storage_, customer_reduce_temp_storage_bytes_,
		customer_update_keys_d_sorted_, customer_update_keys_d_uni_,
		constant_one, customer_counts_d_,
		customer_num_runs_d_out_,
		cub::Sum(), batch_size_, customer_stream_);
	if (neworder_size_ > 0)
	{
		cub::DeviceReduce::ReduceByKey(
			stock_reduce_temp_storage_, stock_reduce_temp_storage_bytes_,
			stock_update_keys_d_sorted_, stock_update_keys_d_uni_,
			constant_one, stock_counts_d_,
			stock_num_runs_d_out_,
			cub::Sum(), neworder_size_ * 16, stock_stream_);
	}

#ifndef ENABLE_CPU
	cub::DeviceScan::ExclusiveSum(
		warehouse_scan_temp_storage_, warehouse_scan_temp_storage_bytes_,
		warehouse_counts_d_, warehouse_offsets_d_,
		batch_size_, warehouse_stream_);
	cub::DeviceScan::ExclusiveSum(
		district_scan_temp_storage_, district_scan_temp_storage_bytes_,
		district_counts_d_, district_offsets_d_,
		batch_size_, district_stream_);
#endif
	cub::DeviceScan::ExclusiveSum(
		customer_scan_temp_storage_, customer_scan_temp_storage_bytes_,
		customer_counts_d_, customer_offsets_d_,
		batch_size_, customer_stream_);
#if H2DB_SUBSTREAM_ENABLE_CUSTOMER_VALIDATION
	if (payment_size_ > 0)
		CUDA_CHECK(cudaEventRecord(customer_prepare_ready_, customer_stream_));
#endif
#if H2DB_SUBSTREAM_ENABLE_EVENT_STATS
	CUDA_CHECK(cudaEventRecord(stop_prepare_cust, customer_stream_));
#endif
	if (neworder_size_ > 0)
	{
		cub::DeviceScan::ExclusiveSum(
			stock_scan_temp_storage_, stock_scan_temp_storage_bytes_,
			stock_counts_d_, stock_offsets_d_,
			neworder_size_ * 16, stock_stream_);
#if H2DB_SUBSTREAM_ENABLE_EVENT_STATS
		CUDA_CHECK(cudaEventRecord(stop_prepare_stock, stock_stream_));
#endif
	}
#if H2DB_SUBSTREAM_ENABLE_CUSTOMER_VALIDATION
	if (payment_size_ > 0)
		validate_tpcc_customer(tpcc_db);
#else
	(void)tpcc_db;
#endif
}

void SUBStreamHandle::prepare_ycsb_kernel()
{
#ifndef ENABLE_CPU
	cub::DeviceRadixSort::SortPairs(
		ycsb_sort_temp_storage_, ycsb_sort_temp_storage_bytes_,
		ycsb_update_keys_d_, ycsb_update_keys_d_sorted_,
		ycsb_update_results_d_, ycsb_update_results_d_sorted_,
		batch_size_ * YCSB_REQ_PER_TXN, 0, sizeof(uint32_t) * 8, ycsb_stream_);
#ifdef SUBSTREAM_YCSB_BREAKDOWN
	CUDA_CHECK(cudaEventRecord(ycsb_profile_sort_end_, ycsb_stream_));
#endif

	cub::DeviceRunLengthEncode::Encode(
		ycsb_encode_temp_storage_, ycsb_encode_temp_storage_bytes_,
		ycsb_update_keys_d_sorted_, ycsb_unique_keys_out_d_,
		ycsb_unique_keys_counts_out_d_, ycsb_num_unique_out_d_,
		batch_size_ * YCSB_REQ_PER_TXN, ycsb_stream_);
#ifdef SUBSTREAM_YCSB_BREAKDOWN
	CUDA_CHECK(cudaEventRecord(ycsb_profile_rle_end_, ycsb_stream_));
#endif

	cub::DeviceScan::ExclusiveSum(
		ycsb_scan_temp_storage_, ycsb_scan_temp_storage_bytes_,
		ycsb_unique_keys_counts_out_d_, ycsb_offsets_d_,
		batch_size_ * YCSB_REQ_PER_TXN, ycsb_stream_);
#ifdef SUBSTREAM_YCSB_BREAKDOWN
	CUDA_CHECK(cudaEventRecord(ycsb_profile_scan_end_, ycsb_stream_));
	current_ycsb_profile_.has_scan = true;
#endif
#endif
#ifdef ENABLE_CPU
	CUDA_CHECK(cudaStreamSynchronize(ycsb_stream_));
#ifdef SUBSTREAM_YCSB_BREAKDOWN
	current_ycsb_profile_.num_unique = ycsb_num_unique_out_h_[0];
#endif
	CUDA_CHECK(cudaMemcpyAsync(ycsb_unique_keys_out_h_, ycsb_unique_keys_out_d_,
							   ycsb_num_unique_out_h_[0] * sizeof(uint32_t), cudaMemcpyDeviceToHost, copy_stream_));
	CUDA_CHECK(cudaMemcpyAsync(ycsb_unique_keys_counts_out_h_, ycsb_unique_keys_counts_out_d_,
							   ycsb_num_unique_out_h_[0] * sizeof(uint32_t), cudaMemcpyDeviceToHost, copy_stream_));
	CUDA_CHECK(cudaMemcpyAsync(ycsb_unique_keys_counts_out_filter_h_, ycsb_unique_keys_counts_out_filter_d_,
							   ycsb_num_unique_out_h_[0] * sizeof(uint32_t), cudaMemcpyDeviceToHost, copy_stream_));
	CUDA_CHECK(cudaMemcpyAsync(ycsb_update_results_h_sorted_, ycsb_update_results_d_sorted_,
							   batch_size_ * YCSB_REQ_PER_TXN * sizeof(SUBStream_ycsb_update_tuple),
							   cudaMemcpyDeviceToHost, copy_stream_));
#endif
}

void SUBStreamHandle::tpcc_async_cpu_process(TPCCGPUDatabase *tpcc_db)
{
#if H2DB_SUBSTREAM_ENABLE_CUSTOMER_VALIDATION
	if (payment_size_ > 0 && *rejected_count_h_ > 0) {
		tpcc_async_cpu_process_impl<true>(tpcc_db);
		return;
	}
#endif
	tpcc_async_cpu_process_impl<false>(tpcc_db);
}

template <bool Filter>
void SUBStreamHandle::tpcc_async_cpu_process_impl(TPCCGPUDatabase *tpcc_db)
{
#if H2DB_SUBSTREAM_ENABLE_SERIALIZATION
#if H2DB_SUBSTREAM_ENABLE_EVENT_STATS
	auto start = std::chrono::high_resolution_clock::now();
#endif

#ifdef ENABLE_CPU
	auto i = 0, j = 0;
	auto tbl_warehouse = tpcc_db->get_warehouse_cpu();
	auto tbl_district = tpcc_db->get_district_cpu();
	for (; i < neworder_size_ && j < payment_size_;)
	{
		auto neworder = neworder_query_h_[i];
		auto payment = payment_query_h_[j];
		if (neworder.txn_id < payment.txn_id)
		{
			auto w_id = neworder.no_w_id - 1;
			auto d_id = neworder.no_d_id - 1;
			volatile auto w_tax = tbl_warehouse[w_id].W_TAX;
			volatile auto d_tax = tbl_district[w_id * DIST_PER_WH + d_id].D_TAX;
			++i;
		}
		else
		{
			auto w_id = payment.p_w_id - 1;
			auto d_id = payment.p_d_id - 1;
			auto h_amount = payment.p_h_amount;
#if H2DB_SUBSTREAM_ENABLE_CUSTOMER_VALIDATION
			if (substream_txn_valid<Filter>(txn_valid_h_, payment.txn_id))
			{
#endif
				tbl_warehouse[w_id].W_YTD += h_amount;
				tbl_district[w_id * DIST_PER_WH + d_id].D_YTD += h_amount;
#if H2DB_SUBSTREAM_ENABLE_CUSTOMER_VALIDATION
			}
#endif
			++j;
		}
	}
	for (; i < neworder_size_; ++i)
	{
		auto neworder = neworder_query_h_[i];
		auto w_id = neworder.no_w_id - 1;
		auto d_id = neworder.no_d_id - 1;
		volatile auto w_tax = tbl_warehouse[w_id].W_TAX;
		volatile auto d_tax = tbl_district[w_id * DIST_PER_WH + d_id].D_TAX;
	}
	for (; j < payment_size_; ++j)
	{
		auto payment = payment_query_h_[j];
		auto w_id = payment.p_w_id - 1;
		auto d_id = payment.p_d_id - 1;
		auto h_amount = payment.p_h_amount;
#if H2DB_SUBSTREAM_ENABLE_CUSTOMER_VALIDATION
		if (substream_txn_valid<Filter>(txn_valid_h_, payment.txn_id))
		{
#endif
			tbl_warehouse[w_id].W_YTD += h_amount;
			tbl_district[w_id * DIST_PER_WH + d_id].D_YTD += h_amount;
#if H2DB_SUBSTREAM_ENABLE_CUSTOMER_VALIDATION
		}
#endif
	}
#endif

#if H2DB_SUBSTREAM_ENABLE_EVENT_STATS
	auto stop = std::chrono::high_resolution_clock::now();
	auto dur = std::chrono::duration_cast<std::chrono::microseconds>(stop - start);
	time_cpu_exec.push_back(dur.count());
#endif
#endif
#if !H2DB_SUBSTREAM_ENABLE_SERIALIZATION
#if H2DB_SUBSTREAM_ENABLE_EVENT_STATS
	auto start = std::chrono::high_resolution_clock::now();
#endif

#ifdef ENABLE_CPU
	auto tbl_warehouse = tpcc_db->get_warehouse_cpu();
	auto tbl_district = tpcc_db->get_district_cpu();

	const uint32_t hw_threads = default_cpu_worker_count();
	const uint32_t warehouse_threads = std::min<uint32_t>(
		static_cast<uint32_t>(tbl_warehouse_size_), std::max<uint32_t>(1, hw_threads / 2));
	const uint32_t district_threads = std::min<uint32_t>(
		static_cast<uint32_t>(tbl_district_size_), std::max<uint32_t>(1, hw_threads - warehouse_threads));

	auto warehouse_worker = [&](uint32_t row_begin, uint32_t row_end)
	{
		for (uint32_t i = 0; i < neworder_size_; ++i)
		{
			const auto &neworder = neworder_query_h_[i];
			const uint32_t w_id = neworder.no_w_id - 1;
			if (w_id < row_begin || w_id >= row_end)
			{
				continue;
			}
			volatile auto w_tax = tbl_warehouse[w_id].W_TAX;
			(void)w_tax;
		}
		for (uint32_t j = 0; j < payment_size_; ++j)
		{
			const auto &payment = payment_query_h_[j];
			const uint32_t w_id = payment.p_w_id - 1;
			if (w_id < row_begin || w_id >= row_end)
			{
				continue;
			}
#if H2DB_SUBSTREAM_ENABLE_CUSTOMER_VALIDATION
			if (substream_txn_valid<Filter>(txn_valid_h_, payment.txn_id))
#endif
			tbl_warehouse[w_id].W_YTD += payment.p_h_amount;
		}
	};

	auto district_worker = [&](uint32_t row_begin, uint32_t row_end)
	{
		for (uint32_t i = 0; i < neworder_size_; ++i)
		{
			const auto &neworder = neworder_query_h_[i];
			const uint32_t w_id = neworder.no_w_id - 1;
			const uint32_t d_id = neworder.no_d_id - 1;
			const uint32_t row_id = w_id * DIST_PER_WH + d_id;
			if (row_id < row_begin || row_id >= row_end)
			{
				continue;
			}
			volatile auto d_tax = tbl_district[row_id].D_TAX;
			(void)d_tax;
		}
		for (uint32_t j = 0; j < payment_size_; ++j)
		{
			const auto &payment = payment_query_h_[j];
			const uint32_t w_id = payment.p_w_id - 1;
			const uint32_t d_id = payment.p_d_id - 1;
			const uint32_t row_id = w_id * DIST_PER_WH + d_id;
			if (row_id < row_begin || row_id >= row_end)
			{
				continue;
			}
#if H2DB_SUBSTREAM_ENABLE_CUSTOMER_VALIDATION
			if (substream_txn_valid<Filter>(txn_valid_h_, payment.txn_id))
#endif
			tbl_district[row_id].D_YTD += payment.p_h_amount;
		}
	};

	std::thread warehouse_launcher([&]()
								   { launch_segmented_threads(static_cast<uint32_t>(tbl_warehouse_size_),
															  warehouse_threads, warehouse_worker); });
	std::thread district_launcher([&]()
								  { launch_segmented_threads(static_cast<uint32_t>(tbl_district_size_),
															 district_threads, district_worker); });
	warehouse_launcher.join();
	district_launcher.join();
#endif

#if H2DB_SUBSTREAM_ENABLE_EVENT_STATS
	auto stop = std::chrono::high_resolution_clock::now();
	auto dur = std::chrono::duration_cast<std::chrono::microseconds>(stop - start);
	time_cpu_exec.push_back(dur.count());
#endif

#endif
}

void SUBStreamHandle::tpcc_async_gpu_process(TPCCGPUDatabase *tpcc_db)
{
#ifndef ENABLE_CPU
	flatten_warehouse_updates_kernel<<<(batch_size_ + 255) / 256, 256, 0, warehouse_stream_>>>(
		neworder_size_, payment_size_,
		neworder_query_d_, payment_query_d_,
		neworder_results_d_, payment_results_d_,
		txn_aux_d_, warehouse_update_keys_d_,
		warehouse_update_results_d_);
	flatten_district_updates_kernel<<<(batch_size_ + 255) / 256, 256, 0, district_stream_>>>(
		neworder_size_, payment_size_,
		neworder_query_d_, payment_query_d_,
		neworder_results_d_, payment_results_d_,
		txn_aux_d_, district_update_keys_d_,
		district_update_results_d_);
#endif

#if H2DB_SUBSTREAM_ENABLE_EVENT_STATS
	current_profile.t_flatten_cust_start = std::chrono::high_resolution_clock::now();
	CUDA_CHECK(cudaEventRecord(start_flatten_cust, customer_stream_));
#endif
	flatten_customer_updates_kernel<<<(batch_size_ + 255) / 256, 256, 0, customer_stream_>>>(
		neworder_size_, payment_size_,
		neworder_query_d_, payment_query_d_,
		neworder_results_d_, payment_results_d_,
		txn_aux_d_, customer_update_keys_d_,
		customer_update_results_d_, tpcc_db->get_customer_clast_index()
#if H2DB_SUBSTREAM_ENABLE_CUSTOMER_VALIDATION
		, rejected_count_d_
#endif
	);
#if H2DB_SUBSTREAM_ENABLE_EVENT_STATS
	CUDA_CHECK(cudaEventRecord(stop_flatten_cust, customer_stream_));
#endif
	if (neworder_size_ > 0)
	{
#if H2DB_SUBSTREAM_ENABLE_EVENT_STATS
		current_profile.t_flatten_stock_start = std::chrono::high_resolution_clock::now();
		CUDA_CHECK(cudaEventRecord(start_flatten_stock, stock_stream_));
#endif
		flatten_stock_updates_kernel<<<(neworder_size_ * 16 + 255) / 256, 256, 0, stock_stream_>>>(
			neworder_size_, payment_size_,
			neworder_query_d_, payment_query_d_,
			neworder_results_d_, payment_results_d_,
			txn_aux_d_, stock_update_keys_d_,
			stock_update_results_d_, tpcc_db->get_item());
#if H2DB_SUBSTREAM_ENABLE_EVENT_STATS
		CUDA_CHECK(cudaEventRecord(stop_flatten_stock, stock_stream_));
#endif
	}

	prepare_tpcc_kernel(tpcc_db);
#if H2DB_SUBSTREAM_ENABLE_CUSTOMER_VALIDATION
	// Freeze the decisions before any CPU/GPU writes; runs share the TPCC lock.
	if (payment_size_ > 0) {
		CUDA_CHECK(cudaStreamSynchronize(customer_validate_stream_));
		if (*rejected_count_h_ > 0) {
			CUDA_CHECK(cudaMemcpyAsync(txn_valid_h_, txn_valid_d_,
				batch_size_ * sizeof(uint8_t), cudaMemcpyDeviceToHost, customer_validate_stream_));
			CUDA_CHECK(cudaStreamSynchronize(customer_validate_stream_));
		}
	}
#endif

	auto launch_updates = [&](auto filter_tag) {
		constexpr bool Filter = decltype(filter_tag)::value;
#if H2DB_SUBSTREAM_ENABLE_CUSTOMER_VALIDATION
		const uint8_t *commit_mask = Filter ? txn_valid_d_ : nullptr;
#endif

#ifndef ENABLE_CPU
		SUBStream_execute_warehouse_kernel<Filter><<<(batch_size_ + 255) / 256, 256, 0, warehouse_stream_>>>(
			warehouse_num_runs_d_out_, warehouse_update_keys_d_uni_,
			warehouse_counts_d_, warehouse_offsets_d_,
			warehouse_update_results_d_sorted_, tpcc_db->get_warehouse()
#if H2DB_SUBSTREAM_ENABLE_CUSTOMER_VALIDATION
			, commit_mask
#endif
		);
		SUBStream_execute_district_kernel<Filter><<<(batch_size_ + 255) / 256, 256, 0, district_stream_>>>(
			district_num_runs_d_out_, district_update_keys_d_uni_,
			district_counts_d_, district_offsets_d_,
			district_update_results_d_sorted_, tpcc_db->get_district()
#if H2DB_SUBSTREAM_ENABLE_CUSTOMER_VALIDATION
			, commit_mask
#endif
		);
#endif

#if H2DB_SUBSTREAM_ENABLE_EVENT_STATS
		current_profile.t_exec_cust_start = std::chrono::high_resolution_clock::now();
		CUDA_CHECK(cudaEventRecord(start_exec_cust, customer_stream_));
#endif
		SUBStream_execute_customer_kernel<Filter><<<(batch_size_ + 255) / 256, 256, 0, customer_stream_>>>(
			customer_num_runs_d_out_, customer_update_keys_d_uni_,
			customer_counts_d_, customer_offsets_d_,
			customer_update_results_d_sorted_, tpcc_db->get_customer()
#if H2DB_SUBSTREAM_ENABLE_CUSTOMER_VALIDATION
			, commit_mask
#endif
		);
#if H2DB_SUBSTREAM_ENABLE_EVENT_STATS
		CUDA_CHECK(cudaEventRecord(stop_exec_cust, customer_stream_));
#endif
		if (neworder_size_ > 0)
		{
#if H2DB_SUBSTREAM_ENABLE_EVENT_STATS
			current_profile.t_exec_stock_start = std::chrono::high_resolution_clock::now();
			CUDA_CHECK(cudaEventRecord(start_exec_stock, stock_stream_));
#endif

			SUBStream_execute_stock_kernel<<<(neworder_size_ * 16 + 255) / 256, 256, 0, stock_stream_>>>(
				stock_num_runs_d_out_, stock_update_keys_d_uni_,
				stock_counts_d_, stock_offsets_d_,
				stock_update_results_d_sorted_, tpcc_db->get_stock()
			);

#if H2DB_SUBSTREAM_ENABLE_EVENT_STATS
			CUDA_CHECK(cudaEventRecord(stop_exec_stock, stock_stream_));
#endif
		}

	};
#if H2DB_SUBSTREAM_ENABLE_CUSTOMER_VALIDATION
	if (payment_size_ > 0 && *rejected_count_h_ > 0)
		launch_updates(std::true_type{});
	else
#endif
		launch_updates(std::false_type{});

#if H2DB_SUBSTREAM_ENABLE_EVENT_STATS
	current_profile.t_cpu_active_start = std::chrono::high_resolution_clock::now();
#endif

#ifndef ENABLE_OVERLAP
#ifndef ENABLE_CPU
	CUDA_CHECK(cudaStreamSynchronize(warehouse_stream_));
	CUDA_CHECK(cudaStreamSynchronize(district_stream_));
#endif
	CUDA_CHECK(cudaStreamSynchronize(customer_stream_));
	CUDA_CHECK(cudaStreamSynchronize(stock_stream_));
#endif

	tpcc_async_cpu_process(tpcc_db);

#if H2DB_SUBSTREAM_ENABLE_EVENT_STATS
	current_profile.t_cpu_active_end = std::chrono::high_resolution_clock::now();
#endif

#ifndef ENABLE_CPU
	CUDA_CHECK(cudaStreamSynchronize(warehouse_stream_));
	CUDA_CHECK(cudaStreamSynchronize(district_stream_));
#endif
	CUDA_CHECK(cudaStreamSynchronize(customer_stream_));
	CUDA_CHECK(cudaStreamSynchronize(stock_stream_));

#if H2DB_SUBSTREAM_ENABLE_EVENT_STATS
	current_profile.t_sync_end = std::chrono::high_resolution_clock::now();

	float temp_ms = 0.0f;

	cudaEventElapsedTime(&temp_ms, start_flatten_cust, stop_flatten_cust);
	time_flatten_cust.push_back(temp_ms * 1000.0);
	current_profile.gpu_flatten_cust = temp_ms * 1000.0;

	cudaEventElapsedTime(&temp_ms, start_prepare_cust, stop_prepare_cust);
	time_prepare_cust.push_back(temp_ms * 1000.0);
	current_profile.gpu_prepare_cust = temp_ms * 1000.0;

	cudaEventElapsedTime(&temp_ms, start_exec_cust, stop_exec_cust);
	time_exec_cust.push_back(temp_ms * 1000.0);
	current_profile.gpu_exec_cust = temp_ms * 1000.0;

	if (neworder_size_ > 0)
	{
		cudaEventElapsedTime(&temp_ms, start_flatten_stock, stop_flatten_stock);
		time_flatten_stock.push_back(temp_ms * 1000.0);
		current_profile.gpu_flatten_stock = temp_ms * 1000.0;

		cudaEventElapsedTime(&temp_ms, start_prepare_stock, stop_prepare_stock);
		time_prepare_stock.push_back(temp_ms * 1000.0);
		current_profile.gpu_prepare_stock = temp_ms * 1000.0;

		cudaEventElapsedTime(&temp_ms, start_exec_stock, stop_exec_stock);
		time_exec_stock.push_back(temp_ms * 1000.0);
		current_profile.gpu_exec_stock = temp_ms * 1000.0;
	}

	current_profile.gpu_offset_start_flatten_cust = 0.0f;

	// Cust Prepare 的开始时间
	cudaEventElapsedTime(&temp_ms, start_flatten_cust, start_prepare_cust);
	current_profile.gpu_offset_start_prepare_cust = temp_ms * 1000.0;

	// Cust Exec 的开始时间
	cudaEventElapsedTime(&temp_ms, start_flatten_cust, start_exec_cust);
	current_profile.gpu_offset_start_exec_cust = temp_ms * 1000.0;

	if (neworder_size_ > 0)
	{
		// Stock Flatten 的开始时间 (可以看出两个流是否并行)
		cudaEventElapsedTime(&temp_ms, start_flatten_cust, start_flatten_stock);
		current_profile.gpu_offset_start_flatten_stock = temp_ms * 1000.0;

		// Stock Prepare 的开始时间
		cudaEventElapsedTime(&temp_ms, start_flatten_cust, start_prepare_stock);
		current_profile.gpu_offset_start_prepare_stock = temp_ms * 1000.0;

		// Stock Exec 的开始时间
		cudaEventElapsedTime(&temp_ms, start_flatten_cust, start_exec_stock);
		current_profile.gpu_offset_start_exec_stock = temp_ms * 1000.0;
	}

	profile_history.push_back(current_profile);
#endif
}

void SUBStreamHandle::ycsb_async_cpu_process(YCSBGPUDatabase *ycsb_db)
{
#if H2DB_SUBSTREAM_ENABLE_SERIALIZATION
#ifdef ENABLE_CPU
#ifdef SUBSTREAM_YCSB_BREAKDOWN
	current_ycsb_profile_.has_copy_wait = true;
	current_ycsb_profile_.t_copy_wait_start = std::chrono::high_resolution_clock::now();
#endif
	CUDA_CHECK(cudaStreamSynchronize(copy_stream_));
#ifdef SUBSTREAM_YCSB_BREAKDOWN
	current_ycsb_profile_.t_copy_wait_end = std::chrono::high_resolution_clock::now();
	current_ycsb_profile_.copy_wait_us += static_cast<double>(
		std::chrono::duration_cast<std::chrono::microseconds>(
			current_ycsb_profile_.t_copy_wait_end - current_ycsb_profile_.t_copy_wait_start)
			.count());
	current_ycsb_profile_.num_unique = ycsb_num_unique_out_h_[0];
	current_ycsb_profile_.has_cpu_assist = true;
	current_ycsb_profile_.t_cpu_assist_start = std::chrono::high_resolution_clock::now();
	uint32_t offloaded_hot_keys = 0;
	uint32_t offloaded_accesses = 0;
#endif
	auto offset = 0;
	for (auto i = 0; i < ycsb_num_unique_out_h_[0]; ++i)
	{
		auto filter_count = ycsb_unique_keys_counts_out_filter_h_[i];
		auto real_count = ycsb_unique_keys_counts_out_h_[i];
#if !H2DB_YCSB_ENABLE_SHARD_MIGRATION_EXPERIMENT || H2DB_YCSB_MIGRATION_FULL_ROWS
		if (filter_count != 0)
		{
			offset += real_count;
			continue;
		}
#endif
#ifdef SUBSTREAM_YCSB_BREAKDOWN
		if (filter_count == 0) {
			++offloaded_hot_keys;
			offloaded_accesses += real_count;
		}
#endif
		auto key = ycsb_unique_keys_out_h_[i];
#if H2DB_YCSB_ENABLE_SHARD_MIGRATION_EXPERIMENT && !H2DB_YCSB_MIGRATION_FULL_ROWS
		// Stable radix sort preserves the original request/transaction order.
		// Only the final accepted result is observable in the committed executor.
		for (uint32_t j = real_count; j > 0; --j) {
			const auto txn_id = ycsb_update_results_h_sorted_[offset + j - 1].txn_id;
			ycsb_db->record_shard_version(key, txn_id);
			break;
		}
		offset += real_count;
#else
		for (auto j = 0; j < real_count; ++j)
		{
			auto txn_id = ycsb_update_results_h_sorted_[offset++].txn_id;
			ycsb_db->get_ycsb_cpu()[key].txn_id = txn_id;
		}
#endif
	}
#ifdef SUBSTREAM_YCSB_BREAKDOWN
	current_ycsb_profile_.t_cpu_assist_end = std::chrono::high_resolution_clock::now();
	current_ycsb_profile_.cpu_assist_us += static_cast<double>(
		std::chrono::duration_cast<std::chrono::microseconds>(
			current_ycsb_profile_.t_cpu_assist_end - current_ycsb_profile_.t_cpu_assist_start)
			.count());
	current_ycsb_profile_.offloaded_hot_keys = offloaded_hot_keys;
	current_ycsb_profile_.offloaded_accesses = offloaded_accesses;
#endif
#endif
#endif

#if !H2DB_SUBSTREAM_ENABLE_SERIALIZATION
#ifdef ENABLE_CPU
#ifdef SUBSTREAM_YCSB_BREAKDOWN
	current_ycsb_profile_.has_copy_wait = true;
	current_ycsb_profile_.t_copy_wait_start = std::chrono::high_resolution_clock::now();
#endif
	CUDA_CHECK(cudaStreamSynchronize(copy_stream_));
#ifdef SUBSTREAM_YCSB_BREAKDOWN
	current_ycsb_profile_.t_copy_wait_end = std::chrono::high_resolution_clock::now();
	current_ycsb_profile_.copy_wait_us += static_cast<double>(
		std::chrono::duration_cast<std::chrono::microseconds>(
			current_ycsb_profile_.t_copy_wait_end - current_ycsb_profile_.t_copy_wait_start)
			.count());
	current_ycsb_profile_.num_unique = ycsb_num_unique_out_h_[0];
	current_ycsb_profile_.has_cpu_assist = true;
	current_ycsb_profile_.t_cpu_assist_start = std::chrono::high_resolution_clock::now();
	uint32_t offloaded_hot_keys = 0;
	uint32_t offloaded_accesses = 0;
#endif

	const uint32_t worker_count = std::min<uint32_t>(
		static_cast<uint32_t>(tbl_ycsb_size), default_cpu_worker_count());
	auto *tbl_ycsb = ycsb_db->get_ycsb_cpu();

	launch_segmented_threads(static_cast<uint32_t>(tbl_ycsb_size), worker_count,
							 [&](uint32_t row_begin, uint32_t row_end)
							 {
								 uint32_t offset = 0;
								 for (uint32_t i = 0; i < ycsb_num_unique_out_h_[0]; ++i)
								 {
									 const uint32_t filter_count = ycsb_unique_keys_counts_out_filter_h_[i];
									 const uint32_t real_count = ycsb_unique_keys_counts_out_h_[i];
									 const uint32_t key = ycsb_unique_keys_out_h_[i];
									 const bool is_hot_key = filter_count == 0;
									 const bool in_range = key >= row_begin && key < row_end;

#ifdef SUBSTREAM_YCSB_BREAKDOWN
									 if (is_hot_key && row_begin == 0)
									 {
										 ++offloaded_hot_keys;
										 offloaded_accesses += real_count;
									 }
#endif

#if H2DB_YCSB_ENABLE_SHARD_MIGRATION_EXPERIMENT && !H2DB_YCSB_MIGRATION_FULL_ROWS
									 // Mirror cold GPU-owned keys as well, matching the serial path.
									 if (!in_range)
#else
									 if (!is_hot_key || !in_range)
#endif
									 {
										 offset += real_count;
										 continue;
									 }

									 for (uint32_t j = 0; j < real_count; ++j)
									 {
										 const uint32_t txn_id = ycsb_update_results_h_sorted_[offset++].txn_id;
#if H2DB_YCSB_ENABLE_SHARD_MIGRATION_EXPERIMENT && !H2DB_YCSB_MIGRATION_FULL_ROWS
										 ycsb_db->record_shard_version(key, txn_id);
#else
										 tbl_ycsb[key].txn_id = txn_id;
#endif
									 }
								 }
							 });

#ifdef SUBSTREAM_YCSB_BREAKDOWN
	current_ycsb_profile_.t_cpu_assist_end = std::chrono::high_resolution_clock::now();
	current_ycsb_profile_.cpu_assist_us += static_cast<double>(
		std::chrono::duration_cast<std::chrono::microseconds>(
			current_ycsb_profile_.t_cpu_assist_end - current_ycsb_profile_.t_cpu_assist_start)
			.count());
	current_ycsb_profile_.offloaded_hot_keys = offloaded_hot_keys;
	current_ycsb_profile_.offloaded_accesses = offloaded_accesses;
#endif
#endif

#endif
}

void SUBStreamHandle::ycsb_async_gpu_process(YCSBGPUDatabase *ycsb_db)
{
#ifndef ENABLE_CPU
#ifdef SUBSTREAM_YCSB_BREAKDOWN
	current_ycsb_profile_.t_batch_start = std::chrono::high_resolution_clock::now();
	current_ycsb_profile_.has_batch_start = true;
	CUDA_CHECK(cudaEventRecord(ycsb_profile_stage_start_, ycsb_stream_));
#endif
	flatten_ycsb_updates_kernel<<<(batch_size_ * YCSB_REQ_PER_TXN + 255) / 256, 256, 0, ycsb_stream_>>>(
		batch_size_ * YCSB_REQ_PER_TXN,
		ycsb_query_d_,
		ycsb_results_d_,
		txn_aux_d_, ycsb_update_keys_d_,
		ycsb_update_results_d_);
#ifdef SUBSTREAM_YCSB_BREAKDOWN
	CUDA_CHECK(cudaEventRecord(ycsb_profile_flatten_end_, ycsb_stream_));
#endif
#endif
	prepare_ycsb_kernel();

#ifdef SUBSTREAM_YCSB_BREAKDOWN
	current_ycsb_profile_.t_gpu_exec_launch = std::chrono::high_resolution_clock::now();
	current_ycsb_profile_.has_gpu_exec_launch = true;
	CUDA_CHECK(cudaEventRecord(ycsb_profile_exec_start_, ycsb_stream_));
#endif
#if H2DB_YCSB_ENABLE_OOC_EXPERIMENT
    bool gpu_work = true;
    if (ycsb_db->ooc_active()) {
        // Finish import-time mask copies before replacing both CPU and GPU masks.
        CUDA_CHECK(cudaStreamSynchronize(copy_stream_));
        std::vector<uint32_t> cold_shards;
        for (uint32_t i = 0; i < ycsb_num_unique_out_h_[0]; ++i) {
            const auto shard = ycsb_unique_keys_out_h_[i] / H2DB_YCSB_MIGRATION_SHARD_ROWS;
            if (!ycsb_shard_target_[shard] &&
                (cold_shards.empty() || cold_shards.back() != shard)) cold_shards.push_back(shard);
        }
        // One placement phase under the shared database lock. No more transfers
        // or replacements are allowed after CPU/GPU execution starts.
        ycsb_db->ooc_prepare_batch(cold_shards);
        gpu_work = false;
        for (uint32_t i = 0; i < ycsb_num_unique_out_h_[0]; ++i) {
            const auto shard = ycsb_unique_keys_out_h_[i] / H2DB_YCSB_MIGRATION_SHARD_ROWS;
            const bool cold = !ycsb_shard_target_[shard];
            const bool on_gpu = cold && ycsb_db->ooc_cache->slot[shard] >= 0;
            ycsb_unique_keys_counts_out_filter_h_[i] = on_gpu ? 0xffffffffu : 0u;
            gpu_work |= on_gpu;
            if (on_gpu) ycsb_db->ooc_gpu_requests += ycsb_unique_keys_counts_out_h_[i];
            else if (cold) ycsb_db->ooc_fallback_requests += ycsb_unique_keys_counts_out_h_[i];
            else ycsb_db->ooc_hot_requests += ycsb_unique_keys_counts_out_h_[i];
        }
        CUDA_CHECK(cudaMemcpyAsync(ycsb_unique_keys_counts_out_filter_d_,
            ycsb_unique_keys_counts_out_filter_h_, ycsb_num_unique_out_h_[0] * sizeof(uint32_t),
            cudaMemcpyHostToDevice, ycsb_stream_));
        ycsb_db->ooc_gpu_batches += gpu_work;
    }
    if (gpu_work) {
#endif
	SUBStream_execute_ycsb_kernel<<<(batch_size_ * YCSB_REQ_PER_TXN + 255) / 256, 256, 0, ycsb_stream_>>>(
		ycsb_num_unique_out_d_, ycsb_unique_keys_out_d_,
		ycsb_unique_keys_counts_out_d_, ycsb_unique_keys_counts_out_filter_d_,
		ycsb_offsets_d_,
		ycsb_update_results_d_sorted_, ycsb_db->get_ycsb()
#if H2DB_YCSB_ENABLE_OOC_EXPERIMENT
        , ycsb_db->ooc_slots_d
#endif
	);
    CUDA_CHECK(cudaGetLastError());
#if H2DB_YCSB_ENABLE_OOC_EXPERIMENT
    } // at most one GPU execution for this batch
#endif
#ifdef SUBSTREAM_YCSB_BREAKDOWN
	CUDA_CHECK(cudaEventRecord(ycsb_profile_exec_end_, ycsb_stream_));
	current_ycsb_profile_.has_exec = true;
#endif

#ifndef ENABLE_OVERLAP
#ifdef SUBSTREAM_YCSB_BREAKDOWN
	{
		auto sync_start = std::chrono::high_resolution_clock::now();
#endif
		CUDA_CHECK(cudaStreamSynchronize(ycsb_stream_));
#ifdef SUBSTREAM_YCSB_BREAKDOWN
		current_ycsb_profile_.sync_us += static_cast<double>(
			std::chrono::duration_cast<std::chrono::microseconds>(
				std::chrono::high_resolution_clock::now() - sync_start)
				.count());
	}
#endif
#endif

	ycsb_async_cpu_process(ycsb_db);

#ifdef SUBSTREAM_YCSB_BREAKDOWN
	{
		auto sync_start = std::chrono::high_resolution_clock::now();
#endif
		CUDA_CHECK(cudaStreamSynchronize(ycsb_stream_));
#ifdef SUBSTREAM_YCSB_BREAKDOWN
		current_ycsb_profile_.sync_us += static_cast<double>(
			std::chrono::duration_cast<std::chrono::microseconds>(
				std::chrono::high_resolution_clock::now() - sync_start)
				.count());
	}
	current_ycsb_profile_.t_batch_end = std::chrono::high_resolution_clock::now();
	finalize_ycsb_breakdown();
#endif
}

#if H2DB_YCSB_ENABLE_SHARD_MIGRATION_EXPERIMENT
// Import phase: depends only on this handle's batch, never on shared ownership.
// Queue target classification and metadata copy without waiting for execution rights.
void SUBStreamHandle::plan_ycsb_shard_targets()
{
	CUDA_CHECK(cudaMemsetAsync(ycsb_shard_target_d_, 0, ycsb_shard_count_ * sizeof(uint32_t), ycsb_stream_));
	classify_ycsb_shards<<<(batch_size_ * YCSB_REQ_PER_TXN + 255) / 256, 256, 0, ycsb_stream_>>>(
		ycsb_num_unique_out_d_, ycsb_unique_keys_out_d_, ycsb_unique_keys_counts_out_d_,
		ycsb_offsets_d_, ycsb_update_results_d_sorted_, ycsb_shard_target_d_);
	CUDA_CHECK(cudaGetLastError());
	CUDA_CHECK(cudaMemcpyAsync(ycsb_shard_target_, ycsb_shard_target_d_,
		ycsb_shard_count_ * sizeof(uint32_t), cudaMemcpyDeviceToHost, ycsb_stream_));
	mask_ycsb_shard_kernel<<<(batch_size_ * YCSB_REQ_PER_TXN + 255) / 256, 256, 0, ycsb_stream_>>>(
		ycsb_num_unique_out_d_, ycsb_unique_keys_out_d_,
		ycsb_unique_keys_counts_out_filter_d_, ycsb_shard_target_d_);
	CUDA_CHECK(cudaGetLastError());
}

void SUBStreamHandle::apply_ycsb_shard_migration(YCSBGPUDatabase *db)
{
	// Run phase: the caller holds the shared database execution lock.
	// Resolve transfer directions from the latest owner, not an import-time snapshot.
	// Import only queued the analysis; wait for its target metadata before using it.
	CUDA_CHECK(cudaStreamSynchronize(ycsb_stream_));
#if H2DB_YCSB_ENABLE_OOC_EXPERIMENT
    if (db->ooc_active()) {
        db->ooc_evict_hot(ycsb_shard_target_);
        return;
    }
#endif
#if H2DB_YCSB_MIGRATION_FULL_ROWS
	auto *cpu_rows = db->get_ycsb_cpu();
	auto *gpu_rows = db->get_ycsb();
	for (size_t shard = 0; shard < ycsb_shard_count_; ++shard) {
		if (db->shard_owner[shard] == ycsb_shard_target_[shard]) continue;
		const size_t first = shard * H2DB_YCSB_MIGRATION_SHARD_ROWS;
		const size_t rows = std::min<size_t>(H2DB_YCSB_MIGRATION_SHARD_ROWS, tbl_ycsb_size - first);
		const bool to_cpu = ycsb_shard_target_[shard] != 0;
		if (to_cpu) {
			CUDA_CHECK(cudaMemcpyAsync(cpu_rows + first, gpu_rows + first,
				rows * sizeof(YCSB_Table), cudaMemcpyDeviceToHost, ycsb_migration_stream_));
		} else {
			CUDA_CHECK(cudaMemcpyAsync(gpu_rows + first, cpu_rows + first,
				rows * sizeof(YCSB_Table), cudaMemcpyHostToDevice, ycsb_migration_stream_));
		}
	}
	// Finish both directions before publishing owners or starting CPU/GPU execution.
	// The caller keeps the shared database execution lock throughout this phase.
	CUDA_CHECK(cudaStreamSynchronize(ycsb_migration_stream_));
#else
	size_t moved = 0;
	for (size_t shard = 0; shard < ycsb_shard_count_; ++shard) {
		if (!db->shard_owner[shard] || ycsb_shard_target_[shard]) continue;
		ycsb_migration_ids_h_[moved] = shard;
		const size_t first = shard * H2DB_YCSB_MIGRATION_SHARD_ROWS;
		const size_t rows = std::min<size_t>(H2DB_YCSB_MIGRATION_SHARD_ROWS, tbl_ycsb_size - first);
		std::memcpy(ycsb_migration_values_h_ + moved * H2DB_YCSB_MIGRATION_SHARD_ROWS,
			db->shard_versions + first, rows * sizeof(uint32_t));
		++moved;
	}
	if (moved) {
		CUDA_CHECK(cudaMemcpyAsync(ycsb_migration_ids_d_, ycsb_migration_ids_h_,
			moved * sizeof(uint32_t), cudaMemcpyHostToDevice, ycsb_stream_));
		CUDA_CHECK(cudaMemcpyAsync(ycsb_migration_values_d_, ycsb_migration_values_h_,
			moved * H2DB_YCSB_MIGRATION_SHARD_ROWS * sizeof(uint32_t), cudaMemcpyHostToDevice, ycsb_stream_));
		restore_ycsb_shard_versions<<<(moved * H2DB_YCSB_MIGRATION_SHARD_ROWS + 255) / 256, 256, 0, ycsb_stream_>>>(
			db->get_ycsb(), tbl_ycsb_size, ycsb_migration_ids_d_, ycsb_migration_values_d_, moved);
		CUDA_CHECK(cudaGetLastError());
	}
#endif
#if H2DB_YCSB_MIGRATION_LOG
	size_t changed = 0, cpu_shards = 0;
	for (size_t shard = 0; shard < ycsb_shard_count_; ++shard) {
		changed += db->shard_owner[shard] != ycsb_shard_target_[shard];
		cpu_shards += ycsb_shard_target_[shard] != 0;
	}
	std::cout << "[YCSB-MIGRATION] batch=" << batch_cnt_ << " changed_shards=" << changed
		<< " cpu_shards=" << cpu_shards << " full_rows=" << H2DB_YCSB_MIGRATION_FULL_ROWS << '\n';
#endif
	// Compact restoration is queued on the execution stream; the caller completes
	// that stream before releasing the shared workload mutex.
	std::copy_n(ycsb_shard_target_, ycsb_shard_count_, db->shard_owner);
}
#endif

void SUBStreamHandle::detect_ycsb()
{
#ifdef SUBSTREAM_YCSB_BREAKDOWN
	CUDA_CHECK(cudaEventRecord(ycsb_profile_stage_start_, ycsb_stream_));
	current_ycsb_profile_.has_detect = true;
	current_ycsb_profile_.has_filter = true;
#endif
	flatten_ycsb_updates_kernel<<<(batch_size_ * YCSB_REQ_PER_TXN + 255) / 256, 256, 0, ycsb_stream_>>>(
		batch_size_ * YCSB_REQ_PER_TXN,
		ycsb_query_d_,
		ycsb_results_d_,
		txn_aux_d_, ycsb_update_keys_d_,
		ycsb_update_results_d_);
#ifdef SUBSTREAM_YCSB_BREAKDOWN
	CUDA_CHECK(cudaEventRecord(ycsb_profile_flatten_end_, ycsb_stream_));
#endif

	cub::DeviceRadixSort::SortPairs(
		ycsb_sort_temp_storage_, ycsb_sort_temp_storage_bytes_,
		ycsb_update_keys_d_, ycsb_update_keys_d_sorted_,
		ycsb_update_results_d_, ycsb_update_results_d_sorted_,
		batch_size_ * YCSB_REQ_PER_TXN, 0, sizeof(uint32_t) * 8, ycsb_stream_);
#ifdef SUBSTREAM_YCSB_BREAKDOWN
	CUDA_CHECK(cudaEventRecord(ycsb_profile_sort_end_, ycsb_stream_));
#endif

	cub::DeviceRunLengthEncode::Encode(
		ycsb_encode_temp_storage_, ycsb_encode_temp_storage_bytes_,
		ycsb_update_keys_d_sorted_, ycsb_unique_keys_out_d_,
		ycsb_unique_keys_counts_out_d_, ycsb_num_unique_out_d_,
		batch_size_ * YCSB_REQ_PER_TXN, ycsb_stream_);
#ifdef SUBSTREAM_YCSB_BREAKDOWN
	CUDA_CHECK(cudaEventRecord(ycsb_profile_rle_end_, ycsb_stream_));
#endif

	CUDA_CHECK(cudaMemcpyAsync(ycsb_num_unique_out_h_, ycsb_num_unique_out_d_,
							   sizeof(uint32_t), cudaMemcpyDeviceToHost, ycsb_stream_));

	// Both CPU-assist policies need offsets into the sorted READ+UPDATE records.
	CUDA_CHECK(cub::DeviceScan::ExclusiveSum(ycsb_scan_temp_storage_, ycsb_scan_temp_storage_bytes_,
		ycsb_unique_keys_counts_out_d_, ycsb_offsets_d_,
		batch_size_ * YCSB_REQ_PER_TXN, ycsb_stream_));
#ifdef SUBSTREAM_YCSB_BREAKDOWN
	CUDA_CHECK(cudaEventRecord(ycsb_profile_scan_end_, ycsb_stream_));
	current_ycsb_profile_.has_scan = true;
	CUDA_CHECK(cudaEventRecord(ycsb_profile_filter_start_, ycsb_stream_));
#endif
#if H2DB_YCSB_ENABLE_SHARD_MIGRATION_EXPERIMENT
	plan_ycsb_shard_targets();
#else
	mask_ycsb_popular_key_kernel<<<(batch_size_ * YCSB_REQ_PER_TXN + 255) / 256, 256, 0, ycsb_stream_>>>(
		ycsb_num_unique_out_d_, ycsb_unique_keys_out_d_,
		ycsb_unique_keys_counts_out_d_, ycsb_unique_keys_counts_out_filter_d_,
		popular_ycsb_threshold);
#endif
#ifdef SUBSTREAM_YCSB_BREAKDOWN
	CUDA_CHECK(cudaEventRecord(ycsb_profile_filter_end_, ycsb_stream_));
#endif

	CUDA_CHECK(cudaEventRecord(mask_ycsb_popular_key_event, ycsb_stream_));

	CUDA_CHECK(cudaStreamWaitEvent(copy_stream_, mask_ycsb_popular_key_event, 0));
}

__global__ void flatten_warehouse_updates_kernel(
	int neworder_cnt, int payment_cnt,
	TPCC_Neworder_query *neworder_query,
	TPCC_Payment_query *payment_query,
	SUBStream_neworder_result *neworder_results,
	SUBStream_payment_result *payment_results,
	SUBStream_Txn_Aux *txn_aux,
	uint32_t *out_keys,
	SUBStream_warehouse_update_tuple *out_vals)
{
	auto thID = threadIdx.x + blockIdx.x * blockDim.x;
	if (thID >= neworder_cnt + payment_cnt)
		return;
	if (thID < neworder_cnt)
	{
		auto n_offset = thID;
		auto txn_id = neworder_query[n_offset].txn_id;
#if H2DB_SUBSTREAM_ENABLE_CUSTOMER_VALIDATION
		out_vals[txn_id].txn_id = txn_id;
#endif
		auto w_id = neworder_query[n_offset].no_w_id - 1;
		out_keys[txn_id] = w_id;
		out_vals[txn_id].w_ytd = 0;
	}
	else
	{
		auto p_offset = thID - neworder_cnt;
		auto txn_id = payment_query[p_offset].txn_id;
#if H2DB_SUBSTREAM_ENABLE_CUSTOMER_VALIDATION
		out_vals[txn_id].txn_id = txn_id;
#endif
		auto w_id = payment_query[p_offset].p_w_id - 1;
		out_keys[txn_id] = w_id;
		out_vals[txn_id].w_ytd = payment_query[p_offset].p_h_amount;
	}
}

__global__ void flatten_district_updates_kernel(
	int neworder_cnt, int payment_cnt,
	TPCC_Neworder_query *neworder_query,
	TPCC_Payment_query *payment_query,
	SUBStream_neworder_result *neworder_results,
	SUBStream_payment_result *payment_results,
	SUBStream_Txn_Aux *txn_aux,
	uint32_t *out_keys,
	SUBStream_district_update_tuple *out_vals)
{
	auto thID = threadIdx.x + blockIdx.x * blockDim.x;
	if (thID >= neworder_cnt + payment_cnt)
		return;
	if (thID < neworder_cnt)
	{
		auto n_offset = thID;
		auto txn_id = neworder_query[n_offset].txn_id;
#if H2DB_SUBSTREAM_ENABLE_CUSTOMER_VALIDATION
		out_vals[txn_id].txn_id = txn_id;
#endif
		auto w_id = neworder_query[n_offset].no_w_id - 1;
		auto d_id = neworder_query[n_offset].no_d_id - 1;
		out_keys[txn_id] = w_id * DIST_PER_WH + d_id;
		out_vals[txn_id].d_ytd = 0;
	}
	else
	{
		auto p_offset = thID - neworder_cnt;
		auto txn_id = payment_query[p_offset].txn_id;
#if H2DB_SUBSTREAM_ENABLE_CUSTOMER_VALIDATION
		out_vals[txn_id].txn_id = txn_id;
#endif
		auto w_id = payment_query[p_offset].p_w_id - 1;
		auto d_id = payment_query[p_offset].p_d_id - 1;
		out_keys[txn_id] = w_id * DIST_PER_WH + d_id;
		out_vals[txn_id].d_ytd = payment_query[p_offset].p_h_amount;
	}
}

__global__ void flatten_customer_updates_kernel(
	int neworder_cnt, int payment_cnt,
	TPCC_Neworder_query *neworder_query,
	TPCC_Payment_query *payment_query,
	SUBStream_neworder_result *neworder_results,
	SUBStream_payment_result *payment_results,
	SUBStream_Txn_Aux *txn_aux,
	uint32_t *out_keys,
	SUBStream_customer_update_tuple *out_vals,
	const CUSTOMER_clast_index *customer_clast_index
#if H2DB_SUBSTREAM_ENABLE_CUSTOMER_VALIDATION
	, uint32_t *rejected_count
#endif
)
{
	auto thID = threadIdx.x + blockIdx.x * blockDim.x;
#if H2DB_SUBSTREAM_ENABLE_CUSTOMER_VALIDATION
	if (thID == 0) *rejected_count = 0;
#endif
	if (thID >= neworder_cnt + payment_cnt)
		return;
	if (thID < neworder_cnt)
	{
		auto n_offset = thID;
		auto txn_id = neworder_query[n_offset].txn_id;
#if H2DB_SUBSTREAM_ENABLE_CUSTOMER_VALIDATION
		out_vals[txn_id].txn_id = txn_id;
#endif
		auto w_id = neworder_query[n_offset].no_w_id - 1;
		auto d_id = neworder_query[n_offset].no_d_id - 1;
		auto c_id = neworder_query[n_offset].no_c_id - 1;
		out_keys[txn_id] = (w_id * DIST_PER_WH + d_id) * CUST_PER_DIST + c_id;
		out_vals[txn_id].c_balance = 0;
		out_vals[txn_id].c_payment_cnt = 0;
		out_vals[txn_id].c_ytd_payment = 0;
	}
	else
	{
		auto p_offset = thID - neworder_cnt;
		auto txn_id = payment_query[p_offset].txn_id;
#if H2DB_SUBSTREAM_ENABLE_CUSTOMER_VALIDATION
		out_vals[txn_id].txn_id = txn_id;
#endif
		auto w_id = payment_query[p_offset].p_w_id - 1;
		auto d_id = payment_query[p_offset].p_d_id - 1;
		uint32_t c_id{0};
		if (payment_query[p_offset].p_by_last_name)
		{
			c_id = tpcc_payment_customer_find_id(p_offset, payment_query,
												 customer_clast_index) -
				   1;
		}
		else
		{
			c_id = __ldg(&payment_query[p_offset].p_c_id) - 1;
		}
		out_keys[txn_id] = (w_id * DIST_PER_WH + d_id) * CUST_PER_DIST + c_id;
		out_vals[txn_id].c_balance = -payment_query[p_offset].p_h_amount;
		out_vals[txn_id].c_payment_cnt = 1;
		out_vals[txn_id].c_ytd_payment = payment_query[p_offset].p_h_amount;
	}
}

__global__ void flatten_stock_updates_kernel(
	int neworder_cnt, int payment_cnt,
	TPCC_Neworder_query *neworder_query,
	TPCC_Payment_query *payment_query,
	SUBStream_neworder_result *neworder_results,
	SUBStream_payment_result *payment_results,
	SUBStream_Txn_Aux *txn_aux,
	uint32_t *out_keys,
	SUBStream_stock_update_tuple *out_vals,
	ITEM_Table *item_table)
{
	auto thID = threadIdx.x + blockIdx.x * blockDim.x;
	if (thID >= neworder_cnt * 16)
		return;
	auto n_offset = thID >> 4;
	auto s_offset = thID & 15;
	auto out_offset = n_offset * 16 + s_offset;
	auto no_ol_cnt = neworder_query[n_offset].no_ol_cnt;
	auto s_w_id = s_offset < no_ol_cnt
					  ? neworder_query[n_offset].no_s_w_id[s_offset] - 1
					  : 0xffffffff;
	auto s_i_id = s_w_id != 0xffffffff
					  ? neworder_query[n_offset].no_i_id[s_offset] - 1
					  : 0xffffffff;
	out_keys[out_offset] = s_w_id != 0xffffffff
							   ? s_w_id * MAX_ITEMS + s_i_id
							   : 0xffffffff;
	out_vals[out_offset].s_qty = s_w_id != 0xffffffff
									 ? -neworder_query[n_offset].no_qty[s_offset]
									 : 0;
	out_vals[out_offset].s_ytd = s_w_id != 0xffffffff
									 ? item_table[s_i_id].I_PRICE * neworder_query[n_offset].no_qty[s_offset]
									 : 0;
	out_vals[out_offset].s_order_cnt = s_w_id != 0xffffffff
										   ? 1
										   : 0;
	out_vals[out_offset].s_remote_cnt = s_w_id != 0xffffffff
											? neworder_query[n_offset].no_s_w_id[s_offset] != neworder_query[n_offset].no_w_id
											: 0;
}

template <bool Filter>
__global__ void SUBStream_execute_warehouse_kernel(
	uint32_t *num_unique,
	uint32_t *unique_keys,
	uint32_t *counts,
	uint32_t *offsets,
	SUBStream_warehouse_update_tuple *sorted_vals,
	WAREHOUSE_Table *warehouse_table
#if H2DB_SUBSTREAM_ENABLE_CUSTOMER_VALIDATION
	, const uint8_t *txn_valid
#endif
)
{
	auto thID = blockIdx.x * blockDim.x + threadIdx.x;
	auto warpGlobalID = thID >> 5;
	auto laneID = threadIdx.x & 31;

	if (warpGlobalID << 5 >= *num_unique)
		return;

	uint32_t row_id = 0;
	uint32_t count = 0;
	uint32_t offset_start = 0;

	// 每个线程负责一个 unique key
	if ((warpGlobalID << 5) + laneID < *num_unique)
	{
		row_id = unique_keys[(warpGlobalID << 5) + laneID];
		count = counts[(warpGlobalID << 5) + laneID];
		offset_start = offsets[(warpGlobalID << 5) + laneID];

		// Fast path: 只有一个更新且 key 有效
		if (count == 1 && row_id != 0xffffffff
#if H2DB_SUBSTREAM_ENABLE_CUSTOMER_VALIDATION
			&& substream_txn_valid<Filter>(txn_valid, sorted_vals[offset_start].txn_id)
#endif
		)
		{
			auto delta = sorted_vals[offset_start];
			warehouse_table[row_id].W_YTD += delta.w_ytd;
		}
	}

	cooperative_groups::thread_block_tile<32> warp =
		cooperative_groups::tiled_partition<32>(cooperative_groups::this_thread_block());

	auto res = warp.ballot(count > 1 && row_id != 0xffffffff);

	while (res > 0)
	{
		auto task_rank = __ffs(res) - 1;
		auto cur_row_id = warp.shfl(row_id, task_rank);
		auto cur_count = warp.shfl(count, task_rank);
		auto cur_offset_start = warp.shfl(offset_start, task_rank);

		double agg_balance = 0.0;

		// Warp 协作读取并本地聚合
#if H2DB_SUBSTREAM_ENABLE_CUSTOMER_VALIDATION
		bool has_accepted = false;
#endif
		for (int i = laneID; i < cur_count; i += 32)
		{
			auto val = sorted_vals[cur_offset_start + i];
#if H2DB_SUBSTREAM_ENABLE_CUSTOMER_VALIDATION
			if constexpr (Filter) {
				if (!txn_valid[val.txn_id]) continue;
				has_accepted = true;
			}
#endif
			agg_balance += val.w_ytd;
		}

		// Warp 内归约 (Shuffle Down)
		for (int offset = 16; offset > 0; offset /= 2)
		{
			agg_balance += warp.shfl_down(agg_balance, offset);
		}

#if H2DB_SUBSTREAM_ENABLE_CUSTOMER_VALIDATION
		// Evaluate collectively: txn_id 0 is valid; an empty segment must not write.
		bool any_accepted = true;
		if constexpr (Filter) any_accepted = warp.any(has_accepted);
#endif
		if (laneID == 0
#if H2DB_SUBSTREAM_ENABLE_CUSTOMER_VALIDATION
			&& any_accepted
#endif
		)
		{
			warehouse_table[cur_row_id].W_YTD += agg_balance;
		}

		res &= ~(1u << task_rank);
	}
}

template <bool Filter>
__global__ void SUBStream_execute_district_kernel(
	uint32_t *num_unique,
	uint32_t *unique_keys,
	uint32_t *counts,
	uint32_t *offsets,
	SUBStream_district_update_tuple *sorted_vals,
	DISTRICT_Table *district_table
#if H2DB_SUBSTREAM_ENABLE_CUSTOMER_VALIDATION
	, const uint8_t *txn_valid
#endif
)
{
	auto thID = blockIdx.x * blockDim.x + threadIdx.x;
	auto warpGlobalID = thID >> 5;
	auto laneID = threadIdx.x & 31;

	if (warpGlobalID << 5 >= *num_unique)
		return;

	uint32_t row_id = 0;
	uint32_t count = 0;
	uint32_t offset_start = 0;

	// 每个线程负责一个 unique key
	if ((warpGlobalID << 5) + laneID < *num_unique)
	{
		row_id = unique_keys[(warpGlobalID << 5) + laneID];
		count = counts[(warpGlobalID << 5) + laneID];
		offset_start = offsets[(warpGlobalID << 5) + laneID];

		// Fast path: 只有一个更新且 key 有效
		if (count == 1 && row_id != 0xffffffff
#if H2DB_SUBSTREAM_ENABLE_CUSTOMER_VALIDATION
			&& substream_txn_valid<Filter>(txn_valid, sorted_vals[offset_start].txn_id)
#endif
		)
		{
			auto delta = sorted_vals[offset_start];
			district_table[row_id].D_YTD += delta.d_ytd;
		}
	}

	cooperative_groups::thread_block_tile<32> warp =
		cooperative_groups::tiled_partition<32>(cooperative_groups::this_thread_block());

	auto res = warp.ballot(count > 1 && row_id != 0xffffffff);

	while (res > 0)
	{
		auto task_rank = __ffs(res) - 1;
		auto cur_row_id = warp.shfl(row_id, task_rank);
		auto cur_count = warp.shfl(count, task_rank);
		auto cur_offset_start = warp.shfl(offset_start, task_rank);

		double agg_balance = 0.0;

		// Warp 协作读取并本地聚合
#if H2DB_SUBSTREAM_ENABLE_CUSTOMER_VALIDATION
		bool has_accepted = false;
#endif
		for (int i = laneID; i < cur_count; i += 32)
		{
			auto val = sorted_vals[cur_offset_start + i];
#if H2DB_SUBSTREAM_ENABLE_CUSTOMER_VALIDATION
			if constexpr (Filter) {
				if (!txn_valid[val.txn_id]) continue;
				has_accepted = true;
			}
#endif
			agg_balance += val.d_ytd;
		}

		// Warp 内归约 (Shuffle Down)
		for (int offset = 16; offset > 0; offset /= 2)
		{
			agg_balance += warp.shfl_down(agg_balance, offset);
		}

#if H2DB_SUBSTREAM_ENABLE_CUSTOMER_VALIDATION
		// Evaluate collectively: txn_id 0 is valid; an empty segment must not write.
		bool any_accepted = true;
		if constexpr (Filter) any_accepted = warp.any(has_accepted);
#endif
		if (laneID == 0
#if H2DB_SUBSTREAM_ENABLE_CUSTOMER_VALIDATION
			&& any_accepted
#endif
		)
		{
			district_table[cur_row_id].D_YTD += agg_balance;
		}

		res &= ~(1u << task_rank);
	}
}

template <bool Filter>
__global__ void SUBStream_execute_customer_kernel(
	uint32_t *num_unique,
	uint32_t *unique_keys,
	uint32_t *counts,
	uint32_t *offsets,
	SUBStream_customer_update_tuple *sorted_vals,
	CUSTOMER_Table *customer_table
#if H2DB_SUBSTREAM_ENABLE_CUSTOMER_VALIDATION
	, const uint8_t *txn_valid
#endif
)
{
	auto thID = blockIdx.x * blockDim.x + threadIdx.x;
	auto warpGlobalID = thID >> 5;
	auto laneID = threadIdx.x & 31;

	if (warpGlobalID << 5 >= *num_unique)
		return;

	uint32_t row_id = 0;
	uint32_t count = 0;
	uint32_t offset_start = 0;

	// 每个线程负责一个 unique key
	if ((warpGlobalID << 5) + laneID < *num_unique)
	{
		row_id = unique_keys[(warpGlobalID << 5) + laneID];
		count = counts[(warpGlobalID << 5) + laneID];
		offset_start = offsets[(warpGlobalID << 5) + laneID];

		// Fast path: 只有一个更新且 key 有效
		if (count == 1 && row_id != 0xffffffff
#if H2DB_SUBSTREAM_ENABLE_CUSTOMER_VALIDATION
			&& substream_txn_valid<Filter>(txn_valid, sorted_vals[offset_start].txn_id)
#endif
		)
		{
			auto delta = sorted_vals[offset_start];
			customer_table[row_id].C_BALANCE += delta.c_balance;
			customer_table[row_id].C_PAYMENT_CNT += delta.c_payment_cnt;
			customer_table[row_id].C_YTD_PAYMENT += delta.c_ytd_payment;
		}
	}

	cooperative_groups::thread_block_tile<32> warp =
		cooperative_groups::tiled_partition<32>(cooperative_groups::this_thread_block());

	auto res = warp.ballot(count > 1 && row_id != 0xffffffff);

	while (res > 0)
	{
		auto task_rank = __ffs(res) - 1;
		auto cur_row_id = warp.shfl(row_id, task_rank);
		auto cur_count = warp.shfl(count, task_rank);
		auto cur_offset_start = warp.shfl(offset_start, task_rank);

		double agg_balance = 0.0;
		double agg_ytd = 0.0;
		uint64_t agg_payment_cnt = 0;

		// Warp 协作读取并本地聚合
#if H2DB_SUBSTREAM_ENABLE_CUSTOMER_VALIDATION
		bool has_accepted = false;
#endif
		for (int i = laneID; i < cur_count; i += 32)
		{
			auto val = sorted_vals[cur_offset_start + i];
#if H2DB_SUBSTREAM_ENABLE_CUSTOMER_VALIDATION
			if constexpr (Filter) {
				if (!txn_valid[val.txn_id]) continue;
				has_accepted = true;
			}
#endif
			agg_balance += val.c_balance;
			agg_ytd += val.c_ytd_payment;
			agg_payment_cnt += val.c_payment_cnt;
		}

		// Warp 内归约 (Shuffle Down)
		for (int offset = 16; offset > 0; offset /= 2)
		{
			agg_balance += warp.shfl_down(agg_balance, offset);
			agg_ytd += warp.shfl_down(agg_ytd, offset);
			agg_payment_cnt += warp.shfl_down(agg_payment_cnt, offset);
		}

#if H2DB_SUBSTREAM_ENABLE_CUSTOMER_VALIDATION
		// Evaluate collectively: txn_id 0 is valid; an empty segment must not write.
		bool any_accepted = true;
		if constexpr (Filter) any_accepted = warp.any(has_accepted);
#endif
		if (laneID == 0
#if H2DB_SUBSTREAM_ENABLE_CUSTOMER_VALIDATION
			&& any_accepted
#endif
		)
		{
			customer_table[cur_row_id].C_BALANCE += agg_balance;
			customer_table[cur_row_id].C_YTD_PAYMENT += agg_ytd;
			customer_table[cur_row_id].C_PAYMENT_CNT += agg_payment_cnt;
		}

		res &= ~(1u << task_rank);
	}
}

__global__ void SUBStream_execute_stock_kernel(
	uint32_t *num_unique,
	uint32_t *unique_keys,
	uint32_t *counts,
	uint32_t *offsets,
	SUBStream_stock_update_tuple *sorted_vals,
	STOCK_Table *stock_table
)
{
	auto thID = blockIdx.x * blockDim.x + threadIdx.x;
	auto warpGlobalID = thID >> 5;
	auto laneID = threadIdx.x & 31;

	if (warpGlobalID << 5 >= *num_unique)
		return;

	uint32_t row_id = 0;
	uint32_t count = 0;
	uint32_t offset_start = 0;

	if ((warpGlobalID << 5) + laneID < *num_unique)
	{
		row_id = unique_keys[(warpGlobalID << 5) + laneID];
		count = counts[(warpGlobalID << 5) + laneID];
		offset_start = offsets[(warpGlobalID << 5) + laneID];

		if (count == 1 && row_id != 0xffffffff)
		{
			auto delta = sorted_vals[offset_start];
			stock_table[row_id].S_QUANTITY += delta.s_qty;
			stock_table[row_id].S_YTD += delta.s_ytd;
			stock_table[row_id].S_ORDER_CNT += delta.s_order_cnt;
			stock_table[row_id].S_REMOTE_CNT += delta.s_remote_cnt;
		}
	}

	cooperative_groups::thread_block_tile<32> warp =
		cooperative_groups::tiled_partition<32>(cooperative_groups::this_thread_block());

	auto res = warp.ballot(count > 1 && row_id != 0xffffffff);

	while (res > 0)
	{
		auto task_rank = __ffs(res) - 1;
		auto cur_row_id = warp.shfl(row_id, task_rank);
		auto cur_count = warp.shfl(count, task_rank);
		auto cur_offset_start = warp.shfl(offset_start, task_rank);

		uint64_t agg_qty = 0;
		uint64_t agg_ytd = 0;
		uint64_t agg_order_cnt = 0;
		uint64_t agg_remote_cnt = 0;

		for (int i = laneID; i < cur_count; i += 32)
		{
			auto val = sorted_vals[cur_offset_start + i];
			agg_qty += val.s_qty;
			agg_ytd += val.s_ytd;
			agg_order_cnt += val.s_order_cnt;
			agg_remote_cnt += val.s_remote_cnt;
		}

		for (int offset = 16; offset > 0; offset /= 2)
		{
			agg_qty += warp.shfl_down(agg_qty, offset);
			agg_ytd += warp.shfl_down(agg_ytd, offset);
			agg_order_cnt += warp.shfl_down(agg_order_cnt, offset);
			agg_remote_cnt += warp.shfl_down(agg_remote_cnt, offset);
		}

		if (laneID == 0)
		{
			stock_table[cur_row_id].S_QUANTITY += agg_qty;
			stock_table[cur_row_id].S_YTD += agg_ytd;
			stock_table[cur_row_id].S_ORDER_CNT += agg_order_cnt;
			stock_table[cur_row_id].S_REMOTE_CNT += agg_remote_cnt;
		}

		res &= ~(1u << task_rank);
	}
}

__global__ void mask_ycsb_popular_key_kernel(
	uint32_t *num_unique,
	uint32_t *unique_keys,
	uint32_t *counts,
	uint32_t *counts_filter,
	uint32_t freq_threshold)
{
	uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
	if (idx >= num_unique[0])
		return;
	auto count = counts[idx];
	if (count > freq_threshold)
	{
		counts_filter[idx] = 0;
	}
}

__global__ void flatten_ycsb_updates_kernel(
	int batch_size,
	YCSB_query *ycsb_query,
	SUBStream_ycsb_result *ycsb_results,
	SUBStream_Txn_Aux *txn_aux,
	uint32_t *out_keys,
	SUBStream_ycsb_update_tuple *out_vals)
{
	// 每个线程处理一个 Request (Batch * 10 Requests)
	uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
	if (idx >= batch_size)
		return;

	uint32_t txn_idx = idx / YCSB_REQ_PER_TXN;
	uint32_t req_idx = idx % YCSB_REQ_PER_TXN;

	YCSB_Request req = ycsb_query[txn_idx].requests[req_idx];
	auto txn_id = ycsb_query[txn_idx].txn_id;

	out_keys[idx] = req.key;
	out_vals[idx].txn_id = txn_id;
#if H2DB_YCSB_ENABLE_SHARD_MIGRATION_EXPERIMENT
	out_vals[idx].is_update = req.op == YCSB_OP::UPDATE ? 1u : 0u;
#endif
}

__global__ void SUBStream_execute_ycsb_kernel(
	uint32_t *num_unique,
	uint32_t *unique_keys,
	uint32_t *counts,
	uint32_t *counts_filter,
	uint32_t *offsets,
	SUBStream_ycsb_update_tuple *sorted_ycsb_vals,
	YCSB_Table *ycsb_table
#if H2DB_YCSB_ENABLE_OOC_EXPERIMENT
    , const int32_t *shard_slots
#endif
)
{
	// 计算全局线程 ID
	auto thID = blockIdx.x * blockDim.x + threadIdx.x;
	auto warpGlobalID = thID >> 5;
	auto laneID = threadIdx.x & 31;
	// 边界检查：线程 ID 是否超过唯一键的数量
	if (warpGlobalID << 5 >= *num_unique)
		return;

	uint32_t row_id = 0;
	uint32_t count = 0;
	uint32_t filter_count = 0;
	uint32_t offset_start = 0;

	if ((warpGlobalID << 5) + laneID < *num_unique)
	{
		row_id = unique_keys[(warpGlobalID << 5) + laneID];
		count = counts[(warpGlobalID << 5) + laneID];
		filter_count = counts_filter[(warpGlobalID << 5) + laneID];
		offset_start = offsets[(warpGlobalID << 5) + laneID];
#if H2DB_YCSB_ENABLE_OOC_EXPERIMENT
        if (shard_slots && row_id != 0xffffffffu) {
            const uint32_t shard = row_id / H2DB_YCSB_MIGRATION_SHARD_ROWS;
            const int32_t slot = shard_slots[shard];
            if (slot < 0) filter_count = 0;
            if (filter_count)
                row_id = slot * H2DB_YCSB_MIGRATION_SHARD_ROWS + row_id % H2DB_YCSB_MIGRATION_SHARD_ROWS;
        }
#endif

		if (filter_count > 0 && count == 1 && row_id != 0xffffffff
		)
		{
			ycsb_table[row_id].txn_id = sorted_ycsb_vals[offset_start].txn_id;
		}
	}

	cooperative_groups::thread_block_tile<32> warp =
		cooperative_groups::tiled_partition<32>(cooperative_groups::this_thread_block());

	auto res = warp.ballot(count > 1 && row_id != 0xffffffff && filter_count > 0);
	while (res > 0)
	{
		auto task_rank = __ffs(res) - 1;
		auto cur_row_id = warp.shfl(row_id, task_rank);
		auto cur_count = warp.shfl(count, task_rank);
		auto cur_offset_start = warp.shfl(offset_start, task_rank);

		uint32_t last_txn_id{0};

		for (int i = laneID; i < cur_count; i += 32)
		{
			auto val = sorted_ycsb_vals[cur_offset_start + i];
			last_txn_id = last_txn_id > val.txn_id ? last_txn_id : val.txn_id;
		}

		for (int offset = 16; offset > 0; offset /= 2)
		{
			// 获取 warp 中偏移 offset 处的线程的值
			auto other_txn_id = warp.shfl_down(last_txn_id, offset);
			// 如果对方的值更大，则更新自己的值
			if (other_txn_id > last_txn_id)
			{
				last_txn_id = other_txn_id;
			}
		}

		if (laneID == 0)
		{
			ycsb_table[cur_row_id].txn_id = last_txn_id;
		}

		res &= ~(1u << task_rank);
	}
}

// Explicit instantiations also cover GPU-only reducers when CPU assist is enabled.
#if H2DB_SUBSTREAM_ENABLE_CUSTOMER_VALIDATION
template __global__ void SUBStream_execute_warehouse_kernel<true>(uint32_t *, uint32_t *, uint32_t *, uint32_t *, SUBStream_warehouse_update_tuple *, WAREHOUSE_Table *, const uint8_t *);
template __global__ void SUBStream_execute_warehouse_kernel<false>(uint32_t *, uint32_t *, uint32_t *, uint32_t *, SUBStream_warehouse_update_tuple *, WAREHOUSE_Table *, const uint8_t *);
#else
template __global__ void SUBStream_execute_warehouse_kernel<false>(uint32_t *, uint32_t *, uint32_t *, uint32_t *, SUBStream_warehouse_update_tuple *, WAREHOUSE_Table *);
#endif
#if H2DB_SUBSTREAM_ENABLE_CUSTOMER_VALIDATION
template __global__ void SUBStream_execute_district_kernel<true>(uint32_t *, uint32_t *, uint32_t *, uint32_t *, SUBStream_district_update_tuple *, DISTRICT_Table *, const uint8_t *);
template __global__ void SUBStream_execute_district_kernel<false>(uint32_t *, uint32_t *, uint32_t *, uint32_t *, SUBStream_district_update_tuple *, DISTRICT_Table *, const uint8_t *);
#else
template __global__ void SUBStream_execute_district_kernel<false>(uint32_t *, uint32_t *, uint32_t *, uint32_t *, SUBStream_district_update_tuple *, DISTRICT_Table *);
#endif
#if H2DB_SUBSTREAM_ENABLE_CUSTOMER_VALIDATION
template __global__ void SUBStream_execute_customer_kernel<true>(uint32_t *, uint32_t *, uint32_t *, uint32_t *, SUBStream_customer_update_tuple *, CUSTOMER_Table *, const uint8_t *);
template __global__ void SUBStream_execute_customer_kernel<false>(uint32_t *, uint32_t *, uint32_t *, uint32_t *, SUBStream_customer_update_tuple *, CUSTOMER_Table *, const uint8_t *);
#else
template __global__ void SUBStream_execute_customer_kernel<false>(uint32_t *, uint32_t *, uint32_t *, uint32_t *, SUBStream_customer_update_tuple *, CUSTOMER_Table *);
#endif

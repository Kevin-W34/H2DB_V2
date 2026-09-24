#pragma once

#ifndef SUBSTREAMHANDLE_CUH
#define SUBSTREAMHANDLE_CUH

#include <algorithm>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <vector>

#include "tpcc_config.h"
#include "tpcc_schema.h"
#include "tpcc_query.h"
#include "workload_config.h"
#include "GPUDatabase.cuh"
#include "experiment_config.h"

void PrintGpuMemoryUsage();

struct alignas(16) SUBStream_Txn_Aux {
	uint32_t *order_id;
	uint32_t *neworder_id;
	uint32_t *history_id;
	uint32_t *orderline_id;
	uint32_t *query_offset;
	uint32_t commit_cnt;
	uint32_t abort_cnt;
};

struct alignas(16) SUBStream_neworder_result {
	double w_tax;
	double d_tax;
	uint64_t c_discount;
	uint64_t i_price[MAX_OL_CNT];
	uint32_t s_offset[MAX_OL_CNT];
	uint64_t s_quantity[MAX_OL_CNT];
	uint64_t s_ytd[MAX_OL_CNT];
	uint64_t s_remote_cnt[MAX_OL_CNT];
};

struct alignas(16) SUBStream_payment_result {
	double w_ytd;
	double d_ytd;
	double c_balance;
	double c_ytd_payment;
	uint32_t c_id;
};

struct alignas(16) SUBStream_ycsb_result {
	uint32_t txn_id;
};

struct alignas(16) SUBStream_Result {
	uint32_t commit_cnt;
	uint32_t abort_cnt;
};

struct alignas(16) SUBStream_warehouse_update_tuple {
	double w_ytd;
#if H2DB_SUBSTREAM_ENABLE_CUSTOMER_VALIDATION
	uint32_t txn_id{0xffffffffu}; // travels with the payload through SortPairs
#endif
	__host__ __device__
	SUBStream_warehouse_update_tuple() : w_ytd(0.0f) {
	}

	__host__ __device__
	SUBStream_warehouse_update_tuple(double d_balance)
		: w_ytd(d_balance) {
	}

	__host__ __device__ __forceinline__
	SUBStream_warehouse_update_tuple operator+(const SUBStream_warehouse_update_tuple &other) const {
		SUBStream_warehouse_update_tuple sum;
		sum.w_ytd = w_ytd + other.w_ytd;
		return sum;
	}
};

struct alignas(16) SUBStream_district_update_tuple {
	double d_ytd;
#if H2DB_SUBSTREAM_ENABLE_CUSTOMER_VALIDATION
	uint32_t txn_id{0xffffffffu}; // travels with the payload through SortPairs
#endif
	__host__ __device__
	SUBStream_district_update_tuple() : d_ytd(0.0f) {
	}

	__host__ __device__
	SUBStream_district_update_tuple(double d_balance)
		: d_ytd(d_balance) {
	}

	__host__ __device__ __forceinline__
	SUBStream_district_update_tuple operator+(const SUBStream_district_update_tuple &other) const {
		SUBStream_district_update_tuple sum;
		sum.d_ytd = d_ytd + other.d_ytd;
		return sum;
	}
};

struct alignas(16) SUBStream_customer_update_tuple {
	double c_balance;
	double c_ytd_payment;
	uint64_t c_payment_cnt;
#if H2DB_SUBSTREAM_ENABLE_CUSTOMER_VALIDATION
	uint32_t txn_id{0xffffffffu}; // travels with the payload through SortPairs
#endif
	__host__ __device__
	SUBStream_customer_update_tuple() : c_balance(0.0f), c_ytd_payment(0.0f), c_payment_cnt(0) {
	}

	__host__ __device__
	SUBStream_customer_update_tuple(double d_balance, double d_ytd_payment, uint64_t d_payment_cnt)
		: c_balance(d_balance), c_ytd_payment(d_ytd_payment), c_payment_cnt(d_payment_cnt) {
	}

	__host__ __device__ __forceinline__
	SUBStream_customer_update_tuple operator+(const SUBStream_customer_update_tuple &other) const {
		SUBStream_customer_update_tuple sum;
		sum.c_balance = c_balance + other.c_balance;
		sum.c_ytd_payment = c_ytd_payment + other.c_ytd_payment;
		sum.c_payment_cnt = c_payment_cnt + other.c_payment_cnt;
		return sum;
	}
};

struct alignas(16) SUBStream_stock_update_tuple {
	uint64_t s_qty;
	uint64_t s_ytd;
	uint64_t s_order_cnt;
	uint64_t s_remote_cnt;
	// 构造函数
	__host__ __device__
	SUBStream_stock_update_tuple() : s_qty(0), s_ytd(0.0f), s_order_cnt(0), s_remote_cnt(0) {
	}

	// 构造函数 - 便于初始化
	__host__ __device__
	SUBStream_stock_update_tuple(uint64_t q, uint64_t y, uint64_t o, uint64_t r)
		: s_qty(q), s_ytd(y), s_order_cnt(o), s_remote_cnt(r) {
	}

	// 用于 CUB Reduce 的加法重载
	__host__ __device__ __forceinline__
	SUBStream_stock_update_tuple operator+(const SUBStream_stock_update_tuple &other) const {
		SUBStream_stock_update_tuple sum;
		sum.s_qty = s_qty + other.s_qty;
		sum.s_ytd = s_ytd + other.s_ytd;
		sum.s_order_cnt = s_order_cnt + other.s_order_cnt;
		sum.s_remote_cnt = s_remote_cnt + other.s_remote_cnt;
		return sum;
	}
};

struct alignas(16) SUBStream_ycsb_update_tuple {
	uint32_t txn_id;
#if H2DB_YCSB_ENABLE_SHARD_MIGRATION_EXPERIMENT
	// Uses existing alignment padding; all requests remain in the sorted stream.
	uint32_t is_update{0};
#endif

	// 构造函数
	__host__ __device__
	SUBStream_ycsb_update_tuple() : txn_id(0) {
	}

	// 构造函数 - 便于初始化
	__host__ __device__
	SUBStream_ycsb_update_tuple(uint32_t q)
		: txn_id(q) {
	}
};

class SUBStreamHandle {
public:
	SUBStreamHandle(const WorkloadConfig &config);

	~SUBStreamHandle();

	void import_tpcc(void *export_queries, TPCC_OP type);

	void import_ycsb(void *export_queries);

	void print_stats();

	void run(void *gpu_db_handle);

	void get_results(uint32_t &commit_cnt, uint32_t &abort_cnt);

private:
	WorkloadConfig config_;
#if H2DB_SUBSTREAM_ENABLE_CUSTOMER_VALIDATION
	uint8_t *txn_valid_h_{nullptr}; // pinned; frozen for CPU updates after validation
	uint8_t *txn_valid_d_{nullptr}; // final transaction-wide commit mask
	uint32_t *rejected_count_h_{nullptr}; // pinned; copied before choosing update path
	uint32_t *rejected_count_d_{nullptr};
#endif
	cudaStream_t copy_stream_;
	cudaStream_t exec_stream_;

	cudaStream_t warehouse_stream_;
	cudaStream_t district_stream_;
	cudaStream_t customer_stream_;
	cudaStream_t stock_stream_;
	cudaStream_t ycsb_stream_;

	uint32_t batch_size_{0};
	uint32_t neworder_size_{0};
	uint32_t payment_size_{0};

	size_t tbl_warehouse_size_{0};
	size_t tbl_district_size_{0};
	size_t tbl_customer_size_{0};
	size_t tbl_history_size_{0};
	size_t tbl_neworder_size_{0};
	size_t tbl_order_size_{0};
	size_t tbl_orderline_size_{0};
	size_t tbl_stock_size_{0};
	size_t tbl_item_size_{0};
	size_t tbl_ycsb_size{0};
#if H2DB_YCSB_ENABLE_SHARD_MIGRATION_EXPERIMENT
	uint32_t *ycsb_shard_target_{nullptr}; // batch-local destination, not a transfer list
	uint32_t *ycsb_shard_target_d_{nullptr};
	size_t ycsb_shard_count_{0};
	cudaStream_t ycsb_migration_stream_{nullptr};
#if !H2DB_YCSB_MIGRATION_FULL_ROWS
	uint32_t *ycsb_migration_ids_h_{nullptr}, *ycsb_migration_ids_d_{nullptr};
	uint32_t *ycsb_migration_values_h_{nullptr}, *ycsb_migration_values_d_{nullptr};
#endif
	// Import phase: no shared database/owner dependency.
	void plan_ycsb_shard_targets();
	// Run phase: resolve current owner and transfer under the caller's execution lock.
	void apply_ycsb_shard_migration(YCSBGPUDatabase *db);
#endif

	uint32_t batch_cnt_{0};
	uint32_t commit_cnt_{0};
	uint32_t abort_cnt_{0};
	uint64_t total_commit_cnt_{0};
	uint64_t total_abort_cnt_{0};
	uint64_t copy_time_{0};
	uint64_t exec_time_{0};

	TPCC_Neworder_query *neworder_query_d_{nullptr};
	TPCC_Payment_query *payment_query_d_{nullptr};
	SUBStream_neworder_result *neworder_results_d_{nullptr};
	SUBStream_payment_result *payment_results_d_{nullptr};

	TPCC_Neworder_query *neworder_query_h_{nullptr};
	TPCC_Payment_query *payment_query_h_{nullptr};
	SUBStream_neworder_result *neworder_results_h_{nullptr};
	SUBStream_payment_result *payment_results_h_{nullptr};

	SUBStream_Txn_Aux *txn_aux_h_{nullptr};
	SUBStream_Txn_Aux *txn_aux_d_{nullptr};

	uint32_t *warehouse_update_keys_d_{nullptr};
	uint32_t *warehouse_update_keys_d_sorted_{nullptr};
	uint32_t *warehouse_update_keys_d_uni_{nullptr};
	SUBStream_warehouse_update_tuple *warehouse_update_results_d_{nullptr};
	SUBStream_warehouse_update_tuple *warehouse_update_results_d_sorted_{nullptr};
	SUBStream_warehouse_update_tuple *warehouse_update_results_d_uni_{nullptr};
	uint32_t *warehouse_num_runs_d_out_{nullptr};
	uint32_t *warehouse_counts_d_{nullptr};
	uint32_t *warehouse_offsets_d_{nullptr};

	uint32_t *district_update_keys_d_{nullptr};
	uint32_t *district_update_keys_d_sorted_{nullptr};
	uint32_t *district_update_keys_d_uni_{nullptr};
	SUBStream_district_update_tuple *district_update_results_d_{nullptr};
	SUBStream_district_update_tuple *district_update_results_d_sorted_{nullptr};
	SUBStream_district_update_tuple *district_update_results_d_uni_{nullptr};
	uint32_t *district_num_runs_d_out_{nullptr};
	uint32_t *district_counts_d_{nullptr};
	uint32_t *district_offsets_d_{nullptr};

	uint32_t *customer_update_keys_d_{nullptr};
	uint32_t *customer_update_keys_d_sorted_{nullptr};
	uint32_t *customer_update_keys_d_uni_{nullptr};
	SUBStream_customer_update_tuple *customer_update_results_d_{nullptr};
	SUBStream_customer_update_tuple *customer_update_results_d_sorted_{nullptr};
	SUBStream_customer_update_tuple *customer_update_results_d_uni_{nullptr};
	uint32_t *customer_num_runs_d_out_{nullptr};
	uint32_t *customer_counts_d_{nullptr};
	uint32_t *customer_offsets_d_{nullptr};

	uint32_t *stock_update_keys_d_{nullptr};
	uint32_t *stock_update_keys_d_sorted_{nullptr};
	uint32_t *stock_update_keys_d_uni_{nullptr};
	SUBStream_stock_update_tuple *stock_update_results_d_{nullptr};
	SUBStream_stock_update_tuple *stock_update_results_d_sorted_{nullptr};
	SUBStream_stock_update_tuple *stock_update_results_d_uni_{nullptr};
	uint32_t *stock_num_runs_d_out_{nullptr};
	uint32_t *stock_counts_d_{nullptr};
	uint32_t *stock_offsets_d_{nullptr};

	void *warehouse_sort_temp_storage_{nullptr};
	size_t warehouse_sort_temp_storage_bytes_ = 0;
	void *district_sort_temp_storage_{nullptr};
	size_t district_sort_temp_storage_bytes_ = 0;
	void *customer_sort_temp_storage_{nullptr};
	size_t customer_sort_temp_storage_bytes_ = 0;
	void *stock_sort_temp_storage_{nullptr};
	size_t stock_sort_temp_storage_bytes_ = 0;

	void *warehouse_reduce_temp_storage_{nullptr};
	size_t warehouse_reduce_temp_storage_bytes_ = 0;
	void *district_reduce_temp_storage_{nullptr};
	size_t district_reduce_temp_storage_bytes_ = 0;
	void *customer_reduce_temp_storage_{nullptr};
	size_t customer_reduce_temp_storage_bytes_ = 0;
	void *stock_reduce_temp_storage_{nullptr};
	size_t stock_reduce_temp_storage_bytes_ = 0;

	void *warehouse_scan_temp_storage_{nullptr};
	size_t warehouse_scan_temp_storage_bytes_ = 0;
	void *district_scan_temp_storage_{nullptr};
	size_t district_scan_temp_storage_bytes_ = 0;
	void *customer_scan_temp_storage_{nullptr};
	size_t customer_scan_temp_storage_bytes_ = 0;
	void *stock_scan_temp_storage_{nullptr};
	size_t stock_scan_temp_storage_bytes_ = 0;

	YCSB_query *ycsb_query_h_{nullptr};
	YCSB_query *ycsb_query_filter_h_{nullptr};
	YCSB_query *ycsb_query_d_{nullptr};
	SUBStream_ycsb_result *ycsb_results_d_{nullptr};
	SUBStream_ycsb_result *ycsb_results_h_{nullptr};

	uint32_t *ycsb_update_keys_d_{nullptr};
	uint32_t *ycsb_update_keys_d_sorted_{nullptr};
	uint32_t *ycsb_update_keys_h_sorted_{nullptr};
	SUBStream_ycsb_update_tuple *ycsb_update_results_d_{nullptr};
	SUBStream_ycsb_update_tuple *ycsb_update_results_d_sorted_{nullptr};
	SUBStream_ycsb_update_tuple *ycsb_update_results_h_sorted_{nullptr};
	SUBStream_ycsb_update_tuple *ycsb_update_results_d_uni_{nullptr};
	// uint32_t *ycsb_counts_d_{nullptr};
	uint32_t *ycsb_offsets_d_{nullptr};

	uint32_t *ycsb_unique_keys_out_d_{nullptr};
	uint32_t *ycsb_unique_keys_counts_out_d_{nullptr};
	uint32_t *ycsb_unique_keys_counts_out_filter_d_{nullptr};
	uint32_t *ycsb_num_unique_out_d_{nullptr};


	void *ycsb_encode_temp_storage_{nullptr};
	size_t ycsb_encode_temp_storage_bytes_ = 0;

	void *ycsb_sort_temp_storage_{nullptr};
	size_t ycsb_sort_temp_storage_bytes_ = 0;


	void *ycsb_scan_temp_storage_{nullptr};
	size_t ycsb_scan_temp_storage_bytes_ = 0;

	void clear_auxiliary_struct();

	void prepare_tpcc_kernel(TPCCGPUDatabase *tpcc_db);
#if H2DB_SUBSTREAM_ENABLE_CUSTOMER_VALIDATION
	void validate_tpcc_customer(TPCCGPUDatabase *tpcc_db);
	cudaStream_t customer_validate_stream_{nullptr};
	cudaEvent_t customer_prepare_ready_{nullptr};
#endif

	void prepare_ycsb_kernel();

	void tpcc_async_cpu_process(TPCCGPUDatabase *tpcc_db);
	template <bool Filter>
	void tpcc_async_cpu_process_impl(TPCCGPUDatabase *tpcc_db);

	void tpcc_async_gpu_process(TPCCGPUDatabase *tpcc_db);

	void ycsb_async_cpu_process(YCSBGPUDatabase *ycsb_db);

	void ycsb_async_gpu_process(YCSBGPUDatabase *ycsb_db);

	uint32_t popular_ycsb_threshold{0};
	cudaEvent_t mask_ycsb_popular_key_event;

	uint32_t *ycsb_unique_keys_out_h_{nullptr};
	uint32_t *ycsb_unique_keys_counts_out_h_{nullptr};
	uint32_t *ycsb_unique_keys_counts_out_filter_h_{nullptr};
	uint32_t *ycsb_num_unique_out_h_{nullptr};

#ifdef SUBSTREAM_YCSB_BREAKDOWN
	struct YCSBBatchProfile {
		std::chrono::time_point<std::chrono::high_resolution_clock> t_batch_start;
		std::chrono::time_point<std::chrono::high_resolution_clock> t_gpu_exec_launch;
		std::chrono::time_point<std::chrono::high_resolution_clock> t_copy_wait_start;
		std::chrono::time_point<std::chrono::high_resolution_clock> t_copy_wait_end;
		std::chrono::time_point<std::chrono::high_resolution_clock> t_cpu_assist_start;
		std::chrono::time_point<std::chrono::high_resolution_clock> t_cpu_assist_end;
		std::chrono::time_point<std::chrono::high_resolution_clock> t_batch_end;

		double detect_total_us{0.0};
		double flatten_us{0.0};
		double sort_us{0.0};
		double rle_us{0.0};
		double scan_us{0.0};
		double filter_us{0.0};
		double gpu_exec_us{0.0};
		double copy_wait_us{0.0};
		double cpu_assist_us{0.0};
		double sync_us{0.0};
		double total_wall_us{0.0};
		double gpu_offset_filter_start_us{0.0};
		double gpu_offset_exec_start_us{0.0};

		uint32_t num_unique{0};
		uint32_t offloaded_hot_keys{0};
		uint32_t offloaded_accesses{0};

		bool has_batch_start{false};
		bool has_gpu_exec_launch{false};
		bool has_copy_wait{false};
		bool has_cpu_assist{false};
		bool has_detect{false};
		bool has_scan{false};
		bool has_filter{false};
		bool has_exec{false};
		bool cpu_assist_enabled{false};
		bool overlap_enabled{false};
	};

	cudaEvent_t ycsb_profile_stage_start_{nullptr};
	cudaEvent_t ycsb_profile_flatten_end_{nullptr};
	cudaEvent_t ycsb_profile_sort_end_{nullptr};
	cudaEvent_t ycsb_profile_rle_end_{nullptr};
	cudaEvent_t ycsb_profile_scan_end_{nullptr};
	cudaEvent_t ycsb_profile_filter_start_{nullptr};
	cudaEvent_t ycsb_profile_filter_end_{nullptr};
	cudaEvent_t ycsb_profile_exec_start_{nullptr};
	cudaEvent_t ycsb_profile_exec_end_{nullptr};

	std::vector<YCSBBatchProfile> ycsb_profile_history_;
	YCSBBatchProfile current_ycsb_profile_;

	void finalize_ycsb_breakdown();

	void print_ycsb_breakdown() const;
#endif

	inline size_t estimate_common_gpu_bytes() const {
		size_t bytes = 0;
		bytes += tbl_district_size_ * sizeof(uint32_t); // order_id
		bytes += tbl_district_size_ * sizeof(uint32_t); // neworder_id
		bytes += tbl_district_size_ * sizeof(uint32_t); // history_id
		bytes += tbl_district_size_ * sizeof(uint32_t); // orderline_id
		bytes += batch_size_ * sizeof(uint32_t); // query_offset
		bytes += sizeof(SUBStream_Txn_Aux); // txn_aux_d_
		return bytes;
	}

	inline size_t estimate_tpcc_controller_gpu_bytes() const {
		size_t bytes = 0;
#if H2DB_SUBSTREAM_ENABLE_CUSTOMER_VALIDATION
		bytes += batch_size_ * sizeof(uint8_t) + sizeof(uint32_t); // mask and rejection count
#endif
		bytes += neworder_size_ * sizeof(TPCC_Neworder_query);
		bytes += payment_size_ * sizeof(TPCC_Payment_query);
		bytes += neworder_size_ * sizeof(SUBStream_neworder_result);
		bytes += payment_size_ * sizeof(SUBStream_payment_result);

#ifndef ENABLE_CPU
		bytes += batch_size_ * sizeof(uint32_t); // warehouse_update_keys_d_
		bytes += batch_size_ * sizeof(uint32_t); // warehouse_update_keys_d_sorted_
		bytes += batch_size_ * sizeof(uint32_t); // warehouse_update_keys_d_uni_
		bytes += sizeof(uint32_t); // warehouse_num_runs_d_out_
		bytes += batch_size_ * sizeof(SUBStream_warehouse_update_tuple);
		bytes += batch_size_ * sizeof(SUBStream_warehouse_update_tuple);
		bytes += batch_size_ * sizeof(SUBStream_warehouse_update_tuple);
		bytes += batch_size_ * sizeof(uint32_t); // warehouse_counts_d_
		bytes += batch_size_ * sizeof(uint32_t); // warehouse_offsets_d_

		bytes += batch_size_ * sizeof(uint32_t); // district_update_keys_d_
		bytes += batch_size_ * sizeof(uint32_t); // district_update_keys_d_sorted_
		bytes += batch_size_ * sizeof(uint32_t); // district_update_keys_d_uni_
		bytes += sizeof(uint32_t); // district_num_runs_d_out_
		bytes += batch_size_ * sizeof(SUBStream_district_update_tuple);
		bytes += batch_size_ * sizeof(SUBStream_district_update_tuple);
		bytes += batch_size_ * sizeof(SUBStream_district_update_tuple);
		bytes += batch_size_ * sizeof(uint32_t); // district_counts_d_
		bytes += batch_size_ * sizeof(uint32_t); // district_offsets_d_
#endif

		bytes += batch_size_ * sizeof(uint32_t); // customer_update_keys_d_
		bytes += batch_size_ * sizeof(uint32_t); // customer_update_keys_d_sorted_
		bytes += batch_size_ * sizeof(uint32_t); // customer_update_keys_d_uni_
		bytes += sizeof(uint32_t); // customer_num_runs_d_out_
		bytes += batch_size_ * sizeof(SUBStream_customer_update_tuple);
		bytes += batch_size_ * sizeof(SUBStream_customer_update_tuple);
		bytes += batch_size_ * sizeof(SUBStream_customer_update_tuple);
		bytes += batch_size_ * sizeof(uint32_t); // customer_counts_d_
		bytes += batch_size_ * sizeof(uint32_t); // customer_offsets_d_

		bytes += neworder_size_ * MAX_OL_CNT * sizeof(uint32_t); // stock_update_keys_d_
		bytes += neworder_size_ * MAX_OL_CNT * sizeof(uint32_t); // stock_update_keys_d_sorted_
		bytes += neworder_size_ * MAX_OL_CNT * sizeof(uint32_t); // stock_update_keys_d_uni_
		bytes += sizeof(uint32_t); // stock_num_runs_d_out_
		bytes += neworder_size_ * MAX_OL_CNT * sizeof(SUBStream_stock_update_tuple);
		bytes += neworder_size_ * MAX_OL_CNT * sizeof(SUBStream_stock_update_tuple);
		bytes += neworder_size_ * MAX_OL_CNT * sizeof(SUBStream_stock_update_tuple);
		bytes += neworder_size_ * MAX_OL_CNT * sizeof(uint32_t); // stock_counts_d_
		bytes += neworder_size_ * MAX_OL_CNT * sizeof(uint32_t); // stock_offsets_d_

#ifndef ENABLE_CPU
		bytes += warehouse_sort_temp_storage_bytes_;
		bytes += district_sort_temp_storage_bytes_;
#endif
		bytes += customer_sort_temp_storage_bytes_;
		bytes += stock_sort_temp_storage_bytes_;

#ifndef ENABLE_CPU
		bytes += warehouse_reduce_temp_storage_bytes_;
		bytes += district_reduce_temp_storage_bytes_;
#endif
		bytes += customer_reduce_temp_storage_bytes_;
		bytes += stock_reduce_temp_storage_bytes_;

#ifndef ENABLE_CPU
		bytes += warehouse_scan_temp_storage_bytes_;
		bytes += district_scan_temp_storage_bytes_;
#endif
		bytes += customer_scan_temp_storage_bytes_;
		bytes += stock_scan_temp_storage_bytes_;
		return bytes;
	}

	inline size_t estimate_ycsb_controller_gpu_bytes() const {
		size_t bytes = 0;
#if H2DB_YCSB_ENABLE_SHARD_MIGRATION_EXPERIMENT
		bytes += ycsb_shard_count_ * sizeof(uint32_t);
#if !H2DB_YCSB_MIGRATION_FULL_ROWS
		if (ycsb_migration_values_d_)
			bytes += ycsb_shard_count_ * (1 + H2DB_YCSB_MIGRATION_SHARD_ROWS) * sizeof(uint32_t);
#endif
#endif
		bytes += batch_size_ * sizeof(YCSB_query);
		bytes += batch_size_ * sizeof(SUBStream_ycsb_result);

		bytes += batch_size_ * YCSB_REQ_PER_TXN * sizeof(uint32_t); // ycsb_update_keys_d_
		bytes += batch_size_ * YCSB_REQ_PER_TXN * sizeof(uint32_t); // ycsb_update_keys_d_sorted_
		bytes += batch_size_ * YCSB_REQ_PER_TXN * sizeof(SUBStream_ycsb_update_tuple);
		bytes += batch_size_ * YCSB_REQ_PER_TXN * sizeof(SUBStream_ycsb_update_tuple);
		bytes += batch_size_ * YCSB_REQ_PER_TXN * sizeof(uint32_t); // ycsb_offsets_d_

		bytes += batch_size_ * YCSB_REQ_PER_TXN * sizeof(uint32_t); // ycsb_unique_keys_out_d_
		bytes += batch_size_ * YCSB_REQ_PER_TXN * sizeof(uint32_t); // ycsb_unique_keys_counts_out_d_
		bytes += batch_size_ * YCSB_REQ_PER_TXN * sizeof(uint32_t); // ycsb_unique_keys_counts_out_filter_d_
		bytes += sizeof(uint32_t); // ycsb_num_unique_out_d_

		bytes += ycsb_encode_temp_storage_bytes_;
		bytes += ycsb_sort_temp_storage_bytes_;
		bytes += ycsb_scan_temp_storage_bytes_;
		return bytes;
	}

	inline size_t estimate_gpudatabase_gpu_bytes() const {
		if (config_.benchmark == TPCC) {
			size_t bytes = 0;
			bytes += tbl_warehouse_size_ * sizeof(WAREHOUSE_Table);
			bytes += tbl_district_size_ * sizeof(DISTRICT_Table);
			bytes += tbl_customer_size_ * sizeof(CUSTOMER_Table);
			bytes += tbl_stock_size_ * sizeof(STOCK_Table);
			bytes += tbl_item_size_ * sizeof(ITEM_Table);
			bytes += sizeof(CUSTOMER_clast_index);
			bytes += tbl_customer_size_ * sizeof(int); // customer_clast_index_h_->c_id
			bytes += 1000 * tbl_district_size_ * sizeof(int); // customer_clast_index_h_->c_last_int
			return bytes;
		}
		if (config_.benchmark == YCSB) {
#if H2DB_YCSB_ENABLE_OOC_EXPERIMENT
            const size_t limit = H2DB_YCSB_GPU_TABLE_LIMIT_MB * 1024ULL * 1024ULL;
            if (tbl_ycsb_size * sizeof(YCSB_Table) > limit) {
                const size_t shard_bytes = H2DB_YCSB_MIGRATION_SHARD_ROWS * sizeof(YCSB_Table);
                return (limit / shard_bytes) * shard_bytes + ycsb_shard_count_ * sizeof(int32_t);
            }
#endif
			return tbl_ycsb_size * sizeof(YCSB_Table);
		}
		return 0;
	}

	inline size_t estimate_controller_gpu_bytes() const {
		size_t bytes = estimate_common_gpu_bytes();
		if (config_.benchmark == TPCC) {
			bytes += estimate_tpcc_controller_gpu_bytes();
		} else if (config_.benchmark == YCSB) {
			bytes += estimate_ycsb_controller_gpu_bytes();
		}
		return bytes;
	}

	inline double bytes_to_mib(size_t bytes) const {
		return static_cast<double>(bytes) / (1024.0 * 1024.0);
	}

	inline void PrintGpuMemoryUsage() const {
		const size_t gpudatabase_bytes = estimate_gpudatabase_gpu_bytes();
		const size_t controller_bytes = estimate_controller_gpu_bytes();
		const size_t total_bytes = gpudatabase_bytes + controller_bytes;

		auto old_flags = std::cout.flags();
		auto old_precision = std::cout.precision();

		std::cout << std::fixed << std::setprecision(2);
		std::cout << "  [SUBStreamHandle] GPUDatabase GPU footprint: "
				<< bytes_to_mib(gpudatabase_bytes) << " MiB" << std::endl;
		std::cout << "  [SUBStreamHandle] SUBStream GPU footprint: "
				<< bytes_to_mib(controller_bytes) << " MiB";
		if (config_.benchmark == TPCC) {
			std::cout << " (common " << bytes_to_mib(estimate_common_gpu_bytes())
					<< " MiB + tpcc " << bytes_to_mib(estimate_tpcc_controller_gpu_bytes()) << " MiB)";
		} else if (config_.benchmark == YCSB) {
			std::cout << " (common " << bytes_to_mib(estimate_common_gpu_bytes())
					<< " MiB + ycsb " << bytes_to_mib(estimate_ycsb_controller_gpu_bytes()) << " MiB)";
		}
		std::cout << std::endl;
		std::cout << "  [SUBStreamHandle] Total estimated GPU footprint: "
				<< bytes_to_mib(total_bytes) << " MiB" << std::endl;

		std::cout.flags(old_flags);
		std::cout.precision(old_precision);

		::PrintGpuMemoryUsage();
	}

	void detect_ycsb();

#if H2DB_SUBSTREAM_ENABLE_EVENT_STATS

	cudaEvent_t start_flatten_cust, stop_flatten_cust;
	cudaEvent_t start_prepare_cust, stop_prepare_cust;
	cudaEvent_t start_exec_cust, stop_exec_cust;

	cudaEvent_t start_flatten_stock, stop_flatten_stock;
	cudaEvent_t start_prepare_stock, stop_prepare_stock;
	cudaEvent_t start_exec_stock, stop_exec_stock;

	std::vector<double> time_flatten_cust;
	std::vector<double> time_prepare_cust;
	std::vector<double> time_exec_cust;

	std::vector<double> time_flatten_stock;
	std::vector<double> time_prepare_stock;
	std::vector<double> time_exec_stock;
	std::vector<double> time_exec;
	std::vector<double> time_cpu_exec;

	struct BatchProfile {
		// --- CPU 时间戳 (Anchors) ---
		std::chrono::time_point<std::chrono::high_resolution_clock> t_flatten_cust_start;
		std::chrono::time_point<std::chrono::high_resolution_clock> t_flatten_stock_start;
		std::chrono::time_point<std::chrono::high_resolution_clock> t_prepare_cust_start;
		std::chrono::time_point<std::chrono::high_resolution_clock> t_prepare_stock_start;
		std::chrono::time_point<std::chrono::high_resolution_clock> t_exec_cust_start;
		std::chrono::time_point<std::chrono::high_resolution_clock> t_exec_stock_start;
		std::chrono::time_point<std::chrono::high_resolution_clock> t_cpu_active_start;
		std::chrono::time_point<std::chrono::high_resolution_clock> t_cpu_active_end;
		std::chrono::time_point<std::chrono::high_resolution_clock> t_sync_end;

		double gpu_flatten_cust = 0.0f;
		double gpu_flatten_stock = 0.0f;
		double gpu_prepare_cust = 0.0f;
		double gpu_prepare_stock = 0.0f;
		double gpu_exec_cust = 0.0f;
		double gpu_exec_stock = 0.0f;

		// --- [新增] GPU 相对开始时间 (Offset relative to GPU Start) ---
		// 这将精确反映 GPU 实际上是什么时候开始跑这些 Kernel 的
		double gpu_offset_start_flatten_cust = 0.0f; // 这里的基准通常为 0
		double gpu_offset_start_prepare_cust = 0.0f;
		double gpu_offset_start_exec_cust = 0.0f;

		double gpu_offset_start_flatten_stock = 0.0f;
		double gpu_offset_start_prepare_stock = 0.0f;
		double gpu_offset_start_exec_stock = 0.0f;

		// --- 辅助计算属性 ---
		long long cpu_active_us() const {
			return std::chrono::duration_cast<std::chrono::microseconds>(t_cpu_active_end - t_cpu_active_start).count();
		}

		long long total_batch_us() const {
			return std::chrono::duration_cast<std::chrono::microseconds>(t_sync_end - t_flatten_cust_start).count();
		}
	};

	// 全局或类成员变量，用于存储所有 Batch 的历史数据
	std::vector<BatchProfile> profile_history;
	BatchProfile current_profile;

	double GetPercentile(std::vector<double> &data, double percentile) {
		if (data.empty()) return 0.0;
		std::sort(data.begin(), data.end());
		size_t index = static_cast<size_t>(percentile * (data.size() - 1));
		return data[index];
	}

	void PrintOverlapAnalysis(const std::vector<BatchProfile> &history) {
		if (history.empty()) {
			std::cout << "[HOTS-STAT] No batch data recorded." << std::endl;
			return;
		}

		// ---------------------------------------------------------
		// 1. 数据聚合与预处理 (Data Aggregation)
		// ---------------------------------------------------------
		std::vector<double> v_cpu_active, v_gpu_total, v_total_wall;
		std::vector<double> v_gpu_flat_cust, v_gpu_prepare_cust, v_gpu_exec_cust;
		std::vector<double> v_gpu_flat_stock, v_gpu_prepare_stock, v_gpu_exec_stock;

		for (const auto &p: history) {
			double g_total = p.gpu_flatten_cust + p.gpu_prepare_cust + p.gpu_exec_cust +
			                 p.gpu_flatten_stock + p.gpu_prepare_stock + p.gpu_exec_stock;

			v_cpu_active.push_back((double) p.cpu_active_us());
			v_gpu_total.push_back(g_total);
			v_total_wall.push_back((double) p.total_batch_us());

			v_gpu_flat_cust.push_back(p.gpu_flatten_cust);
			v_gpu_prepare_cust.push_back(p.gpu_prepare_cust);
			v_gpu_exec_cust.push_back(p.gpu_exec_cust);
			v_gpu_flat_stock.push_back(p.gpu_flatten_stock);
			v_gpu_prepare_stock.push_back(p.gpu_prepare_stock);
			v_gpu_exec_stock.push_back(p.gpu_exec_stock);
		}

		// ---------------------------------------------------------
		// 2. 打印延迟分布 (Latency Distribution P50/P90/P99)
		// ---------------------------------------------------------
		std::cout << "\n================= HOTS PERFORMANCE METRICS (N=" << history.size() << ") =================" <<
				std::endl;
		std::cout << std::fixed << std::setprecision(1);
		std::cout << std::left << std::setw(25) << "Metric (us)"
				<< std::setw(12) << "P50"
				<< std::setw(12) << "P90"
				<< std::setw(12) << "P99" << std::endl;
		std::cout << "-------------------------------------------------------------" << std::endl;

		auto print_row = [this](std::string label, std::vector<double> &v) {
			std::cout << std::left << std::setw(25) << label
					<< std::setw(12) << GetPercentile(v, 0.50)
					<< std::setw(12) << GetPercentile(v, 0.90)
					<< std::setw(12) << GetPercentile(v, 0.99) << std::endl;
		};

		print_row("GPU Total (Kernel)", v_gpu_total);
		print_row("GPU Flatten (Cust)", v_gpu_flat_cust);
		print_row("GPU Flatten (Stock)", v_gpu_flat_stock);
		print_row("GPU Prepare (Cust)", v_gpu_prepare_cust);
		print_row("GPU Prepare (Stock)", v_gpu_prepare_stock);
		print_row("GPU Exec (Cust)", v_gpu_exec_cust);
		print_row("GPU Exec (Stock)", v_gpu_exec_stock);
		std::cout << "-------------------------------------------------------------" << std::endl;
		print_row("CPU Active (Hot)", v_cpu_active);
		std::cout << "-------------------------------------------------------------" << std::endl;
		print_row("Total Wall Clock", v_total_wall);

		// ---------------------------------------------------------
		// 3. 流水线重叠分析 (Co-Execution Overlap Analysis) - 取最新的 Batch
		// ---------------------------------------------------------
		const auto &last = history.back();
		double last_cpu_us = (double) last.cpu_active_us();
		double last_gpu_us = v_gpu_total.back();
		double last_wall_us = (double) last.total_batch_us();
		double theoretical_sum = last_cpu_us + last_gpu_us;
		double saved_time = theoretical_sum - last_wall_us;

		// 修正：如果 saved_time 计算结果极其微小或负数(由于计时误差)，修正为0
		if (saved_time < 0) saved_time = 0;

		std::cout << "\n================= CO-EXECUTION ANALYSIS (LATEST BATCH) ===============" << std::endl;
		std::cout << "Theoretical Serial Time : " << theoretical_sum << " us (CPU + GPU)" << std::endl;
		std::cout << "Actual Measured Time    : " << last_wall_us << " us (End - Start)" << std::endl;
		std::cout << "Time Hidden by Pipeline : " << saved_time << " us" << std::endl;

		double overlap_ratio = (saved_time / theoretical_sum) * 100.0;
		std::cout << "Overlap Efficiency      : " << overlap_ratio << "%" << std::endl;

		// ---------------------------------------------------------
		// 4. 数据导出 (Data Export for External Plotting)
		// ---------------------------------------------------------
		std::cout << "\n================= TIMELINE DATA (CSV FORMAT) ==============" << std::endl;
		std::cout << "Event_Label,Offset_us,Category,Type" << std::endl; // 增加 Type 列区分 CPU/GPU

		auto t0 = last.t_flatten_cust_start; // CPU 时间轴的 T0
		auto get_cpu_offset = [&](auto t) {
			return std::chrono::duration_cast<std::chrono::microseconds>(t - t0).count();
		};

		// --- 1. CPU Launch Timeline (CPU 什么时候提交的命令) ---
		std::cout << "CPU_Launch_Flatten_Cust," << get_cpu_offset(last.t_flatten_cust_start) << ",CPU_Launch,Point" <<
				std::endl;
		std::cout << "CPU_Launch_Flatten_Stock," << get_cpu_offset(last.t_flatten_stock_start) << ",CPU_Launch,Point" <<
				std::endl;
		std::cout << "CPU_Launch_Prepare_Cust," << get_cpu_offset(last.t_prepare_cust_start) << ",CPU_Launch,Point" <<
				std::endl;
		std::cout << "CPU_Launch_Prepare_Stock," << get_cpu_offset(last.t_prepare_stock_start) << ",CPU_Launch,Point" <<
				std::endl;
		std::cout << "CPU_Launch_Exec_Cust," << get_cpu_offset(last.t_exec_cust_start) << ",CPU_Launch,Point" <<
				std::endl;
		std::cout << "CPU_Launch_Exec_Stock," << get_cpu_offset(last.t_exec_stock_start) << ",CPU_Launch,Point" <<
				std::endl;

		// CPU Active Work
		std::cout << "CPU_Active_Work_Start," << get_cpu_offset(last.t_cpu_active_start) << ",CPU_Work,Range_Start" <<
				std::endl;
		std::cout << "CPU_Active_Work_End," << get_cpu_offset(last.t_cpu_active_end) << ",CPU_Work,Range_End" <<
				std::endl;

		// --- 2. GPU Execution Timeline (GPU 实际上什么时候开始跑的) ---
		// 这些时间戳是相对于 GPU T0 (start_flatten_cust) 的
		// 在图表中，你可以将 GPU_Start_Flatten_Cust 对齐到 CPU_Launch_Flatten_Cust
		// 或者观察它们之间的延迟

		std::cout << "GPU_Start_Flatten_Cust," << last.gpu_offset_start_flatten_cust << ",GPU_Exec,Range_Start" <<
				std::endl;
		std::cout << "GPU_End_Flatten_Cust," << (last.gpu_offset_start_flatten_cust + last.gpu_flatten_cust) <<
				",GPU_Exec,Range_End" << std::endl;

		std::cout << "GPU_Start_Prepare_Cust," << last.gpu_offset_start_prepare_cust << ",GPU_Exec,Range_Start" <<
				std::endl;
		std::cout << "GPU_End_Prepare_Cust," << (last.gpu_offset_start_prepare_cust + last.gpu_prepare_cust) <<
				",GPU_Exec,Range_End" << std::endl;

		std::cout << "GPU_Start_Exec_Cust," << last.gpu_offset_start_exec_cust << ",GPU_Exec,Range_Start" << std::endl;
		std::cout << "GPU_End_Exec_Cust," << (last.gpu_offset_start_exec_cust + last.gpu_exec_cust) <<
				",GPU_Exec,Range_End" << std::endl;

		if (neworder_size_ > 0) {
			std::cout << "GPU_Start_Flatten_Stock," << last.gpu_offset_start_flatten_stock << ",GPU_Exec,Range_Start" <<
					std::endl;
			std::cout << "GPU_End_Flatten_Stock," << (last.gpu_offset_start_flatten_stock + last.gpu_flatten_stock) <<
					",GPU_Exec,Range_End" << std::endl;

			std::cout << "GPU_Start_Prepare_Stock," << last.gpu_offset_start_prepare_stock << ",GPU_Exec,Range_Start" <<
					std::endl;
			std::cout << "GPU_End_Prepare_Stock," << (last.gpu_offset_start_prepare_stock + last.gpu_prepare_stock) <<
					",GPU_Exec,Range_End" << std::endl;

			std::cout << "GPU_Start_Exec_Stock," << last.gpu_offset_start_exec_stock << ",GPU_Exec,Range_Start" <<
					std::endl;
			std::cout << "GPU_End_Exec_Stock," << (last.gpu_offset_start_exec_stock + last.gpu_exec_stock) <<
					",GPU_Exec,Range_End" << std::endl;
		}
	}
#endif
};

__global__ void flatten_warehouse_updates_kernel(
	int neworder_cnt, int payment_cnt,
	TPCC_Neworder_query *neworder_query,
	TPCC_Payment_query *payment_query,
	SUBStream_neworder_result *neworder_results,
	SUBStream_payment_result *payment_results,
	SUBStream_Txn_Aux *txn_aux,
	uint32_t *out_keys,
	SUBStream_warehouse_update_tuple *out_vals);

__global__ void flatten_district_updates_kernel(
	int neworder_cnt, int payment_cnt,
	TPCC_Neworder_query *neworder_query,
	TPCC_Payment_query *payment_query,
	SUBStream_neworder_result *neworder_results,
	SUBStream_payment_result *payment_results,
	SUBStream_Txn_Aux *txn_aux,
	uint32_t *out_keys,
	SUBStream_district_update_tuple *out_vals);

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
);

__global__ void flatten_stock_updates_kernel(
	int neworder_cnt, int payment_cnt,
	TPCC_Neworder_query *neworder_query,
	TPCC_Payment_query *payment_query,
	SUBStream_neworder_result *neworder_results,
	SUBStream_payment_result *payment_results,
	SUBStream_Txn_Aux *txn_aux,
	uint32_t *out_keys,
	SUBStream_stock_update_tuple *out_vals,
	ITEM_Table *item_table);

// Compile away mask reads/branches on the common all-valid path.
template <bool Filter>
__host__ __device__ __forceinline__ bool substream_txn_valid(const uint8_t *mask, uint32_t txn_id)
{
    if constexpr (Filter) return mask[txn_id] != 0;
    return true;
}

// Filter=true requires a final non-null mask; Filter=false never reads it.
template <bool Filter = false>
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
);

template <bool Filter = false>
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
);

template <bool Filter = false>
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
);

__global__ void SUBStream_execute_stock_kernel(
	uint32_t *num_unique,
	uint32_t *unique_keys,
	uint32_t *counts,
	uint32_t *offsets,
	SUBStream_stock_update_tuple *sorted_vals,
	STOCK_Table *stock_table
);

__global__ void mask_ycsb_popular_key_kernel(
	uint32_t *num_unique,
	uint32_t *unique_keys,
	uint32_t *counts,
	uint32_t *counts_filter,
	uint32_t freq_threshold);

__global__ void flatten_ycsb_updates_kernel(
	int batch_size,
	YCSB_query *ycsb_query,
	SUBStream_ycsb_result *ycsb_results,
	SUBStream_Txn_Aux *txn_aux,
	uint32_t *out_keys,
	SUBStream_ycsb_update_tuple *out_vals);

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
);

#if H2DB_SUBSTREAM_ENABLE_CUSTOMER_VALIDATION
// One thread owns each customer segment. Flatten places tuples at txn_id and
// stable SortPairs preserves that order within each customer. Each transaction
// has exactly one customer tuple, hence a single writer to txn_valid[txn_id].
static __global__ void validate_customer_balance_kernel(
    const uint32_t *num_unique, const uint32_t *keys,
    const uint32_t *counts, const uint32_t *offsets,
    const SUBStream_customer_update_tuple *values,
    const CUSTOMER_Table *customers, uint8_t *txn_valid, uint32_t *rejected_count, double minimum_balance)
{
    const uint32_t segment = blockIdx.x * blockDim.x + threadIdx.x;
    if (segment >= *num_unique || keys[segment] == 0xffffffffu)
        return;

    double balance = customers[keys[segment]].C_BALANCE;
    const uint32_t begin = offsets[segment];
    uint32_t rejected = 0;
    for (uint32_t i = 0; i < counts[segment]; ++i) {
        const auto &value = values[begin + i];
        bool valid = true;
        // NewOrder emits a zero customer delta; only Payment is validated.
        if (value.c_payment_cnt != 0) {
            const double candidate = balance + value.c_balance;
            valid = isfinite(candidate) && candidate >= minimum_balance;
            if (valid) balance = candidate;
            else ++rejected;
        }
        // Every transaction has exactly one tuple, so no initial memset is needed.
        txn_valid[value.txn_id] = valid ? 1 : 0;
    }
    // No atomics on all-valid segments; accumulate once per rejected segment.
    if (rejected) atomicAdd(rejected_count, rejected);
}
#endif

#endif //SUBSTREAMHANDLE_CUH

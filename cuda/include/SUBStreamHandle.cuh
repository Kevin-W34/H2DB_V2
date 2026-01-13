#pragma once

#ifndef SUBSTREAMHANDLE_CUH
#define SUBSTREAMHANDLE_CUH

#include <vector>

#include "tpcc_config.h"
#include "tpcc_schema.h"
#include "tpcc_query.h"
#include "workload_config.h"
#include "GPUDatabase.cuh"

#define ENABLE_SSSR 1

#define EVENT_STATISTICS 1

#define SUBSTREAM_POPULAR_KEY_MASK 0xffffffff
#define SUBSTREAM_POPULAR_KEY_THRESHOLD 8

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

struct alignas(16) SUBStream_customer_update_tuple {
	double c_balance;
	double c_ytd_payment;
	uint64_t c_payment_cnt;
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
	cudaStream_t copy_stream_;
	cudaStream_t exec_stream_;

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

	void *customer_sort_temp_storage_{nullptr};
	size_t customer_sort_temp_storage_bytes_ = 0;
	void *stock_sort_temp_storage_{nullptr};
	size_t stock_sort_temp_storage_bytes_ = 0;

	void *customer_reduce_temp_storage_{nullptr};
	size_t customer_reduce_temp_storage_bytes_ = 0;
	void *stock_reduce_temp_storage_{nullptr};
	size_t stock_reduce_temp_storage_bytes_ = 0;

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

	void prepare_tpcc_kernel();

	void prepare_ycsb_kernel();

	void tpcc_async_cpu_process(TPCCGPUDatabase *tpcc_db);

	void ycsb_async_cpu_process(YCSBGPUDatabase *ycsb_db);

	uint32_t popular_ycsb_threshold{0};
	cudaEvent_t mask_ycsb_popular_key_event;

	uint32_t *ycsb_unique_keys_out_h_{nullptr};
	uint32_t *ycsb_unique_keys_counts_out_h_{nullptr};
	uint32_t *ycsb_unique_keys_counts_out_filter_h_{nullptr};
	uint32_t *ycsb_num_unique_out_h_{nullptr};

	void detect_ycsb();

#ifdef EVENT_STATISTICS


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
#endif
};

__global__ void flatten_customer_updates_kernel(
	int neworder_cnt, int payment_cnt,
	TPCC_Neworder_query *neworder_query,
	TPCC_Payment_query *payment_query,
	SUBStream_neworder_result *neworder_results,
	SUBStream_payment_result *payment_results,
	SUBStream_Txn_Aux *txn_aux,
	uint32_t *out_keys,
	SUBStream_customer_update_tuple *out_vals,
	const CUSTOMER_clast_index *customer_clast_index);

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

__global__ void SUBStream_execute_customer_kernel(
	uint32_t *num_unique,
	uint32_t *unique_keys,
	uint32_t *counts,
	uint32_t *offsets,
	SUBStream_customer_update_tuple *sorted_customer_vals,
	CUSTOMER_Table *customer_table);

__global__ void SUBStream_execute_stock_kernel(
	uint32_t *num_unique,
	uint32_t *unique_keys,
	uint32_t *counts,
	uint32_t *offsets,
	SUBStream_stock_update_tuple *sorted_stock_vals,
	STOCK_Table *stock_table);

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
	YCSB_Table *ycsb_table);

#endif //SUBSTREAMHANDLE_CUH

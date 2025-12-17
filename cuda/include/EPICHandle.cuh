#pragma once

#ifndef EPICHANDLE_CUH
#define EPICHANDLE_CUH

#include "tpcc_config.h"
#include "tpcc_schema.h"
#include "tpcc_query.h"
#include "workload_config.h"
#include "GPUDatabase.cuh"

struct alignas(16) EPIC_Txn_Aux {
	uint32_t *order_id;
	uint32_t *neworder_id;
	uint32_t *history_id;
	uint32_t *orderline_id;
	uint32_t *query_offset;
	uint32_t commit_cnt;
	uint32_t abort_cnt;
};

struct alignas(16) EPIC_neworder_result {
	double w_tax;
	double d_tax;
	uint64_t c_discount;
	ORDER_Table order;
	uint32_t order_id;
	NEWORDER_Table neworder;
	uint32_t neworder_id;
	uint64_t i_price[MAX_OL_CNT];
	uint32_t s_offset[MAX_OL_CNT];
	uint64_t s_quantity[MAX_OL_CNT];
	uint64_t s_ytd[MAX_OL_CNT];
	uint64_t s_remote_cnt[MAX_OL_CNT];
	ORDERLINE_Table orderline[MAX_OL_CNT];
	uint32_t orderline_id[MAX_OL_CNT];
	uint32_t raw, war, waw;
};

struct alignas(16) EPIC_payment_result {
	double w_ytd;
	double d_ytd;
	double c_balance;
	double c_ytd_payment;
	uint32_t c_id;
	uint32_t history_id;
	uint32_t raw, war, waw;
};

struct alignas(16) EPIC_Result {
	uint32_t commit_cnt;
	uint32_t abort_cnt;
};

enum EPIC_OP : uint8_t {
	WRITE,
	READ,
	NONE
};

struct alignas(16) EPIC_warehouse_version {
	EPIC_OP op;
	double w_tax;
	double w_ytd;
};

struct alignas(16) EPIC_district_version {
	EPIC_OP op;
	double d_tax;
	double d_ytd;
};

struct alignas(16) EPIC_customer_version {
	EPIC_OP op;
	double c_balance;
	double c_ytd_payment;
	uint64_t c_payment_cnt;
};

struct alignas(16) EPIC_stock_version {
	EPIC_OP op;
	uint64_t s_quantity;
	uint64_t s_ytd;
	uint64_t s_order_cnt;
	uint64_t s_remote_cnt;
};

class EPICHandle {
public:
	EPICHandle(const WorkloadConfig &config);

	~EPICHandle();

	void import(void *export_queries, TPCC_OP type);

	void print_stats();

	void run(void *gpu_db_handle);

	void get_results(uint32_t &commit_cnt, uint32_t &abort_cnt);

private:
	WorkloadConfig config_;
	cudaStream_t copy_stream_;
	cudaStream_t exec_stream_;

	cudaStream_t n_w_stream_;
	cudaStream_t n_d_stream_;
	cudaStream_t n_c_stream_;
	cudaStream_t n_s_stream_;
	cudaStream_t p_w_stream_;
	cudaStream_t p_d_stream_;
	cudaStream_t p_c_stream_;

	cudaStream_t warehouse_stream_;
	cudaStream_t district_stream_;
	cudaStream_t customer_stream_;
	cudaStream_t stock_stream_;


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

	uint32_t batch_cnt_{0};
	uint32_t commit_cnt_{0};
	uint32_t abort_cnt_{0};
	uint64_t total_commit_cnt_{0};
	uint64_t total_abort_cnt_{0};
	uint64_t copy_time_{0};
	uint64_t exec_time_{0};

	TPCC_Neworder_query *neworder_query_d_{nullptr};
	TPCC_Payment_query *payment_query_d_{nullptr};
	EPIC_neworder_result *neworder_results_d_{nullptr};
	EPIC_payment_result *payment_results_d_{nullptr};

	TPCC_Neworder_query *neworder_query_h_{nullptr};
	TPCC_Payment_query *payment_query_h_{nullptr};
	EPIC_neworder_result *neworder_results_h_{nullptr};
	EPIC_payment_result *payment_results_h_{nullptr};

	EPIC_Txn_Aux *txn_aux_h_{nullptr};
	EPIC_Txn_Aux *txn_aux_d_{nullptr};

	uint32_t *warehouse_flag_d_{nullptr};
	uint32_t *warehouse_writes_before_d_{nullptr};
	uint32_t *warehouse_writes_after_d_{nullptr};
	uint32_t *warehouse_keys_d_{nullptr};
	uint32_t *warehouse_keys_d_sorted_{nullptr};
	EPIC_warehouse_version *warehouse_versions_d_{nullptr};
	EPIC_warehouse_version *warehouse_versions_d_sorted_{nullptr};

	uint32_t *district_flag_d_{nullptr};
	uint32_t *district_writes_before_d_{nullptr};
	uint32_t *district_writes_after_d_{nullptr};
	uint32_t *district_keys_d_{nullptr};
	uint32_t *district_keys_d_sorted_{nullptr};
	EPIC_district_version *district_versions_d_{nullptr};
	EPIC_district_version *district_versions_d_sorted_{nullptr};

	uint32_t *customer_flag_d_{nullptr};
	uint32_t *customer_writes_before_d_{nullptr};
	uint32_t *customer_writes_after_d_{nullptr};
	uint32_t *customer_keys_d_{nullptr};
	uint32_t *customer_keys_d_sorted_{nullptr};
	EPIC_customer_version *customer_versions_d_{nullptr};
	EPIC_customer_version *customer_versions_d_sorted_{nullptr};

	uint32_t *stock_flag_d_{nullptr};
	uint32_t *stock_writes_before_d_{nullptr};
	uint32_t *stock_writes_after_d_{nullptr};
	uint32_t *stock_keys_d_{nullptr};
	uint32_t *stock_keys_d_sorted_{nullptr};
	EPIC_stock_version *stock_versions_d_{nullptr};
	EPIC_stock_version *stock_versions_d_sorted_{nullptr};

	void *warehouse_sort_temp_storage_{nullptr};
	size_t warehouse_sort_temp_storage_bytes_ = 0;
	void *district_sort_temp_storage_{nullptr};
	size_t district_sort_temp_storage_bytes_ = 0;
	void *customer_sort_temp_storage_{nullptr};
	size_t customer_sort_temp_storage_bytes_ = 0;
	void *stock_sort_temp_storage_{nullptr};
	size_t stock_sort_temp_storage_bytes_ = 0;

	void *warehouse_scan_temp_storage_{nullptr};
	size_t warehouse_scan_temp_storage_bytes_ = 0;
	void *district_scan_temp_storage_{nullptr};
	size_t district_scan_temp_storage_bytes_ = 0;
	void *customer_scan_temp_storage_{nullptr};
	size_t customer_scan_temp_storage_bytes_ = 0;
	void *stock_scan_temp_storage_{nullptr};
	size_t stock_scan_temp_storage_bytes_ = 0;

	void clear_auxiliary_struct();

	void prepare_kernel();
};

__global__ void mark_neworder_warehouse_kernel(
	int neworder_cnt, int payment_cnt,
	TPCC_Neworder_query *neworder_query,
	TPCC_Payment_query *payment_query,
	EPIC_neworder_result *neworder_results,
	EPIC_payment_result *payment_results,
	EPIC_Txn_Aux *txn_aux,
	uint32_t *out_keys,
	uint32_t *out_flags,
	EPIC_warehouse_version *out_vals);

__global__ void mark_neworder_district_kernel(
	int neworder_cnt, int payment_cnt,
	TPCC_Neworder_query *neworder_query,
	TPCC_Payment_query *payment_query,
	EPIC_neworder_result *neworder_results,
	EPIC_payment_result *payment_results,
	EPIC_Txn_Aux *txn_aux,
	uint32_t *out_keys,
	uint32_t *out_flags,
	EPIC_district_version *out_vals);

__global__ void mark_neworder_customer_kernel(
	int neworder_cnt, int payment_cnt,
	TPCC_Neworder_query *neworder_query,
	TPCC_Payment_query *payment_query,
	EPIC_neworder_result *neworder_results,
	EPIC_payment_result *payment_results,
	EPIC_Txn_Aux *txn_aux,
	uint32_t *out_keys,
	uint32_t *out_flags,
	EPIC_customer_version *out_vals);

__global__ void mark_neworder_stock_kernel(
	int neworder_cnt, int payment_cnt,
	TPCC_Neworder_query *neworder_query,
	TPCC_Payment_query *payment_query,
	EPIC_neworder_result *neworder_results,
	EPIC_payment_result *payment_results,
	EPIC_Txn_Aux *txn_aux,
	uint32_t *out_keys,
	uint32_t *out_flags,
	EPIC_stock_version *out_vals,
	ITEM_Table *item_table);

__global__ void mark_payment_warehouse_kernel(
	int neworder_cnt, int payment_cnt,
	TPCC_Neworder_query *neworder_query,
	TPCC_Payment_query *payment_query,
	EPIC_neworder_result *neworder_results,
	EPIC_payment_result *payment_results,
	EPIC_Txn_Aux *txn_aux,
	uint32_t *out_keys,
	uint32_t *out_flags,
	EPIC_warehouse_version *out_vals);

__global__ void mark_payment_district_kernel(
	int neworder_cnt, int payment_cnt,
	TPCC_Neworder_query *neworder_query,
	TPCC_Payment_query *payment_query,
	EPIC_neworder_result *neworder_results,
	EPIC_payment_result *payment_results,
	EPIC_Txn_Aux *txn_aux,
	uint32_t *out_keys,
	uint32_t *out_flags,
	EPIC_district_version *out_vals);

__global__ void mark_payment_customer_kernel(
	int neworder_cnt, int payment_cnt,
	TPCC_Neworder_query *neworder_query,
	TPCC_Payment_query *payment_query,
	EPIC_neworder_result *neworder_results,
	EPIC_payment_result *payment_results,
	EPIC_Txn_Aux *txn_aux,
	uint32_t *out_keys,
	uint32_t *out_flags,
	EPIC_customer_version *out_vals,
	const CUSTOMER_clast_index *customer_clast_index);

#endif //EPICHANDLE_CUH

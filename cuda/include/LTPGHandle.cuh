#pragma once

#ifndef LTPGHANDLE_CUH
#define LTPGHANDLE_CUH

#include "tpcc_config.h"
#include "tpcc_schema.h"
#include "tpcc_query.h"
#include "workload_config.h"
#include "GPUDatabase.cuh"

#define LTPG_POPULAR_RANGE 100


struct LTPG_Conflict_Marker {
	uint32_t w_txn_id_;
	uint32_t r_txn_id_;
};

struct LTPG_Txn_Aux {
	uint32_t *order_id;
	uint32_t *neworder_id;
	uint32_t *history_id;
	uint32_t *orderline_id;
	uint32_t commit_cnt;
	uint32_t abort_cnt;
};

struct alignas(16) LTPG_neworder_result {
	double w_tax;
	double d_tax;
	uint64_t c_discount;
	ORDER_Table order;
	uint32_t order_id;
	NEWORDER_Table neworder;
	uint32_t neworder_id;
	uint64_t i_price[MAX_OL_CNT];
	uint64_t s_quantity[MAX_OL_CNT];
	uint64_t s_ytd[MAX_OL_CNT];
	uint64_t s_remote_cnt[MAX_OL_CNT];
	ORDERLINE_Table orderline[MAX_OL_CNT];
	uint32_t orderline_id[MAX_OL_CNT];
	uint32_t raw, war, waw;
};

struct alignas(16) LTPG_payment_result {
	double w_ytd;
	double d_ytd;
	double c_balance;
	double c_ytd_payment;
	uint32_t c_id;
	uint32_t history_id;
	uint32_t raw, war, waw;
};

struct LTPG_ycsb_result {
	uint32_t raw, war, waw;
};


struct LTPG_Result {
	uint32_t commit_cnt;
	uint32_t abort_cnt;
};

class LTPGHandle {
public:
	LTPGHandle(const WorkloadConfig &config);

	~LTPGHandle();

	void import_tpcc(void *export_queries, TPCC_OP type);

	void import_ycsb(void *export_queries);

	void print_stats();

	void run(void *gpu_db_handle);

	void get_results(uint32_t &commit_cnt, uint32_t &abort_cnt);

private:
	WorkloadConfig config_;
	cudaStream_t copy_stream_;
	cudaStream_t exec_stream_;

	cudaStream_t n_stream_;
	cudaStream_t p_stream_;

	cudaStream_t w_n_stream_;
	cudaStream_t d_n_stream_;
	cudaStream_t c_n_stream_;
	cudaStream_t s_n_stream_;
	cudaStream_t w_p_stream_;
	cudaStream_t d_p_stream_;
	cudaStream_t c_p_stream_;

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
	LTPG_Txn_Aux res{};

	TPCC_Neworder_query *neworder_query_d_{nullptr};
	TPCC_Payment_query *payment_query_d_{nullptr};
	LTPG_neworder_result *neworder_results_d_{nullptr};
	LTPG_payment_result *payment_results_d_{nullptr};

	LTPG_Txn_Aux *txn_aux_h_{nullptr};
	LTPG_Txn_Aux *txn_aux_d_{nullptr};

	LTPG_Conflict_Marker *tbl_warehouse_marker_d_{nullptr};
	LTPG_Conflict_Marker *tbl_district_marker_d_{nullptr};
	LTPG_Conflict_Marker *tbl_customer_marker_d_{nullptr};
	LTPG_Conflict_Marker *tbl_history_marker_d_{nullptr};
	LTPG_Conflict_Marker *tbl_neworder_marker_d_{nullptr};
	LTPG_Conflict_Marker *tbl_order_marker_d_{nullptr};
	LTPG_Conflict_Marker *tbl_orderline_marker_d_{nullptr};
	LTPG_Conflict_Marker *tbl_item_marker_d_{nullptr};
	LTPG_Conflict_Marker *tbl_stock_marker_d_{nullptr};

	YCSB_query *ycsb_query_d_{nullptr};
	size_t tbl_ycsb_size_{0};
	LTPG_Conflict_Marker *tbl_ycsb_marker_d_{nullptr};
	LTPG_ycsb_result *ycsb_results_d_{nullptr};

	void clear_auxiliary_struct();
};

__device__ inline void ltpg_write_conflict_marker(
	int idx,
	LTPG_Conflict_Marker *marker,
	unsigned int txn_id) {
	atomicMin(&marker[idx].w_txn_id_, txn_id);
}

__device__ inline void ltpg_read_conflict_marker(
	int idx,
	LTPG_Conflict_Marker *marker,
	unsigned int txn_id) {
	atomicMin(&marker[idx].r_txn_id_, txn_id);
}

__global__ void LTPG_execute_kernel(
	WAREHOUSE_Table *warehouse_table, DISTRICT_Table *district_table,
	CUSTOMER_Table *customer_table, HISTORY_Table *history_table,
	NEWORDER_Table *neworder_table, ORDER_Table *order_table,
	ORDERLINE_Table *orderline_table, STOCK_Table *stock_table,
	ITEM_Table *item_table, const CUSTOMER_clast_index *customer_clast_index,
	uint32_t neworder_cnt, uint32_t payment_cnt,
	TPCC_Neworder_query *neworder_queries,
	TPCC_Payment_query *payment_queries,
	LTPG_neworder_result *neworder_results,
	LTPG_payment_result *payment_results,
	LTPG_Txn_Aux *result,
	LTPG_Conflict_Marker *warehouse_cm, LTPG_Conflict_Marker *district_cm,
	LTPG_Conflict_Marker *customer_cm, LTPG_Conflict_Marker *history_cm,
	LTPG_Conflict_Marker *neworder_cm, LTPG_Conflict_Marker *order_cm,
	LTPG_Conflict_Marker *orderline_cm, LTPG_Conflict_Marker *stock_cm,
	LTPG_Conflict_Marker *item_cm);

__global__ void LTPG_execute_neworder_warehouse_kernel(
	WAREHOUSE_Table *warehouse_table, DISTRICT_Table *district_table,
	CUSTOMER_Table *customer_table, HISTORY_Table *history_table,
	NEWORDER_Table *neworder_table, ORDER_Table *order_table,
	ORDERLINE_Table *orderline_table, STOCK_Table *stock_table,
	ITEM_Table *item_table, const CUSTOMER_clast_index *customer_clast_index,
	uint32_t neworder_cnt, uint32_t payment_cnt,
	TPCC_Neworder_query *neworder_queries,
	TPCC_Payment_query *payment_queries,
	LTPG_neworder_result *neworder_results,
	LTPG_payment_result *payment_results,
	LTPG_Txn_Aux *result,
	LTPG_Conflict_Marker *warehouse_cm, LTPG_Conflict_Marker *district_cm,
	LTPG_Conflict_Marker *customer_cm, LTPG_Conflict_Marker *history_cm,
	LTPG_Conflict_Marker *neworder_cm, LTPG_Conflict_Marker *order_cm,
	LTPG_Conflict_Marker *orderline_cm, LTPG_Conflict_Marker *stock_cm,
	LTPG_Conflict_Marker *item_cm);

__global__ void LTPG_execute_neworder_district_kernel(
	WAREHOUSE_Table *warehouse_table, DISTRICT_Table *district_table,
	CUSTOMER_Table *customer_table, HISTORY_Table *history_table,
	NEWORDER_Table *neworder_table, ORDER_Table *order_table,
	ORDERLINE_Table *orderline_table, STOCK_Table *stock_table,
	ITEM_Table *item_table, const CUSTOMER_clast_index *customer_clast_index,
	uint32_t neworder_cnt, uint32_t payment_cnt,
	TPCC_Neworder_query *neworder_queries,
	TPCC_Payment_query *payment_queries,
	LTPG_neworder_result *neworder_results,
	LTPG_payment_result *payment_results,
	LTPG_Txn_Aux *result,
	LTPG_Conflict_Marker *warehouse_cm, LTPG_Conflict_Marker *district_cm,
	LTPG_Conflict_Marker *customer_cm, LTPG_Conflict_Marker *history_cm,
	LTPG_Conflict_Marker *neworder_cm, LTPG_Conflict_Marker *order_cm,
	LTPG_Conflict_Marker *orderline_cm, LTPG_Conflict_Marker *stock_cm,
	LTPG_Conflict_Marker *item_cm);

__global__ void LTPG_execute_neworder_customer_kernel(
	WAREHOUSE_Table *warehouse_table, DISTRICT_Table *district_table,
	CUSTOMER_Table *customer_table, HISTORY_Table *history_table,
	NEWORDER_Table *neworder_table, ORDER_Table *order_table,
	ORDERLINE_Table *orderline_table, STOCK_Table *stock_table,
	ITEM_Table *item_table, const CUSTOMER_clast_index *customer_clast_index,
	uint32_t neworder_cnt, uint32_t payment_cnt,
	TPCC_Neworder_query *neworder_queries,
	TPCC_Payment_query *payment_queries,
	LTPG_neworder_result *neworder_results,
	LTPG_payment_result *payment_results,
	LTPG_Txn_Aux *result,
	LTPG_Conflict_Marker *warehouse_cm, LTPG_Conflict_Marker *district_cm,
	LTPG_Conflict_Marker *customer_cm, LTPG_Conflict_Marker *history_cm,
	LTPG_Conflict_Marker *neworder_cm, LTPG_Conflict_Marker *order_cm,
	LTPG_Conflict_Marker *orderline_cm, LTPG_Conflict_Marker *stock_cm,
	LTPG_Conflict_Marker *item_cm);

__global__ void LTPG_execute_neworder_stock_kernel(
	WAREHOUSE_Table *warehouse_table, DISTRICT_Table *district_table,
	CUSTOMER_Table *customer_table, HISTORY_Table *history_table,
	NEWORDER_Table *neworder_table, ORDER_Table *order_table,
	ORDERLINE_Table *orderline_table, STOCK_Table *stock_table,
	ITEM_Table *item_table, const CUSTOMER_clast_index *customer_clast_index,
	uint32_t neworder_cnt, uint32_t payment_cnt,
	TPCC_Neworder_query *neworder_queries,
	TPCC_Payment_query *payment_queries,
	LTPG_neworder_result *neworder_results,
	LTPG_payment_result *payment_results,
	LTPG_Txn_Aux *result,
	LTPG_Conflict_Marker *warehouse_cm, LTPG_Conflict_Marker *district_cm,
	LTPG_Conflict_Marker *customer_cm, LTPG_Conflict_Marker *history_cm,
	LTPG_Conflict_Marker *neworder_cm, LTPG_Conflict_Marker *order_cm,
	LTPG_Conflict_Marker *orderline_cm, LTPG_Conflict_Marker *stock_cm,
	LTPG_Conflict_Marker *item_cm);

__global__ void LTPG_execute_payment_warehouse_kernel(
	WAREHOUSE_Table *warehouse_table, DISTRICT_Table *district_table,
	CUSTOMER_Table *customer_table, HISTORY_Table *history_table,
	NEWORDER_Table *neworder_table, ORDER_Table *order_table,
	ORDERLINE_Table *orderline_table, STOCK_Table *stock_table,
	ITEM_Table *item_table, const CUSTOMER_clast_index *customer_clast_index,
	uint32_t neworder_cnt, uint32_t payment_cnt,
	TPCC_Neworder_query *neworder_queries,
	TPCC_Payment_query *payment_queries,
	LTPG_neworder_result *neworder_results,
	LTPG_payment_result *payment_results,
	LTPG_Txn_Aux *result,
	LTPG_Conflict_Marker *warehouse_cm, LTPG_Conflict_Marker *district_cm,
	LTPG_Conflict_Marker *customer_cm, LTPG_Conflict_Marker *history_cm,
	LTPG_Conflict_Marker *neworder_cm, LTPG_Conflict_Marker *order_cm,
	LTPG_Conflict_Marker *orderline_cm, LTPG_Conflict_Marker *stock_cm,
	LTPG_Conflict_Marker *item_cm);

__global__ void LTPG_execute_payment_district_kernel(
	WAREHOUSE_Table *warehouse_table, DISTRICT_Table *district_table,
	CUSTOMER_Table *customer_table, HISTORY_Table *history_table,
	NEWORDER_Table *neworder_table, ORDER_Table *order_table,
	ORDERLINE_Table *orderline_table, STOCK_Table *stock_table,
	ITEM_Table *item_table, const CUSTOMER_clast_index *customer_clast_index,
	uint32_t neworder_cnt, uint32_t payment_cnt,
	TPCC_Neworder_query *neworder_queries,
	TPCC_Payment_query *payment_queries,
	LTPG_neworder_result *neworder_results,
	LTPG_payment_result *payment_results,
	LTPG_Txn_Aux *result,
	LTPG_Conflict_Marker *warehouse_cm, LTPG_Conflict_Marker *district_cm,
	LTPG_Conflict_Marker *customer_cm, LTPG_Conflict_Marker *history_cm,
	LTPG_Conflict_Marker *neworder_cm, LTPG_Conflict_Marker *order_cm,
	LTPG_Conflict_Marker *orderline_cm, LTPG_Conflict_Marker *stock_cm,
	LTPG_Conflict_Marker *item_cm);

__global__ void LTPG_execute_payment_customer_kernel(
	WAREHOUSE_Table *warehouse_table, DISTRICT_Table *district_table,
	CUSTOMER_Table *customer_table, HISTORY_Table *history_table,
	NEWORDER_Table *neworder_table, ORDER_Table *order_table,
	ORDERLINE_Table *orderline_table, STOCK_Table *stock_table,
	ITEM_Table *item_table, const CUSTOMER_clast_index *customer_clast_index,
	uint32_t neworder_cnt, uint32_t payment_cnt,
	TPCC_Neworder_query *neworder_queries,
	TPCC_Payment_query *payment_queries,
	LTPG_neworder_result *neworder_results,
	LTPG_payment_result *payment_results,
	LTPG_Txn_Aux *result,
	LTPG_Conflict_Marker *warehouse_cm, LTPG_Conflict_Marker *district_cm,
	LTPG_Conflict_Marker *customer_cm, LTPG_Conflict_Marker *history_cm,
	LTPG_Conflict_Marker *neworder_cm, LTPG_Conflict_Marker *order_cm,
	LTPG_Conflict_Marker *orderline_cm, LTPG_Conflict_Marker *stock_cm,
	LTPG_Conflict_Marker *item_cm);

__global__ void ltpg_validate_kernel(
	WAREHOUSE_Table *warehouse_table, DISTRICT_Table *district_table,
	CUSTOMER_Table *customer_table, HISTORY_Table *history_table,
	NEWORDER_Table *neworder_table, ORDER_Table *order_table,
	ORDERLINE_Table *orderline_table, STOCK_Table *stock_table,
	ITEM_Table *item_table, const CUSTOMER_clast_index *customer_clast_index,
	uint32_t neworder_cnt, uint32_t payment_cnt,
	TPCC_Neworder_query *neworder_queries,
	TPCC_Payment_query *payment_queries,
	LTPG_neworder_result *neworder_results,
	LTPG_payment_result *payment_results,
	LTPG_Txn_Aux *result,
	LTPG_Conflict_Marker *warehouse_cm, LTPG_Conflict_Marker *district_cm,
	LTPG_Conflict_Marker *customer_cm, LTPG_Conflict_Marker *history_cm,
	LTPG_Conflict_Marker *neworder_cm, LTPG_Conflict_Marker *order_cm,
	LTPG_Conflict_Marker *orderline_cm, LTPG_Conflict_Marker *stock_cm,
	LTPG_Conflict_Marker *item_cm);

__global__ void ltpg_validate_neworder_warehouse_kernel(
	WAREHOUSE_Table *warehouse_table, DISTRICT_Table *district_table,
	CUSTOMER_Table *customer_table, HISTORY_Table *history_table,
	NEWORDER_Table *neworder_table, ORDER_Table *order_table,
	ORDERLINE_Table *orderline_table, STOCK_Table *stock_table,
	ITEM_Table *item_table, const CUSTOMER_clast_index *customer_clast_index,
	uint32_t neworder_cnt, uint32_t payment_cnt,
	TPCC_Neworder_query *neworder_queries,
	TPCC_Payment_query *payment_queries,
	LTPG_neworder_result *neworder_results,
	LTPG_payment_result *payment_results,
	LTPG_Txn_Aux *result,
	LTPG_Conflict_Marker *warehouse_cm, LTPG_Conflict_Marker *district_cm,
	LTPG_Conflict_Marker *customer_cm, LTPG_Conflict_Marker *history_cm,
	LTPG_Conflict_Marker *neworder_cm, LTPG_Conflict_Marker *order_cm,
	LTPG_Conflict_Marker *orderline_cm, LTPG_Conflict_Marker *stock_cm,
	LTPG_Conflict_Marker *item_cm);

__global__ void ltpg_validate_neworder_district_kernel(
	WAREHOUSE_Table *warehouse_table, DISTRICT_Table *district_table,
	CUSTOMER_Table *customer_table, HISTORY_Table *history_table,
	NEWORDER_Table *neworder_table, ORDER_Table *order_table,
	ORDERLINE_Table *orderline_table, STOCK_Table *stock_table,
	ITEM_Table *item_table, const CUSTOMER_clast_index *customer_clast_index,
	uint32_t neworder_cnt, uint32_t payment_cnt,
	TPCC_Neworder_query *neworder_queries,
	TPCC_Payment_query *payment_queries,
	LTPG_neworder_result *neworder_results,
	LTPG_payment_result *payment_results,
	LTPG_Txn_Aux *result,
	LTPG_Conflict_Marker *warehouse_cm, LTPG_Conflict_Marker *district_cm,
	LTPG_Conflict_Marker *customer_cm, LTPG_Conflict_Marker *history_cm,
	LTPG_Conflict_Marker *neworder_cm, LTPG_Conflict_Marker *order_cm,
	LTPG_Conflict_Marker *orderline_cm, LTPG_Conflict_Marker *stock_cm,
	LTPG_Conflict_Marker *item_cm);

__global__ void ltpg_validate_neworder_customer_kernel(
	WAREHOUSE_Table *warehouse_table, DISTRICT_Table *district_table,
	CUSTOMER_Table *customer_table, HISTORY_Table *history_table,
	NEWORDER_Table *neworder_table, ORDER_Table *order_table,
	ORDERLINE_Table *orderline_table, STOCK_Table *stock_table,
	ITEM_Table *item_table, const CUSTOMER_clast_index *customer_clast_index,
	uint32_t neworder_cnt, uint32_t payment_cnt,
	TPCC_Neworder_query *neworder_queries,
	TPCC_Payment_query *payment_queries,
	LTPG_neworder_result *neworder_results,
	LTPG_payment_result *payment_results,
	LTPG_Txn_Aux *result,
	LTPG_Conflict_Marker *warehouse_cm, LTPG_Conflict_Marker *district_cm,
	LTPG_Conflict_Marker *customer_cm, LTPG_Conflict_Marker *history_cm,
	LTPG_Conflict_Marker *neworder_cm, LTPG_Conflict_Marker *order_cm,
	LTPG_Conflict_Marker *orderline_cm, LTPG_Conflict_Marker *stock_cm,
	LTPG_Conflict_Marker *item_cm);

__global__ void ltpg_validate_neworder_stock_kernel(
	WAREHOUSE_Table *warehouse_table, DISTRICT_Table *district_table,
	CUSTOMER_Table *customer_table, HISTORY_Table *history_table,
	NEWORDER_Table *neworder_table, ORDER_Table *order_table,
	ORDERLINE_Table *orderline_table, STOCK_Table *stock_table,
	ITEM_Table *item_table, const CUSTOMER_clast_index *customer_clast_index,
	uint32_t neworder_cnt, uint32_t payment_cnt,
	TPCC_Neworder_query *neworder_queries,
	TPCC_Payment_query *payment_queries,
	LTPG_neworder_result *neworder_results,
	LTPG_payment_result *payment_results,
	LTPG_Txn_Aux *result,
	LTPG_Conflict_Marker *warehouse_cm, LTPG_Conflict_Marker *district_cm,
	LTPG_Conflict_Marker *customer_cm, LTPG_Conflict_Marker *history_cm,
	LTPG_Conflict_Marker *neworder_cm, LTPG_Conflict_Marker *order_cm,
	LTPG_Conflict_Marker *orderline_cm, LTPG_Conflict_Marker *stock_cm,
	LTPG_Conflict_Marker *item_cm);

__global__ void ltpg_validate_payment_customer_kernel(
	WAREHOUSE_Table *warehouse_table, DISTRICT_Table *district_table,
	CUSTOMER_Table *customer_table, HISTORY_Table *history_table,
	NEWORDER_Table *neworder_table, ORDER_Table *order_table,
	ORDERLINE_Table *orderline_table, STOCK_Table *stock_table,
	ITEM_Table *item_table, const CUSTOMER_clast_index *customer_clast_index,
	uint32_t neworder_cnt, uint32_t payment_cnt,
	TPCC_Neworder_query *neworder_queries,
	TPCC_Payment_query *payment_queries,
	LTPG_neworder_result *neworder_results,
	LTPG_payment_result *payment_results,
	LTPG_Txn_Aux *result,
	LTPG_Conflict_Marker *warehouse_cm, LTPG_Conflict_Marker *district_cm,
	LTPG_Conflict_Marker *customer_cm, LTPG_Conflict_Marker *history_cm,
	LTPG_Conflict_Marker *neworder_cm, LTPG_Conflict_Marker *order_cm,
	LTPG_Conflict_Marker *orderline_cm, LTPG_Conflict_Marker *stock_cm,
	LTPG_Conflict_Marker *item_cm);

__global__ void ltpg_commit_kernel(
	WAREHOUSE_Table *warehouse_table, DISTRICT_Table *district_table,
	CUSTOMER_Table *customer_table, HISTORY_Table *history_table,
	NEWORDER_Table *neworder_table, ORDER_Table *order_table,
	ORDERLINE_Table *orderline_table, STOCK_Table *stock_table,
	ITEM_Table *item_table, const CUSTOMER_clast_index *customer_clast_index,
	uint32_t neworder_cnt, uint32_t payment_cnt,
	TPCC_Neworder_query *neworder_queries,
	TPCC_Payment_query *payment_queries,
	LTPG_neworder_result *neworder_results,
	LTPG_payment_result *payment_results,
	LTPG_Txn_Aux *result,
	LTPG_Conflict_Marker *warehouse_cm, LTPG_Conflict_Marker *district_cm,
	LTPG_Conflict_Marker *customer_cm, LTPG_Conflict_Marker *history_cm,
	LTPG_Conflict_Marker *neworder_cm, LTPG_Conflict_Marker *order_cm,
	LTPG_Conflict_Marker *orderline_cm, LTPG_Conflict_Marker *stock_cm,
	LTPG_Conflict_Marker *item_cm);

__global__ void ltpg_commit_neworder_kernel(
	WAREHOUSE_Table *warehouse_table, DISTRICT_Table *district_table,
	CUSTOMER_Table *customer_table, HISTORY_Table *history_table,
	NEWORDER_Table *neworder_table, ORDER_Table *order_table,
	ORDERLINE_Table *orderline_table, STOCK_Table *stock_table,
	ITEM_Table *item_table, const CUSTOMER_clast_index *customer_clast_index,
	uint32_t neworder_cnt, uint32_t payment_cnt,
	TPCC_Neworder_query *neworder_queries,
	TPCC_Payment_query *payment_queries,
	LTPG_neworder_result *neworder_results,
	LTPG_payment_result *payment_results,
	LTPG_Txn_Aux *result,
	LTPG_Conflict_Marker *warehouse_cm, LTPG_Conflict_Marker *district_cm,
	LTPG_Conflict_Marker *customer_cm, LTPG_Conflict_Marker *history_cm,
	LTPG_Conflict_Marker *neworder_cm, LTPG_Conflict_Marker *order_cm,
	LTPG_Conflict_Marker *orderline_cm, LTPG_Conflict_Marker *stock_cm,
	LTPG_Conflict_Marker *item_cm);

__global__ void ltpg_commit_payment_kernel(
	WAREHOUSE_Table *warehouse_table, DISTRICT_Table *district_table,
	CUSTOMER_Table *customer_table, HISTORY_Table *history_table,
	NEWORDER_Table *neworder_table, ORDER_Table *order_table,
	ORDERLINE_Table *orderline_table, STOCK_Table *stock_table,
	ITEM_Table *item_table, const CUSTOMER_clast_index *customer_clast_index,
	uint32_t neworder_cnt, uint32_t payment_cnt,
	TPCC_Neworder_query *neworder_queries,
	TPCC_Payment_query *payment_queries,
	LTPG_neworder_result *neworder_results,
	LTPG_payment_result *payment_results,
	LTPG_Txn_Aux *result,
	LTPG_Conflict_Marker *warehouse_cm, LTPG_Conflict_Marker *district_cm,
	LTPG_Conflict_Marker *customer_cm, LTPG_Conflict_Marker *history_cm,
	LTPG_Conflict_Marker *neworder_cm, LTPG_Conflict_Marker *order_cm,
	LTPG_Conflict_Marker *orderline_cm, LTPG_Conflict_Marker *stock_cm,
	LTPG_Conflict_Marker *item_cm);

__global__ void ltpg_execute_ycsb_kernel(
	YCSB_Table *ycsb_table,
	uint32_t batch_size,
	YCSB_query *ycsb_queries,
	LTPG_ycsb_result *ycsb_results,
	LTPG_Txn_Aux *result,
	LTPG_Conflict_Marker *ycsb_cm);

__global__ void ltpg_validate_ycsb_kernel(
	YCSB_Table *ycsb_table,
	uint32_t batch_size,
	YCSB_query *ycsb_queries,
	LTPG_ycsb_result *ycsb_results,
	LTPG_Txn_Aux *result,
	LTPG_Conflict_Marker *ycsb_cm);

__global__ void ltpg_commit_ycsb_kernel(
	YCSB_Table *ycsb_table,
	uint32_t batch_size,
	YCSB_query *ycsb_queries,
	LTPG_ycsb_result *ycsb_results,
	LTPG_Txn_Aux *result,
	LTPG_Conflict_Marker *ycsb_cm);

#endif //LTPGHANDLE_CUH

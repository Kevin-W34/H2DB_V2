#pragma once

#ifndef SUBSTREAMHANDLE_CUH
#define SUBSTREAMHANDLE_CUH

#include "tpcc_config.h"
#include "tpcc_schema.h"
#include "tpcc_query.h"
#include "workload_config.h"
#include "GPUDatabase.cuh"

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

struct alignas(16) SUBStream_payment_result {
	double w_ytd;
	double d_ytd;
	double c_balance;
	double c_ytd_payment;
	uint32_t c_id;
	uint32_t history_id;
	uint32_t raw, war, waw;
};


struct alignas(16) SUBStream_Result {
	uint32_t commit_cnt;
	uint32_t abort_cnt;
};

struct alignas(16) SUBStream_table_record {
	uint32_t cur_offset;
	uint32_t *query_record;
	uint32_t *query_txn_id;
	uint32_t *query_record_out;
	uint32_t *query_txn_id_out;
	uint32_t *query_cnt;
	uint32_t *query_offset;
	uint32_t *query_mark;
	uint32_t *query_mark_offset;
	uint32_t *record_inside_offset;
	uint32_t *uni_record_id;
	uint32_t num_uni_records;
};

class SUBStreamHandle {
public:
	SUBStreamHandle(const WorkloadConfig &config);

	~SUBStreamHandle();

	void import(void *export_queries, TPCC_OP type);

	void print_stats();

	void run(void *gpu_db_handle);

	void get_results(uint32_t &commit_cnt, uint32_t &abort_cnt);

private:
	WorkloadConfig config_;
	cudaStream_t copy_stream_;
	cudaStream_t exec_stream_;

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
	SUBStream_neworder_result *neworder_results_d_{nullptr};
	SUBStream_payment_result *payment_results_d_{nullptr};

	TPCC_Neworder_query *neworder_query_h_{nullptr};
	TPCC_Payment_query *payment_query_h_{nullptr};
	SUBStream_neworder_result *neworder_results_h_{nullptr};
	SUBStream_payment_result *payment_results_h_{nullptr};

	SUBStream_Txn_Aux *txn_aux_h_{nullptr};
	SUBStream_Txn_Aux *txn_aux_d_{nullptr};

	SUBStream_table_record *tbl_warehouse_record_h_{nullptr};
	SUBStream_table_record *tbl_district_record_h_{nullptr};
	SUBStream_table_record *tbl_customer_record_h_{nullptr};
	SUBStream_table_record *tbl_history_record_h_{nullptr};
	SUBStream_table_record *tbl_neworder_record_h_{nullptr};
	SUBStream_table_record *tbl_order_record_h_{nullptr};
	SUBStream_table_record *tbl_orderline_record_h_{nullptr};
	SUBStream_table_record *tbl_stock_record_h_{nullptr};
	SUBStream_table_record *tbl_item_record_h_{nullptr};

	SUBStream_table_record *tbl_warehouse_record_d_{nullptr};
	SUBStream_table_record *tbl_district_record_d_{nullptr};
	SUBStream_table_record *tbl_customer_record_d_{nullptr};
	SUBStream_table_record *tbl_history_record_d_{nullptr};
	SUBStream_table_record *tbl_neworder_record_d_{nullptr};
	SUBStream_table_record *tbl_order_record_d_{nullptr};
	SUBStream_table_record *tbl_orderline_record_d_{nullptr};
	SUBStream_table_record *tbl_stock_record_d_{nullptr};
	SUBStream_table_record *tbl_item_record_d_{nullptr};

	void *customer_query_cnt_temp_storage_{nullptr};
	size_t customer_query_cnt_temp_storage_bytes_ = 0;
	void *stock_exclusive_sum_temp_storage_{nullptr};
	size_t stock_exclusive_sum_temp_storage_bytes_ = 0;

	void clear_auxiliary_struct();

	void prepare_kernel();

	void tpcc_async_cpu_process(TPCCGPUDatabase *tpcc_db);

	// void ycsb_async_cpu_process(void *ycsb_db);
};


__global__ void SUBStream_prepare_customer_kernel(
	int neworder_cnt, int payment_cnt,
	TPCC_Neworder_query *neworder_query,
	TPCC_Payment_query *payment_query,
	SUBStream_neworder_result *neworder_result,
	SUBStream_payment_result *payment_result,
	SUBStream_Txn_Aux *txn_aux,
	SUBStream_table_record *tbl_customer_record,
	const CUSTOMER_clast_index *customer_clast_index);

__global__ void SUBStream_prepare_stock_kernel(
	int neworder_cnt, int payment_cnt,
	TPCC_Neworder_query *neworder_query,
	TPCC_Payment_query *payment_query,
	SUBStream_neworder_result *neworder_result,
	SUBStream_payment_result *payment_result,
	SUBStream_Txn_Aux *txn_aux,
	SUBStream_table_record *tbl_stock_record,
	ITEM_Table *item_table,
	const CUSTOMER_clast_index *customer_clast_index);

__global__ void SUBStream_compact_value_kernel(
	const uint32_t *keys,
	const uint32_t *values,
	const uint32_t *offsets,
	const uint32_t *uni_record_offsets,
	uint32_t *record_inside_offsets,
	uint32_t *marks,
	uint32_t num_records,
	uint32_t *uni_record_id_out,
	uint32_t *keys_out,
	uint32_t *values_out,
	const uint32_t *d_real_count);

struct CustomLessSUBStream {
	template<typename DataType>
	__device__ bool operator()(
		const DataType &lhs, const DataType &rhs) {
		return lhs < rhs;
	}
};

__global__ void SUBStream_execute_customer_kernel(
	int neworder_cnt, int payment_cnt,
	TPCC_Neworder_query *neworder_query,
	TPCC_Payment_query *payment_query,
	SUBStream_neworder_result *neworder_result,
	SUBStream_payment_result *payment_result,
	SUBStream_Txn_Aux *txn_aux,
	SUBStream_table_record *customer_record,
	CUSTOMER_Table *customer_table);


__global__ void SUBStream_execute_stock_kernel(
	int neworder_cnt, int payment_cnt,
	TPCC_Neworder_query *neworder_query,
	TPCC_Payment_query *payment_query,
	SUBStream_neworder_result *neworder_result,
	SUBStream_payment_result *payment_result,
	SUBStream_Txn_Aux *txn_aux,
	SUBStream_table_record *stock_record,
	STOCK_Table *stock_table);


#endif //SUBSTREAMHANDLE_CUH

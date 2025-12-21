#pragma once

#ifndef THEOHANDLE_CUH
#define THEOHANDLE_CUH

#include "tpcc_config.h"
#include "tpcc_schema.h"
#include "tpcc_query.h"
#include "workload_config.h"
#include "GPUDatabase.cuh"

struct THEO_Txn_Aux {
	uint32_t *order_id;
	uint32_t *neworder_id;
	uint32_t *history_id;
	uint32_t *orderline_id;
	uint32_t commit_cnt;
	uint32_t abort_cnt;
};

struct alignas(16) THEO_neworder_result {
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

struct alignas(16) THEO_payment_result {
	double w_ytd;
	double d_ytd;
	double c_balance;
	double c_ytd_payment;
	uint32_t c_id;
	uint32_t history_id;
	uint32_t raw, war, waw;
};


struct THEO_Result {
	uint32_t commit_cnt;
	uint32_t abort_cnt;
};

class THEOHandle {
public:
	THEOHandle(const WorkloadConfig &config);

	~THEOHandle();

	void import_tpcc(void *export_queries, TPCC_OP type);

	void import_ycsb(void *export_queries);

	void print_stats();

	void run(void *gpu_db_handle);

	void get_results(uint32_t &commit_cnt, uint32_t &abort_cnt);

private:
	WorkloadConfig config_;

	cudaStream_t copy_stream_;
	cudaStream_t exec_stream_;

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
	THEO_neworder_result *neworder_results_d_{nullptr};
	THEO_payment_result *payment_results_d_{nullptr};

	THEO_Txn_Aux *txn_aux_h_{nullptr};
	THEO_Txn_Aux *txn_aux_d_{nullptr};

	YCSB_query *ycsb_query_d_{nullptr};

	void clear_auxiliary_struct();
};

#endif //THEOHANDLE_CUH

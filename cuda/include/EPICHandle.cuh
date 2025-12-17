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

struct alignas(16) EPIC_customer_update_tuple {
	double c_balance;
	double c_ytd_payment;
	uint64_t c_payment_cnt;
	__host__ __device__
	EPIC_customer_update_tuple() : c_balance(0.0f), c_ytd_payment(0.0f), c_payment_cnt(0) {
	}

	__host__ __device__
	EPIC_customer_update_tuple(double d_balance, double d_ytd_payment, uint64_t d_payment_cnt)
		: c_balance(d_balance), c_ytd_payment(d_ytd_payment), c_payment_cnt(d_payment_cnt) {
	}

	__host__ __device__ __forceinline__
	EPIC_customer_update_tuple operator+(const EPIC_customer_update_tuple &other) const {
		EPIC_customer_update_tuple sum;
		sum.c_balance = c_balance + other.c_balance;
		sum.c_ytd_payment = c_ytd_payment + other.c_ytd_payment;
		sum.c_payment_cnt = c_payment_cnt + other.c_payment_cnt;
		return sum;
	}
};

struct alignas(16) EPIC_stock_update_tuple {
	uint64_t s_qty;
	uint64_t s_ytd;
	uint64_t s_order_cnt;
	uint64_t s_remote_cnt;
	// 构造函数
	__host__ __device__
	EPIC_stock_update_tuple() : s_qty(0), s_ytd(0.0f), s_order_cnt(0), s_remote_cnt(0) {
	}

	// 构造函数 - 便于初始化
	__host__ __device__
	EPIC_stock_update_tuple(uint64_t q, uint64_t y, uint64_t o, uint64_t r)
		: s_qty(q), s_ytd(y), s_order_cnt(o), s_remote_cnt(r) {
	}

	// 用于 CUB Reduce 的加法重载
	__host__ __device__ __forceinline__
	EPIC_stock_update_tuple operator+(const EPIC_stock_update_tuple &other) const {
		EPIC_stock_update_tuple sum;
		sum.s_qty = s_qty + other.s_qty;
		sum.s_ytd = s_ytd + other.s_ytd;
		sum.s_order_cnt = s_order_cnt + other.s_order_cnt;
		sum.s_remote_cnt = s_remote_cnt + other.s_remote_cnt;
		return sum;
	}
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

	void clear_auxiliary_struct();

};

#endif //EPICHANDLE_CUH

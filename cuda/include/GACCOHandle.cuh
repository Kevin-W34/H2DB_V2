#pragma once

#ifndef GACCOHANDLE_CUH
#define GACCOHANDLE_CUH

#include "tpcc_config.h"
#include "tpcc_schema.h"
#include "tpcc_query.h"
#include "workload_config.h"
#include "GPUDatabase.cuh"


struct alignas(16) GACCO_Txn_Aux {
	uint32_t *order_id;
	uint32_t *neworder_id;
	uint32_t *history_id;
	uint32_t *orderline_id;
	uint32_t commit_cnt;
	uint32_t abort_cnt;
};

struct alignas(16) GACCO_neworder_result {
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
};

struct alignas(16) GACCO_payment_result {
	double w_ytd;
	double d_ytd;
	double c_balance;
	double c_ytd_payment;
	uint32_t c_id;
	uint32_t history_id;
};

struct alignas(16) GACCO_ycsb_result {
};

struct alignas(16) GACCO_Result {
	uint32_t commit_cnt;
	uint32_t abort_cnt;
};

struct alignas(16) GACCO_Access_Table {
	uint32_t num_accesses{0}; // 对应 batch 中访问冲突对象的总次数

	// 下面两个数组长度为 num_accesses，且一一对应
	uint32_t *object_ids; // 冲突对象的ID (e.g., c_id)
	uint32_t *txn_ids; // 对应的事务ID (tx_id)，作为访问者
	uint32_t *object_ids_out; // 冲突对象的ID (e.g., c_id)，已排序
	uint32_t *txn_ids_out; // 对应的事务ID (tx_id)，作为访问者
};

struct alignas(16) GACCO_Auxiliary_Table {
	uint32_t *hist; // Histogram: 每个对象在当前 batch 被访问的次数
	uint32_t *offset; // Prefix Sum: 指向 Access Table 中该对象的起始位置
	uint32_t *lock; // Lock: 当前允许访问该对象的 tx_id
};

class GACCOHandle {
public:
	GACCOHandle(const WorkloadConfig &config);

	~GACCOHandle();

	void import_tpcc(void *export_queries, TPCC_OP type);

	void import_ycsb(void *export_queries);

	void print_stats();

	void run(void *gpu_db_handle);

	void get_results(uint32_t &commit_cnt, uint32_t &abort_cnt);

private:
	WorkloadConfig config_;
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

	uint32_t batch_cnt_{0};
	uint32_t commit_cnt_{0};
	uint32_t abort_cnt_{0};
	uint64_t total_commit_cnt_{0};
	uint64_t total_abort_cnt_{0};
	uint64_t copy_time_{0};
	uint64_t exec_time_{0};

	TPCC_Neworder_query *neworder_query_d_{nullptr};
	TPCC_Payment_query *payment_query_d_{nullptr};
	GACCO_neworder_result *neworder_results_d_{nullptr};
	GACCO_payment_result *payment_results_d_{nullptr};

	GACCO_Txn_Aux *txn_aux_h_{nullptr};
	GACCO_Txn_Aux *txn_aux_d_{nullptr};

	GACCO_Access_Table *tbl_warehouse_access_table_h_{nullptr};
	GACCO_Access_Table *tbl_warehouse_access_table_d_{nullptr};
	GACCO_Access_Table *tbl_district_access_table_h_{nullptr};
	GACCO_Access_Table *tbl_district_access_table_d_{nullptr};
	GACCO_Access_Table *tbl_customer_access_table_h_{nullptr};
	GACCO_Access_Table *tbl_customer_access_table_d_{nullptr};
	GACCO_Access_Table *tbl_history_access_table_h_{nullptr};
	GACCO_Access_Table *tbl_history_access_table_d_{nullptr};
	GACCO_Access_Table *tbl_neworder_access_table_h_{nullptr};
	GACCO_Access_Table *tbl_neworder_access_table_d_{nullptr};
	GACCO_Access_Table *tbl_order_access_table_h_{nullptr};
	GACCO_Access_Table *tbl_order_access_table_d_{nullptr};
	GACCO_Access_Table *tbl_orderline_access_table_h_{nullptr};
	GACCO_Access_Table *tbl_orderline_access_table_d_{nullptr};
	GACCO_Access_Table *tbl_stock_access_table_h_{nullptr};
	GACCO_Access_Table *tbl_stock_access_table_d_{nullptr};
	GACCO_Access_Table *tbl_item_access_table_h_{nullptr};
	GACCO_Access_Table *tbl_item_access_table_d_{nullptr};

	GACCO_Auxiliary_Table *tbl_warehouse_auxiliary_table_h_{nullptr};
	GACCO_Auxiliary_Table *tbl_warehouse_auxiliary_table_d_{nullptr};
	GACCO_Auxiliary_Table *tbl_district_auxiliary_table_h_{nullptr};
	GACCO_Auxiliary_Table *tbl_district_auxiliary_table_d_{nullptr};
	GACCO_Auxiliary_Table *tbl_customer_auxiliary_table_h_{nullptr};
	GACCO_Auxiliary_Table *tbl_customer_auxiliary_table_d_{nullptr};
	GACCO_Auxiliary_Table *tbl_history_auxiliary_table_h_{nullptr};
	GACCO_Auxiliary_Table *tbl_history_auxiliary_table_d_{nullptr};
	GACCO_Auxiliary_Table *tbl_neworder_auxiliary_table_h_{nullptr};
	GACCO_Auxiliary_Table *tbl_neworder_auxiliary_table_d_{nullptr};
	GACCO_Auxiliary_Table *tbl_order_auxiliary_table_h_{nullptr};
	GACCO_Auxiliary_Table *tbl_order_auxiliary_table_d_{nullptr};
	GACCO_Auxiliary_Table *tbl_orderline_auxiliary_table_h_{nullptr};
	GACCO_Auxiliary_Table *tbl_orderline_auxiliary_table_d_{nullptr};
	GACCO_Auxiliary_Table *tbl_stock_auxiliary_table_h_{nullptr};
	GACCO_Auxiliary_Table *tbl_stock_auxiliary_table_d_{nullptr};
	GACCO_Auxiliary_Table *tbl_item_auxiliary_table_h_{nullptr};
	GACCO_Auxiliary_Table *tbl_item_auxiliary_table_d_{nullptr};

	void *warehouse_sort_temp_storage_{nullptr};
	size_t warehouse_sort_temp_storage_bytes_{0};
	void *district_sort_temp_storage_{nullptr};
	size_t district_sort_temp_storage_bytes_{0};
	void *customer_sort_temp_storage_{nullptr};
	size_t customer_sort_temp_storage_bytes_{0};
	void *stock_sort_temp_storage_{nullptr};
	size_t stock_sort_temp_storage_bytes_{0};

	void *warehouse_scan_temp_storage_{nullptr};
	size_t warehouse_scan_temp_storage_bytes_{0};
	void *district_scan_temp_storage_{nullptr};
	size_t district_scan_temp_storage_bytes_{0};
	void *customer_scan_temp_storage_{nullptr};
	size_t customer_scan_temp_storage_bytes_{0};
	void *stock_scan_temp_storage_{nullptr};
	size_t stock_scan_temp_storage_bytes_{0};

	YCSB_query *ycsb_query_d_{nullptr};
	GACCO_ycsb_result *ycsb_results_d_{nullptr};
	size_t tbl_ycsb_size_{0};

	GACCO_Access_Table *tbl_ycsb_access_table_h_{nullptr};
	GACCO_Access_Table *tbl_ycsb_access_table_d_{nullptr};
	GACCO_Auxiliary_Table *tbl_ycsb_auxiliary_table_h_{nullptr};
	GACCO_Auxiliary_Table *tbl_ycsb_auxiliary_table_d_{nullptr};

	void *ycsb_sort_temp_storage_{nullptr};
	size_t ycsb_sort_temp_storage_bytes_{0};
	void *ycsb_scan_temp_storage_{nullptr};
	size_t ycsb_scan_temp_storage_bytes_{0};

	void reset_auxliary_struct();

	void clear_auxiliary_struct();

	void prepare_neworder_auxiliary();

	void prepare_payment_auxiliary();

	void prepare_ycsb_auxiliary();
};

__global__ void prepare_neworder_kernel(
	int neworder_cnt, int payment_cnt,
	TPCC_Neworder_query *neworder_query,
	TPCC_Payment_query *payment_query,
	GACCO_neworder_result *neworder_result,
	GACCO_payment_result *payment_result,
	GACCO_Txn_Aux *txn_aux,
	GACCO_Access_Table *tbl_warehouse_record, GACCO_Access_Table *tbl_district_record,
	GACCO_Access_Table *tbl_customer_record, GACCO_Access_Table *tbl_history_record,
	GACCO_Access_Table *tbl_neworder_record, GACCO_Access_Table *tbl_order_record,
	GACCO_Access_Table *tbl_orderline_record, GACCO_Access_Table *tbl_stock_record,
	GACCO_Access_Table *tbl_item_record,
	GACCO_Auxiliary_Table *tbl_warehouse_auxiliary, GACCO_Auxiliary_Table *tbl_district_auxiliary,
	GACCO_Auxiliary_Table *tbl_customer_auxiliary, GACCO_Auxiliary_Table *tbl_history_auxiliary,
	GACCO_Auxiliary_Table *tbl_neworder_auxiliary, GACCO_Auxiliary_Table *tbl_order_auxiliary,
	GACCO_Auxiliary_Table *tbl_orderline_auxiliary, GACCO_Auxiliary_Table *tbl_stock_auxiliary,
	GACCO_Auxiliary_Table *tbl_item_auxiliary,
	const CUSTOMER_clast_index *customer_clast_index);

__global__ void prepare_neworder_warehouse_kernel(
	int neworder_cnt, int payment_cnt,
	TPCC_Neworder_query *neworder_query,
	TPCC_Payment_query *payment_query,
	GACCO_neworder_result *neworder_result,
	GACCO_payment_result *payment_result,
	GACCO_Txn_Aux *txn_aux,
	GACCO_Access_Table *tbl_warehouse_record,
	GACCO_Auxiliary_Table *tbl_warehouse_auxiliary);

__global__ void prepare_neworder_district_kernel(
	int neworder_cnt, int payment_cnt,
	TPCC_Neworder_query *neworder_query,
	TPCC_Payment_query *payment_query,
	GACCO_neworder_result *neworder_result,
	GACCO_payment_result *payment_result,
	GACCO_Txn_Aux *txn_aux,
	GACCO_Access_Table *tbl_district_record,
	GACCO_Auxiliary_Table *tbl_district_auxiliary);

__global__ void prepare_neworder_customer_kernel(
	int neworder_cnt, int payment_cnt,
	TPCC_Neworder_query *neworder_query,
	TPCC_Payment_query *payment_query,
	GACCO_neworder_result *neworder_result,
	GACCO_payment_result *payment_result,
	GACCO_Txn_Aux *txn_aux,
	GACCO_Access_Table *tbl_customer_record,
	GACCO_Auxiliary_Table *tbl_customer_auxiliary,
	const CUSTOMER_clast_index *customer_clast_index);

__global__ void prepare_neworder_stock_kernel(
	int neworder_cnt, int payment_cnt,
	TPCC_Neworder_query *neworder_query,
	TPCC_Payment_query *payment_query,
	GACCO_neworder_result *neworder_result,
	GACCO_payment_result *payment_result,
	GACCO_Txn_Aux *txn_aux,
	GACCO_Access_Table *tbl_stock_record,
	GACCO_Auxiliary_Table *tbl_stock_auxiliary);

__global__ void prepare_payment_kernel(
	int neworder_cnt, int payment_cnt,
	TPCC_Neworder_query *neworder_query,
	TPCC_Payment_query *payment_query,
	GACCO_neworder_result *neworder_result,
	GACCO_payment_result *payment_result,
	GACCO_Txn_Aux *txn_aux,
	GACCO_Access_Table *tbl_warehouse_record, GACCO_Access_Table *tbl_district_record,
	GACCO_Access_Table *tbl_customer_record, GACCO_Access_Table *tbl_history_record,
	GACCO_Access_Table *tbl_neworder_record, GACCO_Access_Table *tbl_order_record,
	GACCO_Access_Table *tbl_orderline_record, GACCO_Access_Table *tbl_stock_record,
	GACCO_Access_Table *tbl_item_record,
	GACCO_Auxiliary_Table *tbl_warehouse_auxiliary, GACCO_Auxiliary_Table *tbl_district_auxiliary,
	GACCO_Auxiliary_Table *tbl_customer_auxiliary, GACCO_Auxiliary_Table *tbl_history_auxiliary,
	GACCO_Auxiliary_Table *tbl_neworder_auxiliary, GACCO_Auxiliary_Table *tbl_order_auxiliary,
	GACCO_Auxiliary_Table *tbl_orderline_auxiliary, GACCO_Auxiliary_Table *tbl_stock_auxiliary,
	GACCO_Auxiliary_Table *tbl_item_auxiliary,
	const CUSTOMER_clast_index *customer_clast_index);

__global__ void prepare_payment_warehouse_kernel(
	int neworder_cnt, int payment_cnt,
	TPCC_Neworder_query *neworder_query,
	TPCC_Payment_query *payment_query,
	GACCO_neworder_result *neworder_result,
	GACCO_payment_result *payment_result,
	GACCO_Txn_Aux *txn_aux,
	GACCO_Access_Table *tbl_warehouse_record,
	GACCO_Auxiliary_Table *tbl_warehouse_auxiliary);

__global__ void prepare_payment_district_kernel(
	int neworder_cnt, int payment_cnt,
	TPCC_Neworder_query *neworder_query,
	TPCC_Payment_query *payment_query,
	GACCO_neworder_result *neworder_result,
	GACCO_payment_result *payment_result,
	GACCO_Txn_Aux *txn_aux,
	GACCO_Access_Table *tbl_district_record,
	GACCO_Auxiliary_Table *tbl_district_auxiliary
);

__global__ void prepare_payment_customer_kernel(
	int neworder_cnt, int payment_cnt,
	TPCC_Neworder_query *neworder_query,
	TPCC_Payment_query *payment_query,
	GACCO_neworder_result *neworder_result,
	GACCO_payment_result *payment_result,
	GACCO_Txn_Aux *txn_aux,
	GACCO_Access_Table *tbl_customer_record,
	GACCO_Auxiliary_Table *tbl_customer_auxiliary,
	const CUSTOMER_clast_index *customer_clast_index);

__global__ void exec_neworder_kernel(
	int neworder_cnt, int payment_cnt,
	TPCC_Neworder_query *neworder_query,
	TPCC_Payment_query *payment_query,
	GACCO_neworder_result *neworder_result,
	GACCO_payment_result *payment_result,
	GACCO_Txn_Aux *txn_aux,
	WAREHOUSE_Table *tbl_warehouse, DISTRICT_Table *tbl_district, CUSTOMER_Table *tbl_customer,
	HISTORY_Table *tbl_history, NEWORDER_Table *tbl_neworder, ORDER_Table *tbl_order,
	ORDERLINE_Table *tbl_orderline, STOCK_Table *tbl_stock, ITEM_Table *tbl_item,
	GACCO_Access_Table *tbl_warehouse_record, GACCO_Access_Table *tbl_district_record,
	GACCO_Access_Table *tbl_customer_record, GACCO_Access_Table *tbl_history_record,
	GACCO_Access_Table *tbl_neworder_record, GACCO_Access_Table *tbl_order_record,
	GACCO_Access_Table *tbl_orderline_record, GACCO_Access_Table *tbl_stock_record,
	GACCO_Access_Table *tbl_item_record,
	GACCO_Auxiliary_Table *tbl_warehouse_auxiliary, GACCO_Auxiliary_Table *tbl_district_auxiliary,
	GACCO_Auxiliary_Table *tbl_customer_auxiliary, GACCO_Auxiliary_Table *tbl_history_auxiliary,
	GACCO_Auxiliary_Table *tbl_neworder_auxiliary, GACCO_Auxiliary_Table *tbl_order_auxiliary,
	GACCO_Auxiliary_Table *tbl_orderline_auxiliary, GACCO_Auxiliary_Table *tbl_stock_auxiliary,
	GACCO_Auxiliary_Table *tbl_item_auxiliary);

__global__ void exec_neworder_warehouse_kernel(
	int neworder_cnt, int payment_cnt,
	TPCC_Neworder_query *neworder_query,
	TPCC_Payment_query *payment_query,
	GACCO_neworder_result *neworder_result,
	GACCO_payment_result *payment_result,
	GACCO_Txn_Aux *txn_aux,
	WAREHOUSE_Table *tbl_warehouse,
	size_t tbl_warehouse_size,
	GACCO_Access_Table *tbl_warehouse_record,
	GACCO_Auxiliary_Table *tbl_warehouse_auxiliary);

__global__ void exec_neworder_district_kernel(
	int neworder_cnt, int payment_cnt,
	TPCC_Neworder_query *neworder_query,
	TPCC_Payment_query *payment_query,
	GACCO_neworder_result *neworder_result,
	GACCO_payment_result *payment_result,
	GACCO_Txn_Aux *txn_aux,
	DISTRICT_Table *tbl_district,
	size_t tbl_district_size,
	GACCO_Access_Table *tbl_district_record,
	GACCO_Auxiliary_Table *tbl_district_auxiliary);

__global__ void exec_neworder_customer_kernel(
	int neworder_cnt, int payment_cnt,
	TPCC_Neworder_query *neworder_query,
	TPCC_Payment_query *payment_query,
	GACCO_neworder_result *neworder_result,
	GACCO_payment_result *payment_result,
	GACCO_Txn_Aux *txn_aux,
	CUSTOMER_Table *tbl_customer,
	size_t tbl_customer_size,
	GACCO_Access_Table *tbl_customer_record,
	GACCO_Auxiliary_Table *tbl_customer_auxiliary);

__global__ void exec_neworder_stock_kernel(
	int neworder_cnt, int payment_cnt,
	TPCC_Neworder_query *neworder_query,
	TPCC_Payment_query *payment_query,
	GACCO_neworder_result *neworder_result,
	GACCO_payment_result *payment_result,
	GACCO_Txn_Aux *txn_aux,
	STOCK_Table *tbl_stock, ITEM_Table *tbl_item,
	size_t tbl_stock_size, size_t tbl_item_size,
	GACCO_Access_Table *tbl_stock_record, GACCO_Access_Table *tbl_item_record,
	GACCO_Auxiliary_Table *tbl_stock_auxiliary, GACCO_Auxiliary_Table *tbl_item_auxiliary);

__global__ void exec_payment_kernel(
	int neworder_cnt, int payment_cnt,
	TPCC_Neworder_query *neworder_query,
	TPCC_Payment_query *payment_query,
	GACCO_neworder_result *neworder_result,
	GACCO_payment_result *payment_result,
	GACCO_Txn_Aux *txn_aux,
	WAREHOUSE_Table *tbl_warehouse, DISTRICT_Table *tbl_district, CUSTOMER_Table *tbl_customer,
	HISTORY_Table *tbl_history, NEWORDER_Table *tbl_neworder, ORDER_Table *tbl_order,
	ORDERLINE_Table *tbl_orderline, STOCK_Table *tbl_stock, ITEM_Table *tbl_item,
	GACCO_Access_Table *tbl_warehouse_record, GACCO_Access_Table *tbl_district_record,
	GACCO_Access_Table *tbl_customer_record, GACCO_Access_Table *tbl_history_record,
	GACCO_Access_Table *tbl_neworder_record, GACCO_Access_Table *tbl_order_record,
	GACCO_Access_Table *tbl_orderline_record, GACCO_Access_Table *tbl_stock_record,
	GACCO_Access_Table *tbl_item_record,
	GACCO_Auxiliary_Table *tbl_warehouse_auxiliary, GACCO_Auxiliary_Table *tbl_district_auxiliary,
	GACCO_Auxiliary_Table *tbl_customer_auxiliary, GACCO_Auxiliary_Table *tbl_history_auxiliary,
	GACCO_Auxiliary_Table *tbl_neworder_auxiliary, GACCO_Auxiliary_Table *tbl_order_auxiliary,
	GACCO_Auxiliary_Table *tbl_orderline_auxiliary, GACCO_Auxiliary_Table *tbl_stock_auxiliary,
	GACCO_Auxiliary_Table *tbl_item_auxiliary);

__global__ void exec_payment_warehouse_kernel(
	int neworder_cnt, int payment_cnt,
	TPCC_Neworder_query *neworder_query,
	TPCC_Payment_query *payment_query,
	GACCO_neworder_result *neworder_result,
	GACCO_payment_result *payment_result,
	GACCO_Txn_Aux *txn_aux,
	WAREHOUSE_Table *tbl_warehouse,
	size_t tbl_warehouse_size,
	GACCO_Access_Table *tbl_warehouse_record,
	GACCO_Auxiliary_Table *tbl_warehouse_auxiliary);

__global__ void exec_payment_district_kernel(
	int neworder_cnt, int payment_cnt,
	TPCC_Neworder_query *neworder_query,
	TPCC_Payment_query *payment_query,
	GACCO_neworder_result *neworder_result,
	GACCO_payment_result *payment_result,
	GACCO_Txn_Aux *txn_aux,
	DISTRICT_Table *tbl_district,
	size_t tbl_district_size,
	GACCO_Access_Table *tbl_district_record,
	GACCO_Auxiliary_Table *tbl_district_auxiliary);

__global__ void exec_payment_customer_kernel(
	int neworder_cnt, int payment_cnt,
	TPCC_Neworder_query *neworder_query,
	TPCC_Payment_query *payment_query,
	GACCO_neworder_result *neworder_result,
	GACCO_payment_result *payment_result,
	GACCO_Txn_Aux *txn_aux,
	CUSTOMER_Table *tbl_customer,
	size_t tbl_customer_size,
	GACCO_Access_Table *tbl_customer_record,
	GACCO_Auxiliary_Table *tbl_customer_auxiliary);

__global__ void prepare_ycsb_kernel(
	uint32_t batch_size,
	YCSB_query *ycsb_query,
	GACCO_ycsb_result *ycsb_result,
	GACCO_Txn_Aux *txn_aux,
	YCSB_Table *tbl_ycsb,
	GACCO_Access_Table *tbl_ycsb_record,
	GACCO_Auxiliary_Table *tbl_ycsb_auxiliary);

__global__ void exec_ycsb_kernel(
	uint32_t batch_size,
	YCSB_query *ycsb_query,
	GACCO_ycsb_result *ycsb_result,
	GACCO_Txn_Aux *txn_aux,
	YCSB_Table *tbl_ycsb,
	size_t tbl_ycsb_size,
	GACCO_Access_Table *tbl_ycsb_record,
	GACCO_Auxiliary_Table *tbl_ycsb_auxiliary);
#endif //GACCOHANDLE_CUH

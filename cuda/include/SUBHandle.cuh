#pragma once

#ifndef SUBHANDLE_CUH
#define SUBHANDLE_CUH

#include <iomanip>
#include <iostream>

#include "tpcc_config.h"
#include "tpcc_schema.h"
#include "tpcc_query.h"
#include "workload_config.h"
#include "GPUDatabase.cuh"

void PrintGpuMemoryUsage();

struct alignas(16) SUB_Txn_Aux {
	uint32_t *order_id;
	uint32_t *neworder_id;
	uint32_t *history_id;
	uint32_t *orderline_id;
	uint32_t *query_offset;
	uint32_t commit_cnt;
	uint32_t abort_cnt;
};

struct alignas(16) SUB_neworder_result {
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

struct alignas(16) SUB_payment_result {
	double w_ytd;
	double d_ytd;
	double c_balance;
	double c_ytd_payment;
	uint32_t c_id;
	uint32_t history_id;
	uint32_t raw, war, waw;
};


struct alignas(16) SUB_Result {
	uint32_t commit_cnt;
	uint32_t abort_cnt;
};

struct alignas(16) SUB_table_record {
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

class SUBHandle {
public:
	SUBHandle(const WorkloadConfig &config);

	~SUBHandle();

	void import_tpcc(void *export_queries, TPCC_OP type);

	void print_stats();

	template<bool FullTPCC = false>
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
	SUB_neworder_result *neworder_results_d_{nullptr};
	SUB_payment_result *payment_results_d_{nullptr};

	TPCC_Neworder_query *neworder_query_h_{nullptr};
	TPCC_Payment_query *payment_query_h_{nullptr};
	SUB_neworder_result *neworder_results_h_{nullptr};
	SUB_payment_result *payment_results_h_{nullptr};

	SUB_Txn_Aux *txn_aux_h_{nullptr};
	SUB_Txn_Aux *txn_aux_d_{nullptr};

	SUB_table_record *tbl_warehouse_record_h_{nullptr};
	SUB_table_record *tbl_district_record_h_{nullptr};
	SUB_table_record *tbl_customer_record_h_{nullptr};
	SUB_table_record *tbl_history_record_h_{nullptr};
	SUB_table_record *tbl_neworder_record_h_{nullptr};
	SUB_table_record *tbl_order_record_h_{nullptr};
	SUB_table_record *tbl_orderline_record_h_{nullptr};
	SUB_table_record *tbl_stock_record_h_{nullptr};
	SUB_table_record *tbl_item_record_h_{nullptr};

	SUB_table_record *tbl_warehouse_record_d_{nullptr};
	SUB_table_record *tbl_district_record_d_{nullptr};
	SUB_table_record *tbl_customer_record_d_{nullptr};
	SUB_table_record *tbl_history_record_d_{nullptr};
	SUB_table_record *tbl_neworder_record_d_{nullptr};
	SUB_table_record *tbl_order_record_d_{nullptr};
	SUB_table_record *tbl_orderline_record_d_{nullptr};
	SUB_table_record *tbl_stock_record_d_{nullptr};
	SUB_table_record *tbl_item_record_d_{nullptr};

	void *customer_query_cnt_temp_storage_{nullptr};
	size_t customer_query_cnt_temp_storage_bytes_ = 0;
	void *stock_exclusive_sum_temp_storage_{nullptr};
	size_t stock_exclusive_sum_temp_storage_bytes_ = 0;

	inline size_t estimate_common_gpu_bytes() const {
		size_t bytes = 0;
		bytes += tbl_district_size_ * sizeof(uint32_t);
		bytes += tbl_district_size_ * sizeof(uint32_t);
		bytes += tbl_district_size_ * sizeof(uint32_t);
		bytes += tbl_district_size_ * sizeof(uint32_t);
		bytes += batch_size_ * sizeof(uint32_t);
		bytes += sizeof(SUB_Txn_Aux);
		return bytes;
	}

	inline size_t estimate_tpcc_controller_gpu_bytes() const {
		size_t bytes = 0;
		bytes += neworder_size_ * sizeof(TPCC_Neworder_query);
		bytes += payment_size_ * sizeof(TPCC_Payment_query);
		bytes += neworder_size_ * sizeof(SUB_neworder_result);
		bytes += payment_size_ * sizeof(SUB_payment_result);

		bytes += batch_size_ * sizeof(uint32_t);
		bytes += batch_size_ * sizeof(uint32_t);
		bytes += batch_size_ * sizeof(uint32_t);
		bytes += batch_size_ * sizeof(uint32_t);
		bytes += tbl_customer_size_ * sizeof(uint32_t);
		bytes += tbl_customer_size_ * sizeof(uint32_t);
		bytes += tbl_customer_size_ * sizeof(uint32_t);
		bytes += tbl_customer_size_ * sizeof(uint32_t);
		bytes += tbl_customer_size_ * sizeof(uint32_t);
		bytes += tbl_customer_size_ * sizeof(uint32_t);
		bytes += sizeof(SUB_table_record);

		bytes += neworder_size_ * MAX_OL_CNT * sizeof(uint32_t);
		bytes += neworder_size_ * MAX_OL_CNT * sizeof(uint32_t);
		bytes += neworder_size_ * MAX_OL_CNT * sizeof(uint32_t);
		bytes += neworder_size_ * MAX_OL_CNT * sizeof(uint32_t);
		bytes += tbl_stock_size_ * sizeof(uint32_t);
		bytes += tbl_stock_size_ * sizeof(uint32_t);
		bytes += tbl_stock_size_ * sizeof(uint32_t);
		bytes += tbl_stock_size_ * sizeof(uint32_t);
		bytes += tbl_stock_size_ * sizeof(uint32_t);
		bytes += tbl_stock_size_ * sizeof(uint32_t);
		bytes += sizeof(SUB_table_record);

		bytes += customer_query_cnt_temp_storage_bytes_;
		bytes += stock_exclusive_sum_temp_storage_bytes_;
		return bytes;
	}

	inline size_t estimate_gpudatabase_gpu_bytes() const {
		size_t bytes = 0;
		bytes += tbl_warehouse_size_ * sizeof(WAREHOUSE_Table);
		bytes += tbl_district_size_ * sizeof(DISTRICT_Table);
		bytes += tbl_customer_size_ * sizeof(CUSTOMER_Table);
		bytes += tbl_stock_size_ * sizeof(STOCK_Table);
		bytes += tbl_item_size_ * sizeof(ITEM_Table);
		bytes += sizeof(CUSTOMER_clast_index);
		bytes += tbl_customer_size_ * sizeof(int);
		bytes += 1000 * tbl_district_size_ * sizeof(int);
		return bytes;
	}

	inline size_t estimate_controller_gpu_bytes() const {
		return estimate_common_gpu_bytes() + estimate_tpcc_controller_gpu_bytes();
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
		std::cout << "  [SUBHandle] GPUDatabase GPU footprint: "
				<< bytes_to_mib(gpudatabase_bytes) << " MiB" << std::endl;
		std::cout << "  [SUBHandle] SUB GPU footprint: "
				<< bytes_to_mib(controller_bytes) << " MiB"
				<< " (common " << bytes_to_mib(estimate_common_gpu_bytes())
				<< " MiB + tpcc " << bytes_to_mib(estimate_tpcc_controller_gpu_bytes()) << " MiB)"
				<< std::endl;
		std::cout << "  [SUBHandle] Total estimated GPU footprint: "
				<< bytes_to_mib(total_bytes) << " MiB" << std::endl;

		std::cout.flags(old_flags);
		std::cout.precision(old_precision);

		::PrintGpuMemoryUsage();
	}

	void clear_auxiliary_struct();

	template<bool FullTPCC>
	void prepare_kernel();

	template<bool FullTPCC>
	void tpcc_async_cpu_process(TPCCGPUDatabase *tpcc_db);

	// void ycsb_async_cpu_process(void *ycsb_db);
};


template<bool FullTPCC>
__global__ void SUB_prepare_customer_kernel(
	int neworder_cnt, int payment_cnt,
	TPCC_Neworder_query *neworder_query,
	TPCC_Payment_query *payment_query,
	SUB_neworder_result *neworder_result,
	SUB_payment_result *payment_result,
	SUB_Txn_Aux *txn_aux,
	SUB_table_record *tbl_customer_record,
	const CUSTOMER_clast_index *customer_clast_index);

template<bool FullTPCC>
__global__ void SUB_prepare_stock_kernel(
	int neworder_cnt, int payment_cnt,
	TPCC_Neworder_query *neworder_query,
	TPCC_Payment_query *payment_query,
	SUB_neworder_result *neworder_result,
	SUB_payment_result *payment_result,
	SUB_Txn_Aux *txn_aux,
	SUB_table_record *tbl_stock_record,
	ITEM_Table *item_table,
	const CUSTOMER_clast_index *customer_clast_index);

template<bool FullTPCC>
__global__ void SUB_compact_value_kernel(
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

struct CustomLessSUB {
	template<typename DataType>
	__device__ bool operator()(
		const DataType &lhs, const DataType &rhs) {
		return lhs < rhs;
	}
};

template<bool FullTPCC>
__global__ void SUB_execute_customer_kernel(
	int neworder_cnt, int payment_cnt,
	TPCC_Neworder_query *neworder_query,
	TPCC_Payment_query *payment_query,
	SUB_neworder_result *neworder_result,
	SUB_payment_result *payment_result,
	SUB_Txn_Aux *txn_aux,
	SUB_table_record *customer_record,
	CUSTOMER_Table *customer_table);


template<bool FullTPCC>
__global__ void SUB_execute_stock_kernel(
	int neworder_cnt, int payment_cnt,
	TPCC_Neworder_query *neworder_query,
	TPCC_Payment_query *payment_query,
	SUB_neworder_result *neworder_result,
	SUB_payment_result *payment_result,
	SUB_Txn_Aux *txn_aux,
	SUB_table_record *stock_record,
	STOCK_Table *stock_table);

#endif //SUBHANDLE_CUH

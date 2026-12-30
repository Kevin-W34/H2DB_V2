#pragma once

#ifndef EPICHANDLE_CUH
#define EPICHANDLE_CUH

#include <iomanip>
#include <iostream>

#include "tpcc_config.h"
#include "tpcc_schema.h"
#include "tpcc_query.h"
#include "workload_config.h"
#include "GPUDatabase.cuh"
#include "YCSBOutput.cuh"

void PrintGpuMemoryUsage();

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
	uint64_t i_price[MAX_OL_CNT];
	uint32_t s_offset[MAX_OL_CNT];
	uint64_t s_quantity[MAX_OL_CNT];
	uint64_t s_ytd[MAX_OL_CNT];
	uint64_t s_remote_cnt[MAX_OL_CNT];
};

struct alignas(16) EPIC_payment_result {
	double w_ytd;
	double d_ytd;
	double c_balance;
	double c_ytd_payment;
	uint32_t c_id;
	uint32_t history_id;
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

struct alignas(16) EPIC_Access_Plan {
	uint32_t txn_id;
	uint32_t query_offset;
	uint32_t key;
	uint32_t version_index; // 在全局版本池中的索引
	bool is_read_initial; // 是否读取初始值（即该 Batch 内没有前序写）
	bool is_write; // 是读还是写
};

struct alignas(16) EPIC_warehouse_version {
	EPIC_OP op;
	uint32_t txn_id;
	uint32_t query_offset;
};

struct alignas(16) EPIC_warehouse_scratchpad {
	double w_tax;
	double w_ytd;
	volatile bool readyFlag;
};

struct alignas(16) EPIC_district_version {
	EPIC_OP op;
	uint32_t txn_id;
	uint32_t query_offset;
};

struct alignas(16) EPIC_district_scratchpad {
	double d_tax;
	double d_ytd;
	volatile bool readyFlag;
};

struct alignas(16) EPIC_customer_version {
	EPIC_OP op;
	uint32_t txn_id;
	uint32_t query_offset;
};

struct alignas(16) EPIC_customer_scratchpad {
	double c_balance;
	double c_ytd_payment;
	uint64_t c_payment_cnt;
	volatile bool readyFlag;
};

struct alignas(16) EPIC_stock_version {
	EPIC_OP op;
	uint32_t txn_id;
	uint32_t query_offset;
};

struct alignas(16) EPIC_stock_scratchpad {
	uint64_t s_quantity;
	uint64_t s_ytd;
	uint64_t s_order_cnt;
	uint64_t s_remote_cnt;
	volatile bool readyFlag;
};

struct alignas(16) EPIC_ycsb_version {
	EPIC_OP op;
	uint32_t txn_id;
	uint32_t query_offset;
};

struct EPIC_ycsb_scratchpad {
	uint32_t value;
};

class EPICHandle {
public:
	EPICHandle(const WorkloadConfig &config);

	~EPICHandle();

	void import_tpcc(void *export_queries, TPCC_OP type);

	void import_ycsb(void *export_queries);

	void print_stats();

	template<bool FullTPCC = false>
	void run(void *gpu_db_handle);

	void get_results(uint32_t &commit_cnt, uint32_t &abort_cnt);

	const YCSBSlot *ycsb_results() const { return output_.data(); }

private:
	YCSBOutput output_;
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
	size_t tbl_ycsb_size_{0};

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
	uint32_t *warehouse_writes_glb_offset_d_{nullptr};
	uint32_t *warehouse_keys_d_{nullptr};
	uint32_t *warehouse_keys_d_sorted_{nullptr};
	EPIC_warehouse_version *warehouse_versions_d_{nullptr};
	EPIC_warehouse_version *warehouse_versions_d_sorted_{nullptr};
	EPIC_warehouse_scratchpad *warehouse_scratchpad_d_{nullptr};
	EPIC_Access_Plan *warehouse_access_plan_d_{nullptr};

	uint32_t *district_flag_d_{nullptr};
	uint32_t *district_writes_before_d_{nullptr};
	uint32_t *district_writes_glb_offset_d_{nullptr};
	uint32_t *district_keys_d_{nullptr};
	uint32_t *district_keys_d_sorted_{nullptr};
	EPIC_district_version *district_versions_d_{nullptr};
	EPIC_district_version *district_versions_d_sorted_{nullptr};
	EPIC_district_scratchpad *district_scratchpad_d_{nullptr};
	EPIC_Access_Plan *district_access_plan_d_{nullptr};

	uint32_t *customer_flag_d_{nullptr};
	uint32_t *customer_writes_before_d_{nullptr};
	uint32_t *customer_writes_glb_offset_d_{nullptr};
	uint32_t *customer_keys_d_{nullptr};
	uint32_t *customer_keys_d_sorted_{nullptr};
	EPIC_customer_version *customer_versions_d_{nullptr};
	EPIC_customer_version *customer_versions_d_sorted_{nullptr};
	EPIC_customer_scratchpad *customer_scratchpad_d_{nullptr};
	EPIC_Access_Plan *customer_access_plan_d_{nullptr};

	uint32_t *stock_flag_d_{nullptr};
	uint32_t *stock_writes_before_d_{nullptr};
	uint32_t *stock_writes_glb_offset_d_{nullptr};
	uint32_t *stock_keys_d_{nullptr};
	uint32_t *stock_keys_d_sorted_{nullptr};
	EPIC_stock_version *stock_versions_d_{nullptr};
	EPIC_stock_version *stock_versions_d_sorted_{nullptr};
	EPIC_stock_scratchpad *stock_scratchpad_d_{nullptr};
	EPIC_Access_Plan *stock_access_plan_d_{nullptr};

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


	YCSB_query *ycsb_query_d_{nullptr};
	YCSB_query *ycsb_query_h_{nullptr};
	uint32_t *ycsb_flag_d_{nullptr};
	uint32_t *ycsb_writes_before_d_{nullptr};
	uint32_t *ycsb_writes_glb_offset_d_{nullptr};
	uint32_t *ycsb_keys_d_{nullptr};
	uint32_t *ycsb_keys_d_sorted_{nullptr};
	EPIC_ycsb_version *ycsb_versions_d_{nullptr};
	EPIC_ycsb_version *ycsb_versions_d_sorted_{nullptr};
	EPIC_ycsb_scratchpad *ycsb_scratchpad_d_{nullptr};
	EPIC_Access_Plan *ycsb_access_plan_d_{nullptr};
	void *ycsb_sort_temp_storage_{nullptr};
	size_t ycsb_sort_temp_storage_bytes_ = 0;
	void *ycsb_scan_temp_storage_{nullptr};
	size_t ycsb_scan_temp_storage_bytes_ = 0;

	inline size_t estimate_common_gpu_bytes() const {
		size_t bytes = 0;
		bytes += tbl_district_size_ * sizeof(uint32_t);
		bytes += tbl_district_size_ * sizeof(uint32_t);
		bytes += tbl_district_size_ * sizeof(uint32_t);
		bytes += tbl_district_size_ * sizeof(uint32_t);
		bytes += batch_size_ * sizeof(uint32_t);
		bytes += sizeof(EPIC_Txn_Aux);
		return bytes;
	}

	inline size_t estimate_tpcc_controller_gpu_bytes() const {
		size_t bytes = 0;
		bytes += neworder_size_ * sizeof(TPCC_Neworder_query);
		bytes += payment_size_ * sizeof(TPCC_Payment_query);
		bytes += neworder_size_ * sizeof(EPIC_neworder_result);
		bytes += payment_size_ * sizeof(EPIC_payment_result);

		bytes += batch_size_ * sizeof(uint32_t) * 5;
		bytes += batch_size_ * sizeof(EPIC_warehouse_version) * 2;
		bytes += batch_size_ * sizeof(EPIC_warehouse_scratchpad);
		bytes += batch_size_ * sizeof(EPIC_Access_Plan);

		bytes += batch_size_ * sizeof(uint32_t) * 5;
		bytes += batch_size_ * sizeof(EPIC_district_version) * 2;
		bytes += batch_size_ * sizeof(EPIC_district_scratchpad);
		bytes += batch_size_ * sizeof(EPIC_Access_Plan);

		bytes += batch_size_ * sizeof(uint32_t) * 5;
		bytes += batch_size_ * sizeof(EPIC_customer_version) * 2;
		bytes += batch_size_ * sizeof(EPIC_customer_scratchpad);
		bytes += batch_size_ * sizeof(EPIC_Access_Plan);

		bytes += neworder_size_ * MAX_OL_CNT * sizeof(uint32_t) * 5;
		bytes += neworder_size_ * MAX_OL_CNT * sizeof(EPIC_stock_version) * 2;
		bytes += neworder_size_ * MAX_OL_CNT * sizeof(EPIC_stock_scratchpad);
		bytes += neworder_size_ * MAX_OL_CNT * sizeof(EPIC_Access_Plan);

		bytes += warehouse_sort_temp_storage_bytes_;
		bytes += district_sort_temp_storage_bytes_;
		bytes += customer_sort_temp_storage_bytes_;
		bytes += stock_sort_temp_storage_bytes_;
		bytes += warehouse_scan_temp_storage_bytes_;
		bytes += district_scan_temp_storage_bytes_;
		bytes += customer_scan_temp_storage_bytes_;
		bytes += stock_scan_temp_storage_bytes_;
		return bytes;
	}

	inline size_t estimate_ycsb_controller_gpu_bytes() const {
		size_t bytes = 0;
		bytes += batch_size_ * sizeof(YCSB_query);
		bytes += batch_size_ * YCSB_REQ_PER_TXN * sizeof(YCSBSlot);
		bytes += batch_size_ * YCSB_REQ_PER_TXN * sizeof(uint32_t) * 5;
		bytes += batch_size_ * YCSB_REQ_PER_TXN * sizeof(EPIC_ycsb_version) * 2;
		bytes += batch_size_ * YCSB_REQ_PER_TXN * sizeof(EPIC_ycsb_scratchpad);
		bytes += batch_size_ * YCSB_REQ_PER_TXN * sizeof(EPIC_Access_Plan);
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
			bytes += tbl_customer_size_ * sizeof(int);
			bytes += 1000 * tbl_district_size_ * sizeof(int);
			return bytes;
		}
		if (config_.benchmark == YCSB) {
			return tbl_ycsb_size_ * sizeof(YCSB_Table);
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
		std::cout << "  [EPICHandle] GPUDatabase GPU footprint: "
				<< bytes_to_mib(gpudatabase_bytes) << " MiB" << std::endl;
		std::cout << "  [EPICHandle] EPIC GPU footprint: "
				<< bytes_to_mib(controller_bytes) << " MiB";
		if (config_.benchmark == TPCC) {
			std::cout << " (common " << bytes_to_mib(estimate_common_gpu_bytes())
					<< " MiB + tpcc " << bytes_to_mib(estimate_tpcc_controller_gpu_bytes()) << " MiB)";
		} else if (config_.benchmark == YCSB) {
			std::cout << " (common " << bytes_to_mib(estimate_common_gpu_bytes())
					<< " MiB + ycsb " << bytes_to_mib(estimate_ycsb_controller_gpu_bytes()) << " MiB)";
		}
		std::cout << std::endl;
		std::cout << "  [EPICHandle] Total estimated GPU footprint: "
				<< bytes_to_mib(total_bytes) << " MiB" << std::endl;

		std::cout.flags(old_flags);
		std::cout.precision(old_precision);

		::PrintGpuMemoryUsage();
	}

	void clear_auxiliary_struct();

	template<bool FullTPCC>
	void prepare_tpcc_kernel();

	void prepare_ycsb_kernel();
};

template<bool FullTPCC>
__global__ void mark_neworder_warehouse_kernel(
	uint32_t neworder_cnt, uint32_t payment_cnt,
	TPCC_Neworder_query *neworder_query,
	TPCC_Payment_query *payment_query,
	EPIC_neworder_result *neworder_results,
	EPIC_payment_result *payment_results,
	EPIC_Txn_Aux *txn_aux,
	uint32_t *out_keys,
	uint32_t *out_flags,
	EPIC_warehouse_version *out_vals);

template<bool FullTPCC>
__global__ void mark_neworder_district_kernel(
	uint32_t neworder_cnt, uint32_t payment_cnt,
	TPCC_Neworder_query *neworder_query,
	TPCC_Payment_query *payment_query,
	EPIC_neworder_result *neworder_results,
	EPIC_payment_result *payment_results,
	EPIC_Txn_Aux *txn_aux,
	uint32_t *out_keys,
	uint32_t *out_flags,
	EPIC_district_version *out_vals);

template<bool FullTPCC>
__global__ void mark_neworder_customer_kernel(
	uint32_t neworder_cnt, uint32_t payment_cnt,
	TPCC_Neworder_query *neworder_query,
	TPCC_Payment_query *payment_query,
	EPIC_neworder_result *neworder_results,
	EPIC_payment_result *payment_results,
	EPIC_Txn_Aux *txn_aux,
	uint32_t *out_keys,
	uint32_t *out_flags,
	EPIC_customer_version *out_vals);

template<bool FullTPCC>
__global__ void mark_neworder_stock_kernel(
	uint32_t neworder_cnt, uint32_t payment_cnt,
	TPCC_Neworder_query *neworder_query,
	TPCC_Payment_query *payment_query,
	EPIC_neworder_result *neworder_results,
	EPIC_payment_result *payment_results,
	EPIC_Txn_Aux *txn_aux,
	uint32_t *out_keys,
	uint32_t *out_flags,
	EPIC_stock_version *out_vals,
	ITEM_Table *item_table);

template<bool FullTPCC>
__global__ void mark_payment_warehouse_kernel(
	uint32_t neworder_cnt, uint32_t payment_cnt,
	TPCC_Neworder_query *neworder_query,
	TPCC_Payment_query *payment_query,
	EPIC_neworder_result *neworder_results,
	EPIC_payment_result *payment_results,
	EPIC_Txn_Aux *txn_aux,
	uint32_t *out_keys,
	uint32_t *out_flags,
	EPIC_warehouse_version *out_vals);

template<bool FullTPCC>
__global__ void mark_payment_district_kernel(
	uint32_t neworder_cnt, uint32_t payment_cnt,
	TPCC_Neworder_query *neworder_query,
	TPCC_Payment_query *payment_query,
	EPIC_neworder_result *neworder_results,
	EPIC_payment_result *payment_results,
	EPIC_Txn_Aux *txn_aux,
	uint32_t *out_keys,
	uint32_t *out_flags,
	EPIC_district_version *out_vals);

template<bool FullTPCC>
__global__ void mark_payment_customer_kernel(
	uint32_t neworder_cnt, uint32_t payment_cnt,
	TPCC_Neworder_query *neworder_query,
	TPCC_Payment_query *payment_query,
	EPIC_neworder_result *neworder_results,
	EPIC_payment_result *payment_results,
	EPIC_Txn_Aux *txn_aux,
	uint32_t *out_keys,
	uint32_t *out_flags,
	EPIC_customer_version *out_vals,
	const CUSTOMER_clast_index *customer_clast_index);

template<typename T>
__global__ void extract_sorted_flags_kernel(
	uint32_t num_items,
	T *sorted_versions,
	uint32_t *out_sorted_flags) {
	uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
	if (idx < num_items) {
		// 如果是 WRITE，则 flag 为 1，用于 ExclusiveSum 计算写操作数量
		out_sorted_flags[idx] = sorted_versions[idx].op == WRITE;
	}
}

template<bool FullTPCC>
__global__ void generate_warehouse_plan_kernel(
	uint32_t num_items,
	uint32_t *sorted_flags, // 排序后的读写标志 (0=Read, 1=Write)
	uint32_t *writes_before, // ExclusiveSum 的结果
	uint32_t *glb_offsets,
	uint32_t *sorted_keys, // 排序后的 Key (用于处理边界)
	EPIC_warehouse_version *sorted_vals,
	EPIC_Access_Plan *out_plan);

template<bool FullTPCC>
__global__ void generate_district_plan_kernel(
	uint32_t num_items,
	uint32_t *sorted_flags, // 排序后的读写标志 (0=Read, 1=Write)
	uint32_t *writes_before, // ExclusiveSum 的结果
	uint32_t *glb_offsets,
	uint32_t *sorted_keys, // 排序后的 Key (用于处理边界)
	EPIC_district_version *sorted_vals,
	EPIC_Access_Plan *out_plan);

template<bool FullTPCC>
__global__ void generate_customer_plan_kernel(
	uint32_t num_items,
	uint32_t *sorted_flags, // 排序后的读写标志 (0=Read, 1=Write)
	uint32_t *writes_before, // ExclusiveSum 的结果
	uint32_t *glb_offsets,
	uint32_t *sorted_keys, // 排序后的 Key (用于处理边界)
	EPIC_customer_version *sorted_vals,
	EPIC_Access_Plan *out_plan);

template<bool FullTPCC>
__global__ void generate_stock_plan_kernel(
	uint32_t num_items,
	uint32_t *sorted_flags, // 排序后的读写标志 (0=Read, 1=Write)
	uint32_t *writes_before, // ExclusiveSum 的结果
	uint32_t *glb_offsets,
	uint32_t *sorted_keys, // 排序后的 Key (用于处理边界)
	EPIC_stock_version *sorted_vals,
	EPIC_Access_Plan *out_plan);


template<bool FullTPCC>
__global__ void execute_warehouse_kernel(
	uint32_t neworder_cnt, uint32_t payment_cnt,
	TPCC_Neworder_query *neworder_query,
	TPCC_Payment_query *payment_query,
	EPIC_neworder_result *neworder_results,
	EPIC_payment_result *payment_results,
	EPIC_warehouse_version *sorted_vals,
	volatile EPIC_warehouse_scratchpad *scratchpad,
	EPIC_Access_Plan *out_plan,
	uint32_t *sorted_keys,
	WAREHOUSE_Table *tbl_warehouse);

template<bool FullTPCC>
__global__ void execute_district_kernel(
	uint32_t neworder_cnt, uint32_t payment_cnt,
	TPCC_Neworder_query *neworder_query,
	TPCC_Payment_query *payment_query,
	EPIC_neworder_result *neworder_results,
	EPIC_payment_result *payment_results,
	EPIC_district_version *sorted_vals,
	EPIC_district_scratchpad *scratchpad,
	EPIC_Access_Plan *out_plan,
	uint32_t *sorted_keys,
	DISTRICT_Table *tbl_district);

template<bool FullTPCC>
__global__ void execute_customer_kernel(
	uint32_t neworder_cnt, uint32_t payment_cnt,
	TPCC_Neworder_query *neworder_query,
	TPCC_Payment_query *payment_query,
	EPIC_neworder_result *neworder_results,
	EPIC_payment_result *payment_results,
	EPIC_customer_version *sorted_vals,
	EPIC_customer_scratchpad *scratchpad,
	EPIC_Access_Plan *out_plan,
	uint32_t *sorted_keys,
	CUSTOMER_Table *tbl_customer);

template<bool FullTPCC>
__global__ void execute_stock_kernel(
	uint32_t neworder_cnt, uint32_t payment_cnt,
	TPCC_Neworder_query *neworder_query,
	TPCC_Payment_query *payment_query,
	EPIC_neworder_result *neworder_results,
	EPIC_payment_result *payment_results,
	EPIC_stock_version *sorted_vals,
	EPIC_stock_scratchpad *scratchpad,
	EPIC_Access_Plan *out_plan,
	uint32_t *sorted_keys,
	STOCK_Table *tbl_stock);

__global__ void mark_ycsb_kernel(
	uint32_t n, const YCSB_query *queries, uint32_t *keys, EPIC_ycsb_version *versions);

__global__ void generate_ycsb_plan_kernel(
	uint32_t n, const uint32_t *flags, const uint32_t *writes_before, const uint32_t *offsets,
	const uint32_t *keys, const EPIC_ycsb_version *versions, EPIC_Access_Plan *plans);

__global__ void fill_ycsb_versions(
	uint32_t n, const YCSB_query *queries, const EPIC_Access_Plan *plans, EPIC_ycsb_scratchpad *versions);

__global__ void execute_ycsb_kernel(
	uint32_t n, const EPIC_Access_Plan *plans, const EPIC_ycsb_scratchpad *versions,
	const YCSB_Table *table, YCSBSlot *out);

__global__ void publish_ycsb_versions(
	uint32_t n, const EPIC_Access_Plan *plans, const EPIC_ycsb_scratchpad *versions, YCSB_Table *table);
#endif //EPICHANDLE_CUH

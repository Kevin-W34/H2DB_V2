#pragma once

#ifndef THEOHANDLE_CUH
#define THEOHANDLE_CUH

#include <iomanip>
#include <iostream>

#include "tpcc_config.h"
#include "tpcc_schema.h"
#include "tpcc_query.h"
#include "workload_config.h"
#include "GPUDatabase.cuh"

void PrintGpuMemoryUsage();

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

	template<bool FullTPCC = false>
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

	inline size_t estimate_common_gpu_bytes() const {
		size_t bytes = 0;
		bytes += tbl_district_size_ * sizeof(uint32_t);
		bytes += tbl_district_size_ * sizeof(uint32_t);
		bytes += tbl_district_size_ * sizeof(uint32_t);
		bytes += tbl_district_size_ * sizeof(uint32_t);
		bytes += sizeof(THEO_Txn_Aux);
		return bytes;
	}

	inline size_t estimate_tpcc_controller_gpu_bytes() const {
		size_t bytes = 0;
		bytes += neworder_size_ * sizeof(TPCC_Neworder_query);
		bytes += payment_size_ * sizeof(TPCC_Payment_query);
		bytes += neworder_size_ * sizeof(THEO_neworder_result);
		bytes += payment_size_ * sizeof(THEO_payment_result);
		return bytes;
	}

	inline size_t estimate_ycsb_controller_gpu_bytes() const {
		return batch_size_ * sizeof(YCSB_Table);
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
			return static_cast<size_t>(config_.scale_factor) * YCSB_SF_UNIT_SIZE * sizeof(YCSB_Table);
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
		std::cout << "  [THEOHandle] GPUDatabase GPU footprint: "
				<< bytes_to_mib(gpudatabase_bytes) << " MiB" << std::endl;
		std::cout << "  [THEOHandle] THEO GPU footprint: "
				<< bytes_to_mib(controller_bytes) << " MiB";
		if (config_.benchmark == TPCC) {
			std::cout << " (common " << bytes_to_mib(estimate_common_gpu_bytes())
					<< " MiB + tpcc " << bytes_to_mib(estimate_tpcc_controller_gpu_bytes()) << " MiB)";
		} else if (config_.benchmark == YCSB) {
			std::cout << " (common " << bytes_to_mib(estimate_common_gpu_bytes())
					<< " MiB + ycsb " << bytes_to_mib(estimate_ycsb_controller_gpu_bytes()) << " MiB)";
		}
		std::cout << std::endl;
		std::cout << "  [THEOHandle] Total estimated GPU footprint: "
				<< bytes_to_mib(total_bytes) << " MiB" << std::endl;

		std::cout.flags(old_flags);
		std::cout.precision(old_precision);

		::PrintGpuMemoryUsage();
	}

	void clear_auxiliary_struct();
};

#endif //THEOHANDLE_CUH

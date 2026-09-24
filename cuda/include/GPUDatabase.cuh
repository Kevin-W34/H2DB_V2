#pragma once

#ifndef GPUDATABASE_CUH
#define GPUDATABASE_CUH
#include "tpcc_schema.h"
#include "tpcc_config.h"
#include "tpcc_query.h"

#include <vector>
#include <memory>
#include "ycsb_fifo_cache.h"
#include "experiment_config.h"
#include "ycsb_schema.h"
#include "ycsb_config.h"
#include "ycsb_query.h"

struct WorkloadConfig;

class TPCCGPUDatabase {
public:
	TPCCGPUDatabase(const WorkloadConfig &config);

	~TPCCGPUDatabase();

	void import(const void *export_data, TPCC_SCHEMA type);

	void init_clast_index();

	WAREHOUSE_Table *get_warehouse_cpu() { return tbl_warehouse_; }
	DISTRICT_Table *get_district_cpu() { return tbl_district_; }

	WAREHOUSE_Table *get_warehouse() { return tbl_warehouse_d_; }
	DISTRICT_Table *get_district() { return tbl_district_d_; }
	CUSTOMER_Table *get_customer() { return tbl_customer_d_; }
	HISTORY_Table *get_history() { return tbl_history_d_; }
	NEWORDER_Table *get_neworder() { return tbl_neworder_d_; }
	ORDER_Table *get_order() { return tbl_order_d_; }
	ORDERLINE_Table *get_orderline() { return tbl_orderline_d_; }
	STOCK_Table *get_stock() { return tbl_stock_d_; }
	ITEM_Table *get_item() { return tbl_item_d_; }
	CUSTOMER_clast_index *get_customer_clast_index() const { return customer_clast_index_d_; }

	__device__ uint64_t MakeWarehouseKey(uint32_t w_id);

	__device__ uint64_t MakeDistrictKey(uint32_t w_id, uint32_t d_id);

	__device__ uint64_t MakeCustomerKey(uint32_t w_id, uint32_t d_id, uint32_t c_id);

	__device__ uint64_t MakeHistoryKey(uint32_t w_id, uint32_t d_id, uint32_t c_id);

	__device__ uint64_t MakeNewOrderKey(uint32_t w_id, uint32_t d_id, uint32_t o_id);

	__device__ uint64_t MakeOrderKey(uint32_t w_id, uint32_t d_id, uint32_t o_id);

	__device__ uint64_t MakeOrderLineKey(uint32_t w_id, uint32_t d_id, uint32_t o_id, uint32_t ol_number);

	__device__ uint64_t MakeStockKey(uint32_t w_id, uint32_t i_id);

	__device__ uint64_t MakeItemKey(uint32_t i_id);

private:
	WAREHOUSE_Table *tbl_warehouse_{nullptr};
	DISTRICT_Table *tbl_district_{nullptr};
	CUSTOMER_Table *tbl_customer_{nullptr};
	HISTORY_Table *tbl_history_{nullptr};
	NEWORDER_Table *tbl_neworder_{nullptr};
	ORDER_Table *tbl_order_{nullptr};
	ORDERLINE_Table *tbl_orderline_{nullptr};
	STOCK_Table *tbl_stock_{nullptr};
	ITEM_Table *tbl_item_{nullptr};


	WAREHOUSE_Table *tbl_warehouse_d_{nullptr};
	size_t tbl_warehouse_size_{0};
	DISTRICT_Table *tbl_district_d_{nullptr};
	size_t tbl_district_size_{0};
	CUSTOMER_Table *tbl_customer_d_{nullptr};
	size_t tbl_customer_size_{0};
	HISTORY_Table *tbl_history_d_{nullptr};
	size_t tbl_history_size_{0};
	NEWORDER_Table *tbl_neworder_d_{nullptr};
	size_t tbl_neworder_size_{0};
	ORDER_Table *tbl_order_d_{nullptr};
	size_t tbl_order_size_{0};
	ORDERLINE_Table *tbl_orderline_d_{nullptr};
	size_t tbl_orderline_size_{0};
	STOCK_Table *tbl_stock_d_{nullptr};
	size_t tbl_stock_size_{0};
	ITEM_Table *tbl_item_d_{nullptr};
	size_t tbl_item_size_{0};

	CUSTOMER_clast_index *customer_clast_index_{nullptr};
	CUSTOMER_clast_index *customer_clast_index_h_{nullptr};
	CUSTOMER_clast_index *customer_clast_index_d_{nullptr};
};

__device__ inline int tpcc_payment_customer_find_id(
	unsigned int idx, TPCC_Payment_query *txn,
	const CUSTOMER_clast_index *index) {
	auto c_w_id = txn[idx].p_c_w_id - 1;
	auto c_d_id = txn[idx].p_c_d_id - 1;
	auto c_last_int = txn[idx].p_c_last_int;

	auto c_id_idx = index->c_last_int[(c_w_id * DIST_PER_WH + c_d_id) * 1000 + c_last_int];

	auto c_id = index->c_id[c_id_idx];

	return c_id;
}

class YCSBGPUDatabase {
public:
	YCSBGPUDatabase(const WorkloadConfig &config);

	~YCSBGPUDatabase();

	void import(const void *export_data);

	YCSB_Table *get_ycsb_cpu() {
#if H2DB_YCSB_ENABLE_SHARD_MIGRATION_EXPERIMENT && !H2DB_YCSB_MIGRATION_FULL_ROWS
		// Materialize the row view only for readers, outside the compact hot path.
		if (cpu_rows_stale) {
			for (size_t i = 0; i < tbl_ycsb_size_; ++i) tbl_ycsb_[i].txn_id = shard_versions[i];
			cpu_rows_stale = false;
		}
		cpu_rows_exposed_ = true;
#endif
		return tbl_ycsb_;
	}

	YCSB_Table *get_ycsb() { return tbl_ycsb_d_; }
#if H2DB_YCSB_ENABLE_OOC_EXPERIMENT
    bool ooc_active() const { return static_cast<bool>(ooc_cache); }
    size_t resident_table_bytes() const { return ooc_table_bytes_; }
    std::unique_ptr<YCSBFifoCache> ooc_cache;
    int32_t *ooc_slots_d{nullptr};
    void ooc_evict_hot(const uint32_t *target);
    size_t ooc_batches{0}, ooc_gpu_batches{0}, ooc_fallback_requests{0};
    size_t ooc_gpu_requests{0}, ooc_hot_requests{0};
    size_t ooc_prepare_batch(const std::vector<uint32_t>& shards);
    // Explicit readback for validation/export; call only after execution finishes.
    void ooc_flush();
#endif
#if H2DB_YCSB_ENABLE_SHARD_MIGRATION_EXPERIMENT
	// Pinned host arrays owned by this database and shared by all handles.
	// Accessed under the workload execution mutex; allocated/freed with CUDA.
	uint32_t *shard_owner{nullptr};
#if !H2DB_YCSB_MIGRATION_FULL_ROWS
	// All accepted txn_id results, including GPU-owned keys. Other columns immutable.
	uint32_t *shard_versions{nullptr};
	bool cpu_rows_stale{false};
	void record_shard_version(uint32_t key, uint32_t txn_id) {
		shard_versions[key] = txn_id;
		// Preserve a previously returned row pointer as a live view.
		if (cpu_rows_exposed_) tbl_ycsb_[key].txn_id = txn_id;
		else cpu_rows_stale = true;
	}
#endif
#endif

private:
#if H2DB_YCSB_ENABLE_OOC_EXPERIMENT
    size_t ooc_table_bytes_{0};
    void ooc_store(uint32_t shard, int32_t slot);
    void ooc_load(uint32_t shard, int32_t slot);
#endif
#if H2DB_YCSB_ENABLE_SHARD_MIGRATION_EXPERIMENT
	size_t shard_count_{0};
#endif
#if H2DB_YCSB_ENABLE_SHARD_MIGRATION_EXPERIMENT && !H2DB_YCSB_MIGRATION_FULL_ROWS
	bool cpu_rows_exposed_{false};
#endif
	YCSB_Table *tbl_ycsb_{nullptr}; // pinned host table owned via cudaMallocHost/cudaFreeHost
	size_t tbl_ycsb_size_{0};

	YCSB_Table *tbl_ycsb_d_{nullptr};
};
#endif //GPUDATABASE_CUH

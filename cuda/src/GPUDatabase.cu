#include "GPUDatabase.cuh"

#include <chrono>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include "cc_config.h"
#include <cub/device/device_scan.cuh>

#include "common_gpu.cuh"
#include "workload_config.h"

TPCCGPUDatabase::TPCCGPUDatabase(const WorkloadConfig &config)
	: tbl_warehouse_size_(config.scale_factor),
	  tbl_district_size_(config.scale_factor * DIST_PER_WH),
	  tbl_customer_size_(config.scale_factor * DIST_PER_WH * CUST_PER_DIST),
	  tbl_history_size_(config.scale_factor * DIST_PER_WH * CUST_PER_DIST),
	  tbl_neworder_size_(config.scale_factor * DIST_PER_WH * CUST_PER_DIST),
	  tbl_order_size_(config.scale_factor * DIST_PER_WH * CUST_PER_DIST),
	  tbl_orderline_size_(config.scale_factor * DIST_PER_WH * OL_PER_DIST),
	  tbl_stock_size_(config.scale_factor * MAX_ITEMS),
	  tbl_item_size_(MAX_ITEMS) {
	tbl_warehouse_ = new WAREHOUSE_Table[tbl_warehouse_size_];
	tbl_district_ = new DISTRICT_Table[tbl_district_size_];
	tbl_customer_ = new CUSTOMER_Table[tbl_customer_size_];
	tbl_stock_ = new STOCK_Table[tbl_stock_size_];
	tbl_item_ = new ITEM_Table[tbl_item_size_];

	CUDA_CHECK(cudaMalloc(&tbl_warehouse_d_, tbl_warehouse_size_ * sizeof(WAREHOUSE_Table)));
	CUDA_CHECK(cudaMalloc(&tbl_district_d_, tbl_district_size_ * sizeof(DISTRICT_Table)));
	CUDA_CHECK(cudaMalloc(&tbl_customer_d_, tbl_customer_size_ * sizeof(CUSTOMER_Table)));
	// CUDA_CHECK(cudaMalloc(&tbl_history_d_, tbl_history_size_ * sizeof(HISTORY_Table)));
	// CUDA_CHECK(cudaMalloc(&tbl_neworder_d_, tbl_neworder_size_ * sizeof(NEWORDER_Table)));
	// CUDA_CHECK(cudaMalloc(&tbl_order_d_, tbl_order_size_ * sizeof(ORDER_Table)));
	// CUDA_CHECK(cudaMalloc(&tbl_orderline_d_, tbl_orderline_size_ * sizeof(ORDERLINE_Table)));
	CUDA_CHECK(cudaMalloc(&tbl_stock_d_, tbl_stock_size_ * sizeof(STOCK_Table)));
	CUDA_CHECK(cudaMalloc(&tbl_item_d_, tbl_item_size_ * sizeof(ITEM_Table)));

	CUDA_CHECK(cudaMemset(tbl_warehouse_d_,0,tbl_warehouse_size_ * sizeof(WAREHOUSE_Table)));
	CUDA_CHECK(cudaMemset(tbl_district_d_,0,tbl_district_size_ * sizeof(DISTRICT_Table)));
	CUDA_CHECK(cudaMemset(tbl_customer_d_,0,tbl_customer_size_ * sizeof(CUSTOMER_Table)));
	// CUDA_CHECK(cudaMemset(tbl_history_d_,0,tbl_history_size_ * sizeof(HISTORY_Table)));
	// CUDA_CHECK(cudaMemset(tbl_neworder_d_,0,tbl_neworder_size_ * sizeof(NEWORDER_Table)));
	// CUDA_CHECK(cudaMemset(tbl_order_d_,0,tbl_order_size_ * sizeof(ORDER_Table)));
	// CUDA_CHECK(cudaMemset(tbl_orderline_d_,0,tbl_orderline_size_ * sizeof(ORDERLINE_Table)));
	CUDA_CHECK(cudaMemset(tbl_stock_d_,0,tbl_stock_size_ * sizeof(STOCK_Table)));
	CUDA_CHECK(cudaMemset(tbl_item_d_,0,tbl_item_size_ * sizeof(ITEM_Table)));


	CUDA_CHECK(cudaMallocHost(&customer_clast_index_,sizeof(CUSTOMER_clast_index)));
	CUDA_CHECK(cudaMallocHost(&customer_clast_index_->c_id,sizeof(int)*tbl_customer_size_));
	CUDA_CHECK(cudaMallocHost(&customer_clast_index_->c_last_int,sizeof(int)*1000*tbl_district_size_));
	std::memset(customer_clast_index_->c_id, 0, sizeof(int) * tbl_customer_size_);
	std::memset(customer_clast_index_->c_last_int, 0, sizeof(int) * 1000 * tbl_district_size_);
	CUDA_CHECK(cudaMallocHost(&customer_clast_index_h_,sizeof(CUSTOMER_clast_index)));
	CUDA_CHECK(cudaMalloc(&customer_clast_index_h_->c_id,sizeof(int)*tbl_customer_size_));
	CUDA_CHECK(cudaMalloc(&customer_clast_index_h_->c_last_int,sizeof(int)*1000*tbl_district_size_));
	CUDA_CHECK(cudaMemset(customer_clast_index_h_->c_id,0,sizeof(int)*tbl_customer_size_));
	CUDA_CHECK(cudaMemset(customer_clast_index_h_->c_last_int, 0, sizeof(int) * 1000 * tbl_district_size_));
	CUDA_CHECK(cudaMalloc(&customer_clast_index_d_,sizeof(CUSTOMER_clast_index)));
	CUDA_CHECK(cudaMemcpy(customer_clast_index_d_,customer_clast_index_h_,
		sizeof(CUSTOMER_clast_index),cudaMemcpyHostToDevice));

	PrintGpuMemoryUsage();
}

TPCCGPUDatabase::~TPCCGPUDatabase() {
	delete[]tbl_warehouse_;
	delete[]tbl_district_;
	delete[]tbl_customer_;
	delete[]tbl_stock_;
	delete[]tbl_item_;

	CUDA_CHECK(cudaFree(tbl_warehouse_d_));
	CUDA_CHECK(cudaFree(tbl_district_d_));
	CUDA_CHECK(cudaFree(tbl_customer_d_));
	// CUDA_CHECK(cudaFree(tbl_history_d_));
	// CUDA_CHECK(cudaFree(tbl_neworder_d_));
	// CUDA_CHECK(cudaFree(tbl_order_d_));
	// CUDA_CHECK(cudaFree(tbl_orderline_d_));
	CUDA_CHECK(cudaFree(tbl_stock_d_));
	CUDA_CHECK(cudaFree(tbl_item_d_));

	CUDA_CHECK(cudaFreeHost(customer_clast_index_->c_id));
	CUDA_CHECK(cudaFreeHost(customer_clast_index_->c_last_int));
	CUDA_CHECK(cudaFreeHost(customer_clast_index_));
	CUDA_CHECK(cudaFree(customer_clast_index_h_->c_id));
	CUDA_CHECK(cudaFree(customer_clast_index_h_->c_last_int));
	CUDA_CHECK(cudaFreeHost(customer_clast_index_h_));
	CUDA_CHECK(cudaFree(customer_clast_index_d_));
	PrintGpuMemoryUsage();
}

void TPCCGPUDatabase::import(const void *export_data, TPCC_SCHEMA type) {
	if (type == TPCC_SCHEMA::WAREHOUSE) {
		std::memcpy(tbl_warehouse_, export_data, tbl_warehouse_size_ * sizeof(WAREHOUSE_Table));
		CUDA_CHECK(cudaMemcpy(tbl_warehouse_d_, export_data,
			tbl_warehouse_size_ * sizeof(WAREHOUSE_Table), cudaMemcpyHostToDevice));
	} else if (type == TPCC_SCHEMA::DISTRICT) {
		std::memcpy(tbl_district_, export_data, tbl_district_size_ * sizeof(DISTRICT_Table));
		CUDA_CHECK(cudaMemcpy(tbl_district_d_, export_data,
			tbl_district_size_ * sizeof(DISTRICT_Table), cudaMemcpyHostToDevice));
	} else if (type == TPCC_SCHEMA::CUSTOMER) {
		std::memcpy(tbl_customer_, export_data, tbl_customer_size_ * sizeof(CUSTOMER_Table));
		CUDA_CHECK(cudaMemcpy(tbl_customer_d_, export_data,
			tbl_customer_size_ * sizeof(CUSTOMER_Table), cudaMemcpyHostToDevice));
	} else if (type == TPCC_SCHEMA::HISTORY) {
	} else if (type == TPCC_SCHEMA::NEWORDER) {
	} else if (type == TPCC_SCHEMA::ORDER) {
	} else if (type == TPCC_SCHEMA::ORDERLINE) {
	} else if (type == TPCC_SCHEMA::STOCK) {
		std::memcpy(tbl_stock_, export_data, tbl_stock_size_ * sizeof(STOCK_Table));
		CUDA_CHECK(cudaMemcpy(tbl_stock_d_, export_data,
			tbl_stock_size_ * sizeof(STOCK_Table), cudaMemcpyHostToDevice));
	} else if (type == TPCC_SCHEMA::ITEM) {
		std::memcpy(tbl_item_, export_data, tbl_item_size_ * sizeof(ITEM_Table));
		CUDA_CHECK(cudaMemcpy(tbl_item_d_, export_data,
			tbl_item_size_ * sizeof(ITEM_Table), cudaMemcpyHostToDevice));
	} else {
		std::cout << "Error: unknown table type" << std::endl;
	}
}

void TPCCGPUDatabase::init_clast_index() {
	auto start = std::chrono::high_resolution_clock::now();
	CUDA_CHECK(cudaMemset(customer_clast_index_->c_id,0,sizeof(int)*tbl_customer_size_));
	CUDA_CHECK(cudaMemset(customer_clast_index_->c_last_int,0,sizeof(int)*1000*tbl_district_size_));
	auto table = tbl_customer_;
	for (auto i = 0; i < tbl_customer_size_; ++i) {
		auto c_w_id = table[i].C_W_ID - 1;
		auto c_d_id = table[i].C_D_ID - 1;
		auto c_last_int = table[i].C_LAST_int;
		auto idx = (c_w_id * DIST_PER_WH + c_d_id) * 1000 + c_last_int;
		++customer_clast_index_->c_last_int[idx];
	}

	int *d_in = nullptr;
	int *d_out = nullptr;
	int *out = nullptr;
	int size = 1000;
	CUDA_CHECK(cudaMalloc(&d_in,sizeof(int)*size));
	CUDA_CHECK(cudaMalloc(&d_out,sizeof(int)*size));
	CUDA_CHECK(cudaMallocHost(&out,sizeof(int)*size));
	for (auto i = 0; i < tbl_district_size_; ++i) {
		void *d_temp_storage = nullptr;
		size_t temp_storage_bytes = 0;
		CUDA_CHECK(cudaMemcpy(d_in,customer_clast_index_->c_last_int+i*size,sizeof(int)*size,cudaMemcpyHostToDevice));
		// 第一次调用获取临时存储大小
		cub::DeviceScan::ExclusiveSum(d_temp_storage, temp_storage_bytes, d_in, d_out, size);
		// 分配临时存储
		CUDA_CHECK(cudaMalloc(&d_temp_storage, temp_storage_bytes));
		// 真正执行 exclusive scan
		cub::DeviceScan::ExclusiveSum(d_temp_storage, temp_storage_bytes, d_in, d_out, size);
		CUDA_CHECK(cudaDeviceSynchronize());
		CUDA_CHECK(cudaFree(d_temp_storage));
		// 调用 GPU 核心逻辑
		CUDA_CHECK(cudaMemcpy(out, d_out, size * sizeof(int), cudaMemcpyDeviceToHost));
		CUDA_CHECK(cudaMemcpy(customer_clast_index_->c_last_int+i*size, d_out,
			size * sizeof(int), cudaMemcpyDeviceToHost));

		for (auto j = 0; j < CUST_PER_DIST; ++j) {
			auto table_idx = i * CUST_PER_DIST + j;
			auto c_id = table[table_idx].C_ID;
			auto c_last_int = table[table_idx].C_LAST_int;
			auto idx = out[c_last_int]++;
			customer_clast_index_->c_id[CUST_PER_DIST * i + idx] = c_id;
		}
	}
	CUDA_CHECK(cudaFree(d_in));
	CUDA_CHECK(cudaFree(d_out));
	CUDA_CHECK(cudaFreeHost(out));

	CUDA_CHECK(cudaMemcpy(customer_clast_index_h_->c_id,customer_clast_index_->c_id,
		sizeof(int)*tbl_customer_size_,cudaMemcpyHostToDevice));
	CUDA_CHECK(cudaMemcpy(customer_clast_index_h_->c_last_int,customer_clast_index_->c_last_int,
		sizeof(int)*1000*tbl_district_size_,cudaMemcpyHostToDevice));

	auto stop = std::chrono::high_resolution_clock::now();
	auto dur = std::chrono::duration_cast<std::chrono::milliseconds>(stop - start).count();
	std::cout << "[GPUDatabase] init c last index time: " << dur << " ms" << std::endl;
}

__device__ uint64_t TPCCGPUDatabase::MakeWarehouseKey(uint32_t w_id) {
	return w_id - 1;
}

__device__ uint64_t TPCCGPUDatabase::MakeDistrictKey(uint32_t w_id, uint32_t d_id) {
	return (w_id - 1) * DIST_PER_WH + (d_id - 1);
}

__device__ uint64_t TPCCGPUDatabase::MakeCustomerKey(uint32_t w_id, uint32_t d_id, uint32_t c_id) {
	return (w_id - 1) * CUST_PER_DIST + (d_id - 1) * CUST_PER_DIST + (c_id - 1);
}

__device__ uint64_t TPCCGPUDatabase::MakeHistoryKey(uint32_t w_id, uint32_t d_id, uint32_t h_id) {
	return (w_id - 1) * CUST_PER_DIST + (d_id - 1) * CUST_PER_DIST + (h_id - 1);
}

__device__ uint64_t TPCCGPUDatabase::MakeNewOrderKey(uint32_t w_id, uint32_t d_id, uint32_t o_id) {
	return ((w_id - 1) * DIST_PER_WH + (d_id - 1)) * CUST_PER_DIST + (o_id - 1);
}

__device__ uint64_t TPCCGPUDatabase::MakeOrderKey(uint32_t w_id, uint32_t d_id, uint32_t o_id) {
	return ((w_id - 1) * DIST_PER_WH + (d_id - 1)) * CUST_PER_DIST + (o_id - 1);
}

__device__ uint64_t TPCCGPUDatabase::MakeOrderLineKey(uint32_t w_id, uint32_t d_id, uint32_t o_id, uint32_t ol_number) {
	return ((w_id - 1) * DIST_PER_WH + (d_id - 1)) * OL_PER_DIST + (o_id - 1) * MAX_OL_CNT + (ol_number - 1);
}

__device__ uint64_t TPCCGPUDatabase::MakeStockKey(uint32_t w_id, uint32_t i_id) {
	return (w_id - 1) * MAX_ITEMS + (i_id - 1);
}

__device__ uint64_t TPCCGPUDatabase::MakeItemKey(uint32_t i_id) {
	return i_id - 1;
}

YCSBGPUDatabase::YCSBGPUDatabase(const WorkloadConfig &config)
	: tbl_ycsb_size_(config.scale_factor * YCSB_SF_UNIT_SIZE) {
    size_t table_bytes = tbl_ycsb_size_ * sizeof(YCSB_Table);
#if H2DB_YCSB_ENABLE_OOC_EXPERIMENT
    const size_t limit = H2DB_YCSB_GPU_TABLE_LIMIT_MB * 1024ULL * 1024ULL;
    if (config.selected_cc == SUBSTREAM && table_bytes > limit) {
        const size_t shards = (tbl_ycsb_size_ + H2DB_YCSB_MIGRATION_SHARD_ROWS - 1)
                            / H2DB_YCSB_MIGRATION_SHARD_ROWS;
        const size_t capacity = limit / (H2DB_YCSB_MIGRATION_SHARD_ROWS * sizeof(YCSB_Table));
        ooc_cache = std::make_unique<YCSBFifoCache>(shards, capacity);
        table_bytes = capacity * H2DB_YCSB_MIGRATION_SHARD_ROWS * sizeof(YCSB_Table);
        CUDA_CHECK(cudaMalloc(&ooc_slots_d, shards * sizeof(int32_t)));
        CUDA_CHECK(cudaMemset(ooc_slots_d, 0xff, shards * sizeof(int32_t)));
    }
    ooc_table_bytes_ = table_bytes;
    if (config.selected_cc == SUBSTREAM)
        std::cout << "[YCSB-OOC] active=" << ooc_active() << " table_bytes="
                  << tbl_ycsb_size_ * sizeof(YCSB_Table) << " limit_bytes=" << limit
                  << " resident_bytes=" << table_bytes << " slots="
                  << (ooc_active() ? ooc_cache->free_slots.size() : 0)
                  << " full_rows=" << H2DB_YCSB_MIGRATION_FULL_ROWS << '\n';
#endif
    CUDA_CHECK(cudaMalloc(&tbl_ycsb_d_, table_bytes));
	CUDA_CHECK(cudaMallocHost(&tbl_ycsb_, tbl_ycsb_size_ * sizeof(YCSB_Table)));
#if H2DB_YCSB_ENABLE_SHARD_MIGRATION_EXPERIMENT
	shard_count_ = (tbl_ycsb_size_ + H2DB_YCSB_MIGRATION_SHARD_ROWS - 1) / H2DB_YCSB_MIGRATION_SHARD_ROWS;
	CUDA_CHECK(cudaMallocHost(&shard_owner, shard_count_ * sizeof(uint32_t)));
	std::fill_n(shard_owner, shard_count_, 0u);
#if !H2DB_YCSB_MIGRATION_FULL_ROWS
	CUDA_CHECK(cudaMallocHost(&shard_versions, tbl_ycsb_size_ * sizeof(uint32_t)));
#endif
#endif
}

YCSBGPUDatabase::~YCSBGPUDatabase() {
#if H2DB_YCSB_ENABLE_OOC_EXPERIMENT
    if (ooc_active())
        std::cout << "[YCSB-OOC] loads=" << ooc_cache->loads << " evictions="
                  << ooc_cache->evictions << " hits=" << ooc_cache->hits
                  << " fallback_shards=" << ooc_cache->fallbacks
                  << " fallback_requests=" << ooc_fallback_requests
                  << " gpu_requests=" << ooc_gpu_requests << " hot_requests=" << ooc_hot_requests
                  << " batches=" << ooc_batches << " gpu_batches=" << ooc_gpu_batches << '\n';
    if (ooc_slots_d) CUDA_CHECK(cudaFree(ooc_slots_d));
#endif
#if H2DB_YCSB_ENABLE_SHARD_MIGRATION_EXPERIMENT
	CUDA_CHECK(cudaFreeHost(shard_owner));
#if !H2DB_YCSB_MIGRATION_FULL_ROWS
	CUDA_CHECK(cudaFreeHost(shard_versions));
#endif
#endif
	CUDA_CHECK(cudaFreeHost(tbl_ycsb_));
	CUDA_CHECK(cudaFree(tbl_ycsb_d_));
}

void YCSBGPUDatabase::import(const void *export_data) {
#if H2DB_YCSB_ENABLE_SHARD_MIGRATION_EXPERIMENT
	std::fill_n(shard_owner, shard_count_, 0u);
#if !H2DB_YCSB_MIGRATION_FULL_ROWS
	const auto *rows = static_cast<const YCSB_Table *>(export_data);
	for (size_t i = 0; i < tbl_ycsb_size_; ++i) shard_versions[i] = rows[i].txn_id;
	cpu_rows_stale = false;
#endif
#endif
	std::memcpy(tbl_ycsb_, export_data, tbl_ycsb_size_ * sizeof(YCSB_Table));
#if H2DB_YCSB_ENABLE_OOC_EXPERIMENT
    if (ooc_active()) {
        const size_t capacity = ooc_table_bytes_ / (H2DB_YCSB_MIGRATION_SHARD_ROWS * sizeof(YCSB_Table));
        ooc_cache = std::make_unique<YCSBFifoCache>(shard_count_, capacity);
        ooc_batches = ooc_gpu_batches = ooc_fallback_requests = 0;
        ooc_gpu_requests = ooc_hot_requests = 0;
        std::fill_n(shard_owner, shard_count_, 1u);
        CUDA_CHECK(cudaMemset(ooc_slots_d, 0xff, shard_count_ * sizeof(int32_t)));
        return; // Host backing table is complete; GPU cache starts empty.
    }
#endif
	CUDA_CHECK(cudaMemcpy(tbl_ycsb_d_, export_data,
		tbl_ycsb_size_ * sizeof(YCSB_Table), cudaMemcpyHostToDevice));
}

#if H2DB_YCSB_ENABLE_OOC_EXPERIMENT
void YCSBGPUDatabase::ooc_store(uint32_t shard, int32_t slot) {
    const size_t first = shard * H2DB_YCSB_MIGRATION_SHARD_ROWS;
    const size_t rows = std::min<size_t>(H2DB_YCSB_MIGRATION_SHARD_ROWS, tbl_ycsb_size_ - first);
    auto *gpu = tbl_ycsb_d_ + slot * H2DB_YCSB_MIGRATION_SHARD_ROWS;
#if H2DB_YCSB_MIGRATION_FULL_ROWS
    CUDA_CHECK(cudaMemcpy(tbl_ycsb_ + first, gpu, rows * sizeof(YCSB_Table), cudaMemcpyDeviceToHost));
#else
    // The existing executor mutates only txn_id. Never overwrite immutable payloads.
    CUDA_CHECK(cudaMemcpy2D(shard_versions + first, sizeof(uint32_t),
        &gpu->txn_id, sizeof(YCSB_Table), sizeof(uint32_t), rows, cudaMemcpyDeviceToHost));
    cpu_rows_stale = true;
    if (cpu_rows_exposed_)
        for (size_t i = 0; i < rows; ++i) tbl_ycsb_[first + i].txn_id = shard_versions[first + i];
#endif
}

void YCSBGPUDatabase::ooc_load(uint32_t shard, int32_t slot) {
    const size_t first = shard * H2DB_YCSB_MIGRATION_SHARD_ROWS;
    const size_t rows = std::min<size_t>(H2DB_YCSB_MIGRATION_SHARD_ROWS, tbl_ycsb_size_ - first);
    auto *gpu = tbl_ycsb_d_ + slot * H2DB_YCSB_MIGRATION_SHARD_ROWS;
#if H2DB_YCSB_MIGRATION_FULL_ROWS
    CUDA_CHECK(cudaMemcpy(gpu, tbl_ycsb_ + first, rows * sizeof(YCSB_Table), cudaMemcpyHostToDevice));
#else
    CUDA_CHECK(cudaMemcpy2D(&gpu->txn_id, sizeof(YCSB_Table),
        shard_versions + first, sizeof(uint32_t), sizeof(uint32_t), rows, cudaMemcpyHostToDevice));
#endif
}

void YCSBGPUDatabase::ooc_evict_hot(const uint32_t *target) {
    for (size_t shard = 0; shard < shard_count_; ++shard) {
        if (target[shard]) {
            ooc_cache->remove(shard, [this](uint32_t s, int32_t slot) { ooc_store(s, slot); });
            shard_owner[shard] = 1;
        }
    }
}

size_t YCSBGPUDatabase::ooc_prepare_batch(const std::vector<uint32_t>& shards) {
    ++ooc_batches;
    const size_t cpu_shards = ooc_cache->prepare_batch(shards,
        [this](uint32_t s, int32_t slot) { ooc_store(s, slot); shard_owner[s] = 1; },
        [this](uint32_t s, int32_t slot) { ooc_load(s, slot); shard_owner[s] = 0; });
    CUDA_CHECK(cudaMemcpy(ooc_slots_d, ooc_cache->slot.data(),
        shard_count_ * sizeof(int32_t), cudaMemcpyHostToDevice));
    return cpu_shards;
}

void YCSBGPUDatabase::ooc_flush() {
    if (!ooc_active()) return;
    for (auto shard : ooc_cache->fifo) ooc_store(shard, ooc_cache->slot[shard]);
}
#endif

#pragma once

#ifndef TPCC_DATABASE_H
#define TPCC_DATABASE_H

#include "database.h"
#include "tpcc_schema.h"
#include <vector>
#include <algorithm>
#include <iostream>

#include "gpu_interface.cuh"

// 辅助函数：生成 C_LAST 索引的 Key
inline std::string MakeCustomerLastNameKey(int w_id, int d_id, const char *c_last) {
	return std::to_string(w_id) + ":" + std::to_string(d_id) + ":" + std::string(c_last);
}

template<typename HeaderPolicy, bool FullTPCC = false>
class TPCCDatabase : public Database {
public:
	TPCCDatabase(const WorkloadConfig &config)
		: Database(config),
		  c_last_index_(GlobalMemoryPool::GetInstance().get_resource()) {
	}

	// 定义 PMR 类型以利用全局内存池
	// Key: std::pmr::string (为了完全利用内存池，避免小字符串分配碎片)
	// Value: std::pmr::vector<uint32_t>
	using PmrString = std::pmr::string;
	using PmrVectorU32 = std::pmr::vector<uint32_t>;
	using CLastIndexMap = std::pmr::unordered_map<PmrString, PmrVectorU32>;

	// 表指针定义
	Table_CHM<WAREHOUSE_Table, HeaderPolicy> *tbl_warehouse_ = nullptr;
	Table_CHM<DISTRICT_Table, HeaderPolicy> *tbl_district_ = nullptr;
	Table_CHM<CUSTOMER_Table, HeaderPolicy> *tbl_customer_ = nullptr;
	Table_CHM<HISTORY_Table, HeaderPolicy> *tbl_history_ = nullptr;
	Table_CHM<NEWORDER_Table, HeaderPolicy> *tbl_new_order_ = nullptr;
	Table_CHM<ORDER_Table, HeaderPolicy> *tbl_orders_ = nullptr;
	Table_CHM<ORDERLINE_Table, HeaderPolicy> *tbl_order_line_ = nullptr;
	Table_CHM<ITEM_Table, HeaderPolicy> *tbl_item_ = nullptr;
	Table_CHM<STOCK_Table, HeaderPolicy> *tbl_stock_ = nullptr;

	// Key: "W_ID:D_ID:C_LAST", Value: vector of C_IDs
	CLastIndexMap c_last_index_;

	void *gpu_db_handle_{nullptr};

	void *get_gpu_db_handle() override { return gpu_db_handle_; }

	// --- 新增：索引构建辅助函数 ---
	void InsertCustomerLastNameIndex(int w_id, int d_id, const char *c_last, uint32_t c_id) {
		// 生成标准 string key
		std::string key_str = MakeCustomerLastNameKey(w_id, d_id, c_last);

		// 构造 PmrString Key
		PmrString key(key_str, c_last_index_.get_allocator());
		auto it = c_last_index_.find(key);
		if (it == c_last_index_.end()) {
			// 插入新条目：Key 和 Value (Vector) 都使用相同的 resource
			it = c_last_index_.emplace(
				std::move(key),
				PmrVectorU32(c_last_index_.get_allocator())
			).first;
		}
		it->second.push_back(c_id);
	}

	// --- 新增：索引查找函数 ---
	uint32_t GetCustomerIdByLastName(int w_id, int d_id, const char *c_last) const {
		std::string key_str = MakeCustomerLastNameKey(w_id, d_id, c_last);
		// 构造一个临时的 PmrString 用于查找 (不分配内存池内存，只用作比较，如果 SSO 够长)
		// 或者直接用 string 查找 (如果编译器支持异构查找)
		// 为了兼容性，我们构造 PmrString，虽然这可能涉及一次内存分配
		PmrString key(key_str, c_last_index_.get_allocator());

		auto it = c_last_index_.find(key);
		if (it != c_last_index_.end()) {
			const auto &ids = it->second;
			if (ids.empty()) return 0;
			// TPC-C 规则：取中间位置的 ID
			size_t mid = (ids.size() + 1) / 2 - 1;
			return ids[mid];
		}
		return 1; // Default 1
	}

	void init_schema() override {
		tbl_warehouse_ = create_table<WAREHOUSE_Table, HeaderPolicy, Table_CHM>("warehouse");
		tbl_district_ = create_table<DISTRICT_Table, HeaderPolicy, Table_CHM>("district");
		tbl_customer_ = create_table<CUSTOMER_Table, HeaderPolicy, Table_CHM>("customer");
		tbl_history_ = create_table<HISTORY_Table, HeaderPolicy, Table_CHM>("history");
		tbl_new_order_ = create_table<NEWORDER_Table, HeaderPolicy, Table_CHM>("neworder");
		tbl_orders_ = create_table<ORDER_Table, HeaderPolicy, Table_CHM>("order");
		tbl_order_line_ = create_table<ORDERLINE_Table, HeaderPolicy, Table_CHM>("orderline");
		tbl_item_ = create_table<ITEM_Table, HeaderPolicy, Table_CHM>("item");
		tbl_stock_ = create_table<STOCK_Table, HeaderPolicy, Table_CHM>("stock");
	}

	// 辅助函数：批量有序插入
	// 这对于 GPU 索引至关重要。我们先在 CPU 端排序，然后批量插入。
	// Table_CHM 的 import_upsert_batch 会按顺序将数据放入 concurrent_vector
	template<typename T, typename KeyFunc>
	void BulkLoad(Table_CHM<T, HeaderPolicy> *table, std::vector<T> &data, KeyFunc key_func) {
		// 1. 按 Key 排序
		std::sort(data.begin(), data.end(), [&](const T &a, const T &b) {
			return key_func(a) < key_func(b);
		});

		// 2. 批量插入
		table->import_upsert_batch(data, key_func);
	}

	void PrepareGpuResources() override {
		// TODO: 在这里分配 GPU 内存 (cudaMalloc)
		// 并将 tbl_item_, tbl_warehouse_ 等只读或读多写少的数据拷贝到 GPU
		// 由于我们在 BulkLoad 中保证了物理连续性，可以直接拷贝 rows_ vector 中的指针指向的内容
		// 或者更高级地，使用 Unified Memory
		auto start = std::chrono::high_resolution_clock::now();
		init_gpu_db(config_, gpu_db_handle_);
		auto export_warehouse =
				tbl_warehouse_->export_all();
		import_tpcc_db(config_, export_warehouse.data(), TPCC_SCHEMA::WAREHOUSE, gpu_db_handle_);
		auto export_district =
				tbl_district_->export_all();
		import_tpcc_db(config_, export_district.data(), TPCC_SCHEMA::DISTRICT, gpu_db_handle_);
		auto export_customer =
				tbl_customer_->export_all();
		import_tpcc_db(config_, export_customer.data(), TPCC_SCHEMA::CUSTOMER, gpu_db_handle_);
		auto export_stock =
				tbl_stock_->export_all();
		import_tpcc_db(config_, export_stock.data(), TPCC_SCHEMA::STOCK, gpu_db_handle_);
		auto export_item =
				tbl_item_->export_all();
		import_tpcc_db(config_, export_item.data(), TPCC_SCHEMA::ITEM, gpu_db_handle_);
		init_clast_index(config_, gpu_db_handle_);
		auto stop = std::chrono::high_resolution_clock::now();
		auto dur = std::chrono::duration_cast<std::chrono::milliseconds>(stop - start).count();
		std::cout << "[TPCC Database] PrepareGpuResources time: " << dur << " ms" << std::endl;
	}

	void FreeGpuResources() override {
		// TODO: cudaFree
		clear_gpu_db(config_, gpu_db_handle_);
	}
};

#endif //TPCC_DATABASE_H

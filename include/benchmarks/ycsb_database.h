#pragma once

#ifndef YCSB_DATABASE_H
#define YCSB_DATABASE_H

#include "database.h"
#include "ycsb_schema.h"
#include <vector>
#include <algorithm>
#include <iostream>

#include "gpu_interface.cuh"

template<typename HeaderPolicy>
class YCSBDatabase : public Database {
public:
	YCSBDatabase(const WorkloadConfig &config)
		: Database(config) {
	}

	Table_CHM<YCSB_Table, HeaderPolicy> *tbl_ycsb_{nullptr};

	void *gpu_db_handle_{nullptr};

	void *get_gpu_db_handle() override { return gpu_db_handle_; }

	void init_schema() override {
		tbl_ycsb_ = create_table<YCSB_Table, HeaderPolicy, Table_CHM>("ycsb");
	}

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
		// 并将 tbl_item_, tbl_warehouse_ 等只读或读多写少的数据拷贝到 GPU
		// 由于我们在 BulkLoad 中保证了物理连续性，可以直接拷贝 rows_ vector 中的指针指向的内容
		// 或者更高级地，使用 Unified Memory
		auto start = std::chrono::high_resolution_clock::now();
		init_gpu_db(config_, gpu_db_handle_);
		auto export_ycsb =
				tbl_ycsb_->export_all();
		import_db(config_, export_ycsb.data(), YCSB_SCHEMA::YCSB, gpu_db_handle_);
		auto stop = std::chrono::high_resolution_clock::now();
		auto dur = std::chrono::duration_cast<std::chrono::milliseconds>(stop - start).count();
		std::cout << "[YCSB Database] PrepareGpuResources time: " << dur << " ms" << std::endl;
	}

	void FreeGpuResources() override {
		// TODO: cudaFree
		clear_gpu_db(config_, gpu_db_handle_);
	}
};

#endif //YCSB_DATABASE_H

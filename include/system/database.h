#pragma once

#ifndef DATABASE_H
#define DATABASE_H

#include <string>
#include <memory>
#include <stdexcept>
#include <memory_resource>

#include <tbb/concurrent_hash_map.h>

#include "table.h"
#include "table_chm.h"
#include "ITable.h"
#include "memory_pool.h"
#include "workload_config.h"

class Database {
public:
	// Define types for TBB map with PMR allocator
	using TableName = std::string;
	using TablePtr = std::unique_ptr<ITable>;
	using PmrAllocator = std::pmr::polymorphic_allocator<std::pair<const TableName, TablePtr> >;
	using TableMap = tbb::concurrent_hash_map<TableName, TablePtr, tbb::tbb_hash_compare<TableName>, PmrAllocator>;

	Database(WorkloadConfig config)
		: tables_(PmrAllocator(GlobalMemoryPool::GetInstance().get_resource())),
		  config_(config) {
	}

	virtual ~Database() = default;

	Database(const Database &) = delete;

	Database &operator=(const Database &) = delete;

	Database(Database &&) = delete;

	Database &operator=(Database &&) = delete;

	virtual void init_schema() = 0;

	virtual void *get_gpu_db_handle() =0;

	/// @brief 为 GPU 执行准备资源 (如分配显存、拷贝只读表到 GPU)
	virtual void PrepareGpuResources() {
	}

	/// @brief 释放 GPU 资源
	virtual void FreeGpuResources() {
	}

	template<typename Schema, typename Header, template<typename, typename> class TableType = Table>
	TableType<Schema, Header> *create_table(const std::string &name) {
		TableMap::accessor accessor;
		// Insert a new empty unique_ptr. If the key already exists, this will fail.
		if (tables_.insert(accessor, name)) {
			auto new_table = std::make_unique<TableType<Schema, Header> >();
			auto *table_ptr = new_table.get();
			// Move the new table into the map.
			accessor->second = std::move(new_table);
			return table_ptr;
		}
		// If table with that name already exists, return nullptr or throw.
		// Returning nullptr is often safer in concurrent environments.
		return nullptr;
	}

	template<typename Schema, typename Header, template<typename, typename> class TableType = Table>
	TableType<Schema, Header> *get_table(const std::string &name) {
		TableMap::const_accessor accessor;
		if (tables_.find(accessor, name)) {
			ITable *table_base = accessor->second.get();
			auto *table = dynamic_cast<TableType<Schema, Header> *>(table_base);
			if (!table) {
				throw std::runtime_error("Table type mismatch for: " + name);
			}
			return table;
		}
		throw std::runtime_error("Table not found: " + name);
	}

	// [新增] 虚函数：获取数据库统计信息（如总行数，内存占用），用于验证
	virtual void print_stats() const {
	}

protected:
	WorkloadConfig config_;
	TableMap tables_;
};

#endif //DATABASE_H

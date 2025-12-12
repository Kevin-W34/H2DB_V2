#pragma once

#ifndef TABLE_H
#define TABLE_H

#include <vector>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <unordered_map>
#include <memory_resource>

#include "ITable.h"
#include "row.h"
#include "memory_pool.h"

template<typename SchemaType, typename HeaderPolicy>
class Table : public ITable {
public:
	using HandleType = RowHandle<HeaderPolicy>;
	using IndexType = std::pmr::unordered_map<uint64_t, void *>;
	using PmrVector = std::pmr::vector<void *>;


	explicit Table()
		: row_body_size_(sizeof(SchemaType)),
		  header_size_(sizeof(HeaderPolicy)),
		  total_row_size_(align_up(header_size_) + row_body_size_),
		  index_(GlobalMemoryPool::GetInstance().get_resource()),
		  rows_(GlobalMemoryPool::GetInstance().get_resource()) {
		static_assert(sizeof(HeaderPolicy) % 8 == 0, "Header size should be 8-byte aligned at least");
	}

	Table(const Table &) = delete;

	Table &operator=(const Table &) = delete;

	~Table() { clear_internal(); }

	bool insert(uint64_t key, const SchemaType &data) { {
			std::shared_lock lock(index_mutex_);
			auto it = index_.find(key);
			if (it != index_.end()) {
				HandleType handle(it->second);
				if (!handle.header()->is_deleted()) {
					return false;
				}
			}
		}

		std::unique_lock lock(index_mutex_);
		auto it = index_.find(key);

		if (it != index_.end()) {
			HandleType handle(it->second);
			if (!handle.header()->is_deleted()) {
				return false;
			}
			handle.header()->reset();
			std::memcpy(handle.template body<SchemaType>(), &data, sizeof(SchemaType));
			return true;
		}

		void *raw_mem = GlobalMemoryPool::GetInstance().allocate(total_row_size_, 16);
		auto *header = new(raw_mem) HeaderPolicy();
		header->reset();
		char *body_ptr = static_cast<char *>(raw_mem) + align_up(header_size_);
		std::memcpy(body_ptr, &data, sizeof(SchemaType));
		index_[key] = raw_mem;
		rows_.push_back(raw_mem);
		return true;
	}

	// [新增] 预留插入位置
	// 如果 Key 不存在：分配内存，初始化 Header 为"已删除"状态 (Tombstone=true)，返回 Handle
	// 如果 Key 已存在：直接返回 Handle (可能是已删除的行，也可能是活跃行)
	HandleType insert_handle(uint64_t key) {
		// 1. 尝试以共享锁查找 (Fast Path)
		// 如果 Key 已经存在，我们可以直接返回 Handle，不需要升级锁
		{
			std::shared_lock lock(index_mutex_);
			auto it = index_.find(key);
			if (it != index_.end()) {
				return HandleType(it->second);
			}
		}
		// 2. 获取独占锁 (Slow Path)
		// Key 不存在，需要插入新行，必须加写锁
		std::unique_lock lock(index_mutex_);

		// Double-check: 在获取写锁的过程中，可能别的线程已经插入了
		auto it = index_.find(key);
		if (it != index_.end()) {
			return HandleType(it->second);
		}
		// 3. 分配新内存
		void *raw_mem = GlobalMemoryPool::GetInstance().allocate(total_row_size_, 16);

		// 4. 初始化 Header
		auto *header = new(raw_mem) HeaderPolicy();
		header->reset();
		// 关键点：新分配的行初始状态设为 Deleted (Tombstone=true)
		// 这样在事务提交前，其他事务通过 get_row 看到的是 nullptr (不可见)
		header->mark_deleted();
		// 5. 插入索引和行列表
		index_[key] = raw_mem;
		rows_.push_back(raw_mem);
		return HandleType(raw_mem);
	}

	HandleType get_row(uint64_t key) {
		std::shared_lock lock(index_mutex_);
		auto it = index_.find(key);
		if (it == index_.end()) return HandleType(nullptr);

		HandleType handle(it->second);
		if (handle.header()->is_deleted()) return HandleType(nullptr);

		return handle;
	}

	bool update(uint64_t key, const SchemaType &new_data) {
		std::shared_lock lock(index_mutex_);
		auto it = index_.find(key);
		if (it == index_.end()) return false;
		HandleType handle(it->second);

		if (handle.header()->is_deleted()) {
			return false;
		}
		std::memcpy(handle.template body<SchemaType>(), &new_data, sizeof(SchemaType));
		return true;
	}

	bool remove(uint64_t key) {
		std::shared_lock lock(index_mutex_);
		auto it = index_.find(key);
		if (it == index_.end()) return false;
		HandleType handle(it->second);

		if (handle.header()->is_deleted()) {
			return false;
		}
		handle.header()->mark_deleted();
		return true;
	}

	template<typename KeyExtractor>
	void import_upsert_batch(const std::vector<SchemaType> &data, KeyExtractor key_extractor) {
		std::unique_lock lock(index_mutex_);
		size_t body_offset = align_up(header_size_);

		for (const auto &item: data) {
			uint64_t key = key_extractor(item);
			auto it = index_.find(key);
			if (it != index_.end()) {
				void *raw_mem = it->second;
				auto *header = static_cast<HeaderPolicy *>(raw_mem);
				header->reset();
				char *body_ptr = static_cast<char *>(raw_mem) + body_offset;
				std::memcpy(body_ptr, &item, sizeof(SchemaType));
			} else {
				void *raw_mem = GlobalMemoryPool::GetInstance().allocate(total_row_size_, 16);
				auto *header = new(raw_mem) HeaderPolicy();
				header->reset();
				char *body_ptr = static_cast<char *>(raw_mem) + body_offset;
				std::memcpy(body_ptr, &item, sizeof(SchemaType));
				index_[key] = raw_mem;
				rows_.push_back(raw_mem);
			}
		}
	}

	std::vector<SchemaType> export_all() const {
		std::shared_lock lock(index_mutex_);
		std::vector<SchemaType> result;
		result.reserve(rows_.size());
		for (void *raw_ptr: rows_) {
			HandleType handle(raw_ptr);
			if (!handle.header()->is_deleted()) {
				result.push_back(*handle.template body<SchemaType>());
			}
		}
		return result;
	}

	template<typename Predicate>
	std::vector<SchemaType> export_snapshot(Predicate &&predicate) const {
		std::shared_lock lock(index_mutex_);
		std::vector<SchemaType> result;
		result.reserve(rows_.size());
		for (void *raw_ptr: rows_) {
			HandleType handle(raw_ptr);
			if (predicate(handle.header(), handle.template body<SchemaType>())) {
				result.push_back(*handle.template body<SchemaType>());
			}
		}
		return result;
	}

	void clear() {
		std::unique_lock lock(index_mutex_);
		clear_internal();
	}

private:
	const size_t row_body_size_;
	const size_t header_size_;
	const size_t total_row_size_;

	IndexType index_;
	PmrVector rows_;
	mutable std::shared_mutex index_mutex_;

	static constexpr size_t align_up(size_t size, size_t alignment = 16) {
		return (size + alignment - 1) & ~(alignment - 1);
	}

	void clear_internal() {
		for (void *ptr: rows_) {
			static_cast<HeaderPolicy *>(ptr)->~HeaderPolicy();
			GlobalMemoryPool::GetInstance().deallocate(ptr, total_row_size_, 16);
		}
		rows_.clear();
		index_.clear();
	}
};

#endif //TABLE_H

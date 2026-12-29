#pragma once

#ifndef TABLE_CHM_H
#define TABLE_CHM_H

#include <tbb/concurrent_hash_map.h>
#include <tbb/concurrent_vector.h>
#include <memory_resource>
#include <stdexcept>

#include "ITable.h"
#include "row.h"
#include "memory_pool.h"

template<typename SchemaType, typename HeaderPolicy>
class Table_CHM : public ITable {
public:
	using HandleType = RowHandle<HeaderPolicy>;
	using KeyType = uint64_t;
	using ValueType = void *;

	// Define PMR allocators for TBB containers
	using PmrAllocatorMap = std::pmr::polymorphic_allocator<std::pair<const KeyType, ValueType> >;
	using PmrAllocatorVec = std::pmr::polymorphic_allocator<void *>;

	using IndexMap = tbb::concurrent_hash_map<
		KeyType,
		ValueType,
		tbb::tbb_hash_compare<KeyType>,
		PmrAllocatorMap
	>;

	using RowVector = tbb::concurrent_vector<void *, PmrAllocatorVec>;

	explicit Table_CHM()
		: row_body_size_(sizeof(SchemaType)),
		  header_size_(sizeof(HeaderPolicy)),
		  total_row_size_(align_up(header_size_) + row_body_size_),
		  // Construct TBB containers with PMR resources from the global pool
		  index_(PmrAllocatorMap(GlobalMemoryPool::GetInstance().get_resource())),
		  rows_(PmrAllocatorVec(GlobalMemoryPool::GetInstance().get_resource())) {
		static_assert(sizeof(HeaderPolicy) % 8 == 0, "Header alignment error");
	}

	~Table_CHM() { clear_internal(); }

	bool insert(uint64_t key, const SchemaType &data) {
		IndexMap::accessor accessor;
		if (index_.insert(accessor, key)) {
			void *raw_mem = GlobalMemoryPool::GetInstance().allocate(total_row_size_, 16);
			auto *header = new(raw_mem) HeaderPolicy();
			header->reset();

			char *body_ptr = static_cast<char *>(raw_mem) + align_up(header_size_);
			std::memcpy(body_ptr, &data, sizeof(SchemaType));
			accessor->second = raw_mem;

			// concurrent_vector is thread-safe for push_back
			rows_.push_back(raw_mem);
			return true;
		} else {
			void *raw_mem = accessor->second;
			HandleType handle(raw_mem);
			if (handle.header()->is_deleted()) {
				handle.header()->reset();
				std::memcpy(handle.template body<SchemaType>(), &data, sizeof(SchemaType));
				return true;
			}
			return false;
		}
	}

	// [新增] 预留插入位置
	// 如果 Key 不存在：分配内存，初始化 Header 为"已删除"状态 (Tombstone=true)，返回 Handle
	// 如果 Key 已存在：直接返回 Handle (可能是已删除的行，也可能是活跃行)
	HandleType insert_handle(uint64_t key) {
		IndexMap::accessor accessor;
		if (index_.insert(accessor, key)) {
			// 1. 新 Key：分配内存
			void *raw_mem = GlobalMemoryPool::GetInstance().allocate(total_row_size_, 16);
			auto *header = new(raw_mem) HeaderPolicy();

			// 关键点：新分配的行初始状态设为 Deleted，对其他事务不可见
			header->reset();
			header->mark_deleted();
			accessor->second = raw_mem;
			rows_.push_back(raw_mem);
			return HandleType(raw_mem);
		} else {
			// 2. Key 已存在
			return HandleType(accessor->second);
		}
	}

	HandleType get_row(uint64_t key) {
		IndexMap::const_accessor accessor;
		if (index_.find(accessor, key)) {
			void *raw_mem = accessor->second;
			HandleType handle(raw_mem);
			if (!handle.header()->is_deleted()) {
				return handle;
			}
		}
		return HandleType(nullptr);
	}

	// Call once after bulk loading a fixed table, before launching workers.
	// Verify the physical order so the hot path can reuse rows_ without hashing.
	void prepare_dense_lookup(KeyType first_key) {
		const auto count = rows_.size();
		if (index_.size() != count) throw std::logic_error("Duplicate or missing bulk-loaded rows");
		for (const auto &entry : index_) {
			const auto offset = entry.first - first_key;
			if (offset >= count || rows_[offset] != entry.second) {
				throw std::logic_error("Dense lookup requires consecutive keys loaded in order");
			}
		}
		dense_first_key_ = first_key;
		dense_count_ = count;
	}

	HandleType get_dense_row(KeyType key) const {
		const auto offset = key - dense_first_key_;
		if (offset >= dense_count_) throw std::out_of_range("Unknown dense row key");
		HandleType handle(rows_[offset]);
		if (handle.header()->is_deleted()) throw std::logic_error("Deleted row in fixed table");
		return handle;
	}

	bool update(uint64_t key, const SchemaType &new_data) {
		// 1. 使用 const_accessor 获取读锁
		// 虽然我们要修改行数据(Row Data)，但对于 Hash Map 本身来说，我们只是"读取"它存储的指针。
		// 因此不需要使用 accessor (写锁)，const_accessor 足以保证并发查找的安全性，且并发度更高。
		IndexMap::const_accessor accessor;

		// 2. 在 Map 中查找 Key
		if (index_.find(accessor, key)) {
			// accessor->second 获取 Value (即 void* raw_mem)
			HandleType handle(accessor->second);
			// 3. 检查逻辑删除状态
			// 如果 Header 显示已删除，则不允许更新，返回 false
			if (handle.header()->is_deleted()) {
				return false;
			}
			// 4. 执行数据更新
			// 直接覆盖内存区域。注意：这里假设 SchemaType 是 POD 类型或可 memcpy 的。
			std::memcpy(handle.template body<SchemaType>(), &new_data, sizeof(SchemaType));
			return true;
		}

		// Key 不存在
		return false;
	}

	bool remove(uint64_t key) {
		IndexMap::const_accessor accessor;
		if (index_.find(accessor, key)) {
			HandleType handle(accessor->second);
			if (!handle.header()->is_deleted()) {
				handle.header()->mark_deleted();
				return true;
			}
		}
		return false;
	}

	template<typename KeyExtractor>
	void import_upsert_batch(const std::vector<SchemaType> &data, KeyExtractor key_extractor) {
		// Use concurrent_vector's grow_by for potentially faster bulk insertion
		size_t num_new = 0;
		auto it = rows_.grow_by(data.size()); // Pre-allocate space

		size_t body_offset = align_up(header_size_);
		for (const auto &item: data) {
			uint64_t key = key_extractor(item);
			IndexMap::accessor accessor;
			if (index_.insert(accessor, key)) {
				void *raw_mem = GlobalMemoryPool::GetInstance().allocate(total_row_size_, 16);
				auto *header = new(raw_mem) HeaderPolicy();
				header->reset();
				char *body_ptr = static_cast<char *>(raw_mem) + body_offset;
				std::memcpy(body_ptr, &item, sizeof(SchemaType));
				accessor->second = raw_mem;
				*it++ = raw_mem;
				num_new++;
			} else {
				void *raw_mem = accessor->second;
				auto *header = static_cast<HeaderPolicy *>(raw_mem);
				header->reset();
				char *body_ptr = static_cast<char *>(raw_mem) + body_offset;
				std::memcpy(body_ptr, &item, sizeof(SchemaType));
			}
		}
		// Adjust vector size if not all elements were new
		if (num_new < data.size()) {
			rows_.grow_to_at_least(rows_.size() - (data.size() - num_new));
		}
	}

	std::vector<SchemaType> export_all() const {
		std::vector<SchemaType> result;
		result.reserve(rows_.size());

		// concurrent_vector is safe to iterate while other threads append
		for (void *raw_ptr: rows_) {
			HandleType handle(raw_ptr);
			if (handle.header() && !handle.header()->is_deleted()) {
				result.push_back(*handle.template body<SchemaType>());
			}
		}
		return result;
	}

	template<typename Predicate>
	std::vector<SchemaType> export_snapshot(Predicate &&predicate) const {
		std::vector<SchemaType> result;
		result.reserve(rows_.size());
		for (void *raw_ptr: rows_) {
			HandleType handle(raw_ptr);
			if (handle.header() && predicate(handle.header(), handle.template body<SchemaType>())) {
				result.push_back(*handle.template body<SchemaType>());
			}
		}
		return result;
	}

	void clear() {
		clear_internal();
	}

private:
	const size_t row_body_size_;
	const size_t header_size_;
	const size_t total_row_size_;
	IndexMap index_;
	RowVector rows_;
	KeyType dense_first_key_{0};
	size_t dense_count_{0};

	static constexpr size_t align_up(size_t size, size_t alignment = 16) {
		return (size + alignment - 1) & ~(alignment - 1);
	}

	void clear_internal() {
		dense_count_ = 0;
		// Deallocate all row memory
		// Iteration on concurrent_vector is safe
		for (void *ptr: rows_) {
			if (ptr) {
				static_cast<HeaderPolicy *>(ptr)->~HeaderPolicy();
				GlobalMemoryPool::GetInstance().deallocate(ptr, total_row_size_, 16);
			}
		}
		rows_.clear();
		index_.clear();
	}
};

#endif //TABLE_CHM_H

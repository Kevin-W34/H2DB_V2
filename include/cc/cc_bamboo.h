#pragma once

#ifndef CC_BAMBOO_H
#define CC_BAMBOO_H

#include <vector>
#include <algorithm>
#include <condition_variable>
#include <set>

#include "../../data/cc_config.h"
#include "cc_headers.h"
#include "cc_manager.h"
#include "row.h" // 包含 RowHandle

class CC_BAMBOO : public CCManager {
public:
	CC_BAMBOO();

	// 事务接口
	void begin() override;

	bool commit() override;

	void abort() override;

	// Bamboo 特有接口：提前释放锁
	// Worker 在完成对某个 Tuple 的所有操作后调用此函数
	template<typename HeaderPolicy>
	void retire_row(RowHandle<HeaderPolicy> handle) {
		retire_impl(handle.header());
	}

	// 标准数据访问接口
	RC read_impl(void *header_ptr, void *data_ptr, size_t data_size, void *out_buffer) override;

	RC update_impl(void *header_ptr, void *data_ptr, size_t data_size, const void *in_buffer) override;

	RC insert_impl(void *header_ptr, void *data_ptr, size_t data_size, const void *in_buffer) override;

	RC delete_impl(void *header_ptr) override;

private:
	void retire_impl(void *header_ptr);

	// 锁状态位掩码
	static constexpr uint64_t WRITER_BIT = 1ULL << 63;
	static constexpr uint64_t RETIRED_BIT = 1ULL << 62;
	static constexpr uint64_t TXN_ID_MASK = ~(WRITER_BIT | RETIRED_BIT);

	enum class LockType { READ, WRITE };

	struct AccessElement {
		BambooHeader *header;
		LockType type;
		bool is_retired; // 本地记录是否已经 retire
	};

	struct WriteElement {
		BambooHeader *header;
		void *new_data_ptr;
		void *db_data_ptr;
		size_t data_size;
		bool is_insert;
		bool is_delete;
	};

	// 内存池容器
	std::pmr::vector<AccessElement> access_set_;
	std::pmr::vector<WriteElement> write_set_;

	// 提交依赖集合：记录我读取了哪些未提交事务的脏数据
	// 必须等待这些 txn_id 提交后，我才能提交
	std::pmr::set<uint64_t> commit_dependencies_;

	// 辅助函数
	bool try_lock_read(BambooHeader *header);

	bool try_lock_write(BambooHeader *header);

	void release_all_locks();

	// 检查 AccessSet
	AccessElement *find_lock(BambooHeader *header);

	// 检查 WriteSet
	WriteElement *find_write(BambooHeader *header);
};

class BambooHelper {
public:
	static BambooHelper &GetInstance() {
		static BambooHelper instance;
		return instance;
	}

	bool is_transaction_committed(uint64_t txn_id) { return true; }

	bool is_transaction_aborted(uint64_t txn_id) { return false; }
};

#endif //CC_BAMBOO_H

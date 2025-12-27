#pragma once

#ifndef CC_BAMBOO_H
#define CC_BAMBOO_H

#include <vector>
#include <algorithm>
#include <condition_variable>
#include <set>
#include <oneapi/tbb/concurrent_hash_map.h>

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

	// // Bamboo 特有接口：提前释放锁
	// // Worker 在完成对某个 Tuple 的所有操作后调用此函数
	// template<typename HeaderPolicy>
	// void retire_row(RowHandle<HeaderPolicy> handle) {
	// 	retire_impl(handle.header());
	// }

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

// ----------------------------------------------------------
// Bamboo Helper: 全局事务状态管理器
// ----------------------------------------------------------
class BambooHelper {
public:
	enum class TxnStatus {
		RUNNING,
		COMMITTED,
		ABORTED
	};

	uint64_t get_txn_id() {
		return txn_id_.fetch_add(1, std::memory_order_release);
	}

	static BambooHelper &GetInstance() {
		static BambooHelper instance;
		return instance;
	}

	// 注册新事务 (Running)
	void register_txn(uint64_t txn_id) {
		StatusMap::accessor accessor;
		// 插入或更新
		if (status_map_.insert(accessor, txn_id)) {
			accessor->second = TxnStatus::RUNNING;
		} else {
			// 如果 ID 被复用（极少见），重置状态
			accessor->second = TxnStatus::RUNNING;
		}
	}

	// 设置事务为已提交
	void set_commit_status(uint64_t txn_id) {
		StatusMap::accessor accessor;
		if (status_map_.find(accessor, txn_id)) {
			accessor->second = TxnStatus::COMMITTED;
		}
	}

	// 设置事务为已中止
	void set_abort_status(uint64_t txn_id) {
		StatusMap::accessor accessor;
		if (status_map_.find(accessor, txn_id)) {
			accessor->second = TxnStatus::ABORTED;
		}
	}

	// 查询是否提交
	bool is_transaction_committed(uint64_t txn_id) {
		StatusMap::const_accessor accessor;
		if (status_map_.find(accessor, txn_id)) {
			return accessor->second == TxnStatus::COMMITTED;
		}
		// 如果未找到，通常意味着事务未开始或已被清理（视 GC 策略而定）
		// 在当前上下文中，如果依赖一个不存在的事务，可能意味着它已经非常老了，但在 benchmark 中应假设它还在运行或已结束
		return false;
	}

	// 查询是否中止
	bool is_transaction_aborted(uint64_t txn_id) {
		StatusMap::const_accessor accessor;
		if (status_map_.find(accessor, txn_id)) {
			return accessor->second == TxnStatus::ABORTED;
		}
		return false;
	}

	// 可选：提供清理接口（简单实现通常省略 GC）
	// void gc(uint64_t min_active_txn_id) { ... }

private:
	using StatusMap = tbb::concurrent_hash_map<uint64_t, TxnStatus>;
	StatusMap status_map_;
	std::atomic<uint64_t> txn_id_{0};
};

#endif //CC_BAMBOO_H

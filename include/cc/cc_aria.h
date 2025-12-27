#pragma once

#ifndef CC_ARIA_H
#define CC_ARIA_H


#include <vector>
#include <algorithm>
#include <condition_variable>
#include <oneapi/tbb/concurrent_hash_map.h>

#include "../../data/cc_config.h"
#include "cc_headers.h"
#include "cc_manager.h"
#include "row.h" // 包含 RowHandle

class CC_ARIA : public CCManager {
public:
	CC_ARIA(uint32_t thread_id, uint32_t thread_num, uint32_t batch_size);

	~CC_ARIA() override = default;

	bool should_reset_memory() override {
		// 只有当当前 batch 为空（说明刚刚处理完 ProcessBatch 并清空了队列）时，才允许重置内存
		return batch_txns_.empty();
	}

	// --- 标准 CCManager 接口 ---

	// 开始一个新事务 (在 Batch 中的第 k 个)
	void begin() override;

	// 结束当前事务 (仅本地标记，不触发全局同步)
	bool commit() override;

	// 放弃当前事务
	void abort() override {
		// 如果业务逻辑主动 abort，我们标记并移除上下文，或者清空当前集的写操作
		// 简单起见，从 batch_txns_ 中 pop
		batch_txns_.pop_back();
		// 重置指针
		curr_read_set_ptr_ = nullptr;
		curr_write_set_ptr_ = nullptr;
	}

	RC read_impl(void *header_ptr, void *data_ptr, size_t data_size, void *out_buffer) override;

	RC update_impl(void *header_ptr, void *data_ptr, size_t data_size, const void *in_buffer) override;

	RC insert_impl(void *header_ptr, void *data_ptr, size_t data_size, const void *in_buffer) override;

	RC delete_impl(void *header_ptr) override;

	// --- 新增: 批处理接口 ---

	// 执行 Aria 的 Commit Phase (Barrier -> Reserve -> Validate -> Write)
	// 返回: 这一轮 Batch 中 committed 的事务数量
	uint32_t ProcessBatch();

	// 获取某个事务是否提交 (供 Worker 统计或重试使用)
	bool IsTxnCommitted(uint32_t batch_index) const {
		if (batch_index < batch_txns_.size()) {
			return batch_txns_[batch_index].committed;
		}
		return false;
	}

	// --- 内部结构 ---

	struct WriteElement {
		void *header;
		void *db_data_ptr;
		void *new_data_ptr;
		size_t data_size;
		bool is_delete;
	};

	struct AriaTransaction {
		uint64_t global_tid; // 唯一排序 ID
		bool committed = false;
		std::pmr::vector<void *> read_set;
		std::pmr::vector<WriteElement> write_set;

		AriaTransaction(std::pmr::memory_resource *res)
			: read_set(res), write_set(res) {
		}
	};

private:
	uint32_t thread_id_;
	uint32_t thread_num_;
	uint32_t batch_size_;

	// Batch 状态
	std::pmr::vector<AriaTransaction> batch_txns_;
	uint32_t current_txn_idx_ = 0;

	// 指向当前正在执行的事务的读写集的指针 (为了兼容 read_impl 接口)
	std::pmr::vector<void *> *curr_read_set_ptr_ = nullptr;
	std::pmr::vector<WriteElement> *curr_write_set_ptr_ = nullptr;
};

// =========================================================
// AriaHelper (单例/协调器)
// =========================================================

// class AriaHelper {
// public:
// 	enum TableType { READ_TABLE, WRITE_TABLE };
//
// 	static AriaHelper &GetInstance() {
// 		static AriaHelper instance;
// 		return instance;
// 	}
//
// 	AriaHelper() {
// 		auto resource = GlobalMemoryPool::GetInstance().get_resource();
// 		reservation_table_ = std::pmr::unordered_map<void *, uint64_t>(resource);
// 		read_reservation_table_ = std::pmr::unordered_map<void *, uint64_t>(resource);
// 		registry_ = std::pmr::vector<CC_ARIA *>(resource);
// 	}
//
// 	void Register(uint32_t thread_id, CC_ARIA *cc) {
// 		std::lock_guard lock(mtx_);
// 		if (registry_.size() <= thread_id) {
// 			registry_.resize(thread_id + 1);
// 		}
// 		registry_[thread_id] = cc;
// 	}
//
// 	const std::pmr::vector<CC_ARIA *> &GetRegistry() const { return registry_; }
//
// 	void GlobalBarrier(uint32_t thread_num) {
// 		std::unique_lock lock(mtx_);
// 		arrived_count_++;
// 		if (arrived_count_ == thread_num) {
// 			arrived_count_ = 0;
// 			epoch_++;
// 			cv_.notify_all();
// 		} else {
// 			// uint64_t current_epoch = epoch_;
// 			// cv_.wait(lock, [&] { return epoch_ != current_epoch; });
//
// 			uint64_t current_epoch = epoch_;
// 			cv_.wait_for(lock, std::chrono::seconds(1), [&] { return epoch_ != current_epoch; });
// 		}
// 	}
//
// 	// --- Reservation Logic ---
//
// 	void ReserveWrite(void *key, uint64_t global_tid) {
// 		std::lock_guard lock(table_mtx_);
// 		// 查找该 Key 是否已被预留
// 		auto it = reservation_table_.find(key);
// 		if (it == reservation_table_.end()) {
// 			// 首次预留，直接插入
// 			reservation_table_.emplace(key, global_tid);
// 		} else {
// 			// 冲突预留，仅保留最小的 TID
// 			if (global_tid < it->second) {
// 				it->second = global_tid;
// 			}
// 		}
// 	}
//
// 	void ReserveRead(void *key, uint64_t global_tid) {
// 		std::lock_guard lock(table_mtx_);
// 		auto it = read_reservation_table_.find(key);
// 		if (it == read_reservation_table_.end()) {
// 			read_reservation_table_.emplace(key, global_tid);
// 		} else {
// 			if (global_tid < it->second) {
// 				it->second = global_tid;
// 			}
// 		}
// 	}
//
// 	// 通用依赖检查: 检查指定 Table 中是否存在 key 的记录，且记录的 min_TID < my_global_tid
// 	bool HasDependency(void *key, uint64_t my_global_tid, TableType type) {
// 		auto &table = type == READ_TABLE ? read_reservation_table_ : reservation_table_;
// 		// 注意: 这里没有加锁，依赖于 Barrier 保证 Phase 2 时表不再变动
//
// 		auto it = table.find(key);
// 		if (it != table.end()) {
// 			// 如果记录的最小 TID 小于我的 TID，说明有一个更早的事务操作了该 Key，构成冲突
// 			if (it->second < my_global_tid) {
// 				return true;
// 			}
// 		}
// 		return false;
// 	}
//
// 	// 清理表 (由 Master 线程调用)
// 	void ClearReservation() {
// 		std::lock_guard lock(table_mtx_);
// 		reservation_table_.clear();
// 		read_reservation_table_.clear(); // 新增清理
// 	}
//
// private:
// 	std::pmr::vector<CC_ARIA *> registry_;
//
// 	std::mutex mtx_;
// 	std::condition_variable cv_;
// 	uint32_t arrived_count_{0};
// 	uint64_t epoch_{0};
//
// 	// Reservation Table: Key -> List of Global TIDs (writer)
// 	std::pmr::unordered_map<void *, uint64_t> reservation_table_;
// 	std::pmr::unordered_map<void *, uint64_t> read_reservation_table_; // 新增
// 	std::mutex table_mtx_;
// };

class AriaHelper {
public:
	enum TableType { READ_TABLE, WRITE_TABLE };

    // 定义 TBB Map 类型
    // Key: void* (Record Address), Value: uint64_t (TID)
    using ReservationMap = tbb::concurrent_hash_map<void *, uint64_t>;

	static AriaHelper &GetInstance() {
		static AriaHelper instance;
		return instance;
	}

	AriaHelper() {
		auto resource = GlobalMemoryPool::GetInstance().get_resource();
        // Registry 依然使用 PMR vector
		registry_ = std::pmr::vector<CC_ARIA *>(resource);

        // TBB map 使用默认的 tbb_allocator，通常比 pmr 更适合并发动态扩容
        // 构造函数不需要传递 resource
	}

	void Register(uint32_t thread_id, CC_ARIA *cc) {
		std::lock_guard lock(mtx_);
		if (registry_.size() <= thread_id) {
			registry_.resize(thread_id + 1);
		}
		registry_[thread_id] = cc;
	}

	const std::pmr::vector<CC_ARIA *> &GetRegistry() const { return registry_; }

	void GlobalBarrier(uint32_t thread_num) {
		std::unique_lock lock(mtx_);
		arrived_count_++;
		if (arrived_count_ == thread_num) {
			arrived_count_ = 0;
			epoch_++;
			cv_.notify_all();
		} else {
			uint64_t current_epoch = epoch_;
            // 使用 wait 避免虚假唤醒和超时问题
			cv_.wait(lock, [&] { return epoch_ != current_epoch; });
		}
	}

	// --- Reservation Logic (基于 TBB) ---

	void ReserveWrite(void *key, uint64_t global_tid) {
        // 使用 accessor 获取写锁 (Bucket Lock)
        ReservationMap::accessor a;

        // insert 返回 true 表示插入了新元素，返回 false 表示 Key 已存在
        if (reservation_table_.insert(a, key)) {
            // 新插入的元素，直接赋值
            a->second = global_tid;
        } else {
            // Key 已存在，检查是否需要更新为更小的 TID
            if (global_tid < a->second) {
                a->second = global_tid;
            }
        }
        // accessor 析构时自动释放锁
	}

	void ReserveRead(void *key, uint64_t global_tid) {
        ReservationMap::accessor a;
        if (read_reservation_table_.insert(a, key)) {
            a->second = global_tid;
        } else {
            if (global_tid < a->second) {
                a->second = global_tid;
            }
        }
	}

	// 依赖检查
	bool HasDependency(void *key, uint64_t my_global_tid, TableType type) {
		auto &table = type == READ_TABLE ? read_reservation_table_ : reservation_table_;

        // 使用 const_accessor 获取读锁 (共享锁)
        ReservationMap::const_accessor a;

        // find 返回 true 表示找到
		if (table.find(a, key)) {
			// 如果记录的最小 TID 小于我的 TID，说明冲突
			if (a->second < my_global_tid) {
				return true;
			}
		}
		return false;
	}

	void ClearReservation() {
        // TBB 的 clear 是线程安全的，但在 Aria 协议中，
        // 只有 Master 线程会在 Barrier 之后调用它，此时没有其他线程访问。
		reservation_table_.clear();
		read_reservation_table_.clear();
	}

private:
	std::pmr::vector<CC_ARIA *> registry_;

	std::mutex mtx_;
	std::condition_variable cv_;
	uint32_t arrived_count_{0};
	uint64_t epoch_{0};

	// 替换为 TBB Concurrent Hash Map，移除 table_mtx_
	ReservationMap reservation_table_;
	ReservationMap read_reservation_table_;
};
#endif //CC_ARIA_H

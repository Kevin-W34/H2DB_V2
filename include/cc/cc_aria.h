#pragma once

#ifndef CC_ARIA_H
#define CC_ARIA_H


#include <vector>
#include <algorithm>
#include <condition_variable>

#include "../../data/cc_config.h"
#include "cc_headers.h"
#include "cc_manager.h"
#include "row.h" // 包含 RowHandle

template<typename T>
inline void atomic_min(std::atomic<T> &target, T value) {
	T prev_value = target.load(std::memory_order_relaxed);
	while (prev_value > value &&
	       !target.compare_exchange_weak(prev_value, value, std::memory_order_relaxed));
}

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

class AriaHelper {
public:
	enum TableType { READ_TABLE, WRITE_TABLE };

	static AriaHelper &GetInstance() {
		static AriaHelper instance;
		return instance;
	}

	AriaHelper() {
		auto resource = GlobalMemoryPool::GetInstance().get_resource();
		reservation_table_ = std::pmr::unordered_map<void *, uint64_t>(resource);
		read_reservation_table_ = std::pmr::unordered_map<void *, uint64_t>(resource);
		registry_ = std::pmr::vector<CC_ARIA *>(resource);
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
			// uint64_t current_epoch = epoch_;
			// cv_.wait(lock, [&] { return epoch_ != current_epoch; });

			uint64_t current_epoch = epoch_;
			cv_.wait_for(lock, std::chrono::seconds(1), [&] { return epoch_ != current_epoch; });
		}
	}

	// --- Reservation Logic ---

	void ReserveWrite(void *key, uint64_t global_tid) {
		std::lock_guard lock(table_mtx_);
		// 查找该 Key 是否已被预留
		auto it = reservation_table_.find(key);
		if (it == reservation_table_.end()) {
			// 首次预留，直接插入
			reservation_table_.emplace(key, global_tid);
		} else {
			// 冲突预留，仅保留最小的 TID
			if (global_tid < it->second) {
				it->second = global_tid;
			}
		}
	}

	void ReserveRead(void *key, uint64_t global_tid) {
		std::lock_guard lock(table_mtx_);
		auto it = read_reservation_table_.find(key);
		if (it == read_reservation_table_.end()) {
			read_reservation_table_.emplace(key, global_tid);
		} else {
			if (global_tid < it->second) {
				it->second = global_tid;
			}
		}
	}

	// 通用依赖检查: 检查指定 Table 中是否存在 key 的记录，且记录的 min_TID < my_global_tid
	bool HasDependency(void *key, uint64_t my_global_tid, TableType type) {
		auto &table = type == READ_TABLE ? read_reservation_table_ : reservation_table_;
		// 注意: 这里没有加锁，依赖于 Barrier 保证 Phase 2 时表不再变动

		auto it = table.find(key);
		if (it != table.end()) {
			// 如果记录的最小 TID 小于我的 TID，说明有一个更早的事务操作了该 Key，构成冲突
			if (it->second < my_global_tid) {
				return true;
			}
		}
		return false;
	}

	// 清理表 (由 Master 线程调用)
	void ClearReservation() {
		std::lock_guard lock(table_mtx_);
		reservation_table_.clear();
		read_reservation_table_.clear(); // 新增清理
	}

private:
	std::pmr::vector<CC_ARIA *> registry_;

	std::mutex mtx_;
	std::condition_variable cv_;
	uint32_t arrived_count_{0};
	uint64_t epoch_{0};

	// Reservation Table: Key -> List of Global TIDs (writer)
	std::pmr::unordered_map<void *, uint64_t> reservation_table_;
	std::pmr::unordered_map<void *, uint64_t> read_reservation_table_; // 新增
	std::mutex table_mtx_;
};

// class AriaHelper {
// public:
// 	enum TableType { READ_TABLE, WRITE_TABLE };
//
// 	static AriaHelper &GetInstance() {
// 		static AriaHelper instance;
// 		return instance;
// 	}
//
// 	// 自定义无锁哈希表
// 	struct AtomicTable {
// 		struct Entry {
// 			std::atomic<void *> key;
// 			std::atomic<uint64_t> min_tid;
// 		};
//
// 		std::unique_ptr<Entry[]> table;
// 		size_t size;
// 		size_t mask;
//
// 		AtomicTable() : size(0), mask(0) {
// 		}
//
// 		void Init(size_t capacity) {
// 			// 简单处理：取大于 capacity 的最小 2 的幂
// 			size = 1;
// 			while (size < capacity * 2) size *= 2;
// 			mask = size - 1;
//
// 			// 修改 2: 使用 make_unique 分配数组，替代 resize
// 			// 注意：make_unique<Entry[]> 会对数组元素进行值初始化(value-initialize)，
// 			// 对于 atomic 来说，这意味着内部值被置零 (nullptr / 0)。
// 			table = std::make_unique<Entry[]>(size);
//
// 			// 初始化清空 (设置 min_tid 为 UINT64_MAX)
// 			Clear(0, 1);
// 		}
//
// 		// 并行清理：每个线程清理自己的一段
// 		void Clear(uint32_t thread_id, uint32_t thread_num) {
// 			size_t chunk_size = (size + thread_num - 1) / thread_num;
// 			size_t start = std::min(chunk_size * thread_id, size);
// 			size_t end = std::min(start + chunk_size, size);
//
// 			for (size_t i = start; i < end; ++i) {
// 				// relaxed ordering 足够，因为有 Barrier 保证可见性
// 				table[i].key.store(nullptr, std::memory_order_relaxed);
// 				table[i].min_tid.store(UINT64_MAX, std::memory_order_relaxed);
// 			}
// 		}
//
// 		void Reserve(void *key, uint64_t tid) {
// 			if (!key) return;
// 			// 简单的 Hash 函数
// 			uint64_t h = reinterpret_cast<uint64_t>(key);
// 			h = (h >> 3) * 2654435761;
// 			size_t idx = h & mask;
//
// 			for (size_t i = 0; i < size; ++i) {
// 				size_t curr = (idx + i) & mask;
// 				void *expected = nullptr;
//
// 				// 1. 尝试读取 Key
// 				void *existing_key = table[curr].key.load(std::memory_order_relaxed);
//
// 				if (existing_key == nullptr) {
// 					// 2. 如果为空，尝试 CAS 插入
// 					if (table[curr].key.compare_exchange_strong(expected, key, std::memory_order_relaxed)) {
// 						// 插入成功，更新 TID
// 						// 注意：这里可能存在竞争（别人也刚插入并更新 TID），所以用 atomic_min
// 						atomic_min(table[curr].min_tid, tid);
// 						return;
// 					}
// 					// CAS 失败，说明被别人抢占，existing_key 变成了别人的 key
// 					existing_key = expected;
// 				}
//
// 				if (existing_key == key) {
// 					// 3. Key 匹配，原子更新最小 TID
// 					atomic_min(table[curr].min_tid, tid);
// 					return;
// 				}
//
// 				// 4. 冲突，线性探测下一个位置
// 			}
// 		}
//
// 		// 检查依赖：如果表中存在该 Key 且记录的 TID < my_tid，则存在依赖
// 		bool HasDependency(void *key, uint64_t my_tid) {
// 			uint64_t h = reinterpret_cast<uint64_t>(key);
// 			h = (h >> 3) * 2654435761;
// 			size_t idx = h & mask;
//
// 			for (size_t i = 0; i < size; ++i) {
// 				size_t curr = (idx + i) & mask;
// 				void *existing_key = table[curr].key.load(std::memory_order_relaxed);
//
// 				if (existing_key == nullptr) return false; // 探测到空位，说明不存在
// 				if (existing_key == key) {
// 					return table[curr].min_tid.load(std::memory_order_relaxed) < my_tid;
// 				}
// 			}
// 			return false;
// 		}
// 	};
//
// 	AriaHelper() {
// 		// 预分配足够大的哈希表
// 		// 假设最大 Batch=2000, 线程=64, 每个事务写集=10 -> 1.28M slots
// 		// 分配 4M slots 比较安全
// 		reservation_table_.Init(1 << 22);
// 		read_reservation_table_.Init(1 << 22);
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
// 		// 使用 atomic spin barrier 可能会更快，但为了兼容性保留 cond_var
// 		// 实际高性能场景建议替换为 pthread_barrier 或 atomic spin
// 		std::unique_lock lock(mtx_);
// 		arrived_count_++;
// 		if (arrived_count_ == thread_num) {
// 			arrived_count_ = 0;
// 			epoch_++;
// 			cv_.notify_all();
// 		} else {
// 			uint64_t current_epoch = epoch_;
// 			cv_.wait(lock, [&] { return epoch_ != current_epoch; });
// 		}
// 	}
//
// 	// --- Reservation Logic ---
//
// 	void ReserveWrite(void *key, uint64_t global_tid) {
// 		reservation_table_.Reserve(key, global_tid);
// 	}
//
// 	void ReserveRead(void *key, uint64_t global_tid) {
// 		read_reservation_table_.Reserve(key, global_tid);
// 	}
//
// 	bool HasDependency(void *key, uint64_t my_global_tid, TableType type) {
// 		if (type == READ_TABLE) {
// 			return read_reservation_table_.HasDependency(key, my_global_tid);
// 		} else {
// 			return reservation_table_.HasDependency(key, my_global_tid);
// 		}
// 	}
//
// 	// 并行清理接口
// 	void ClearReservation(uint32_t thread_id, uint32_t thread_num) {
// 		reservation_table_.Clear(thread_id, thread_num);
// 		read_reservation_table_.Clear(thread_id, thread_num);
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
// 	// 替换为 AtomicTable
// 	AtomicTable reservation_table_;
// 	AtomicTable read_reservation_table_;
// };

#endif //CC_ARIA_H

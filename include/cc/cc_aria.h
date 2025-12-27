#pragma once

#ifndef H2DB_V2_CC_ARIA_H
#define H2DB_V2_CC_ARIA_H


#include <vector>
#include <algorithm>
#include <condition_variable>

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
class AriaHelper {
public:
	static AriaHelper &GetInstance() {
		static AriaHelper instance;
		return instance;
	}

	AriaHelper() {
		auto resource = GlobalMemoryPool::GetInstance().get_resource();
		reservation_table_ = std::pmr::unordered_map<void *, std::vector<uint64_t> >(resource);
	}

	void Register(uint32_t thread_id, CC_ARIA *cc) {
		std::lock_guard lock(mtx_);
		if (registry_.size() <= thread_id) {
			registry_.resize(thread_id + 1);
		}
		registry_[thread_id] = cc;
	}

	const std::vector<CC_ARIA *> &GetRegistry() const { return registry_; }

	void GlobalBarrier(uint32_t thread_num) {
		std::unique_lock lock(mtx_);
		arrived_count_++;
		if (arrived_count_ == thread_num) {
			arrived_count_ = 0;
			epoch_++;
			cv_.notify_all();
		} else {
			uint64_t current_epoch = epoch_;
			cv_.wait(lock, [&] { return epoch_ != current_epoch; });

			// uint64_t current_epoch = epoch_;
			// cv_.wait_for(lock, std::chrono::seconds(1), [&] { return epoch_ != current_epoch; });

			// uint64_t current_epoch = epoch_;
			// bool success = cv_.wait_for(lock, std::chrono::milliseconds(5), [&] { return epoch_ != current_epoch; });
			// if (!success) {
			// 	// 超时处理：打印错误并强制退出
			// 	fprintf(stderr, "\n[FATAL ERROR] AriaHelper::GlobalBarrier TIMEOUT!\n");
			// 	fprintf(stderr, "Deadlock detected. Threads arrived: %u / %u\n", arrived_count_, thread_num);
			// 	fprintf(stderr, "System will force exit now.\n");
			// 	std::exit(1);
			// }
		}
	}

	// --- Reservation Logic ---

	// 记录 Key 被 global_tid 写了
	// 存储改为 uint64_t 以支持 Batch 内的排序
	void ReserveWrite(void *key, uint64_t global_tid) {
		std::lock_guard lock(table_mtx_);
		reservation_table_[key].push_back(global_tid);
	}

	// RAW 检查: 是否有更早的事务 (tid < my_tid) 写了这个 key
	bool HasRAWDependency(void *key, uint64_t my_global_tid) {
		// Validation 阶段只读，无需锁 (只要 Barrier 保证没人写了)
		// 实际上 Reserve 阶段和 Validate 阶段中间有 Barrier
		auto it = reservation_table_.find(key);
		if (it != reservation_table_.end()) {
			for (uint64_t writer_tid: it->second) {
				if (writer_tid < my_global_tid) {
					return true; // Conflict!
				}
			}
		}
		return false;
	}

	// 清理表 (由 Master 线程调用)
	void ClearReservation() {
		std::lock_guard lock(table_mtx_);
		reservation_table_.clear();
	}

private:
	std::vector<CC_ARIA *> registry_;

	std::mutex mtx_;
	std::condition_variable cv_;
	uint32_t arrived_count_{0};
	uint64_t epoch_{0};

	// Reservation Table: Key -> List of Global TIDs (writer)
	std::pmr::unordered_map<void *, std::vector<uint64_t> > reservation_table_;
	std::mutex table_mtx_;
};

#endif //H2DB_V2_CC_ARIA_H

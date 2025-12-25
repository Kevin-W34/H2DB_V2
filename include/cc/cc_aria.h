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
	CC_ARIA(uint32_t thread_id, uint32_t thread_num);

	~CC_ARIA() override = default;

	void begin() override{
		read_set_.clear();
		write_set_.clear();
		// 实际事务 ID 分配逻辑
		batch_tid_ = thread_id_;
	}

	bool commit() override;

	void abort() override{
		read_set_.clear();
		write_set_.clear();
	}

	RC read_impl(void *header_ptr, void *data_ptr, size_t data_size, void *out_buffer) override;

	RC update_impl(void *header_ptr, void *data_ptr, size_t data_size, const void *in_buffer) override;

	RC insert_impl(void *header_ptr, void *data_ptr, size_t data_size, const void *in_buffer) override;

	RC delete_impl(void *header_ptr) override;

	// 供 AriaHelper 访问的内部结构
	struct WriteElement {
		void *header; // 数据的唯一标识 (Row Header)
		void *db_data_ptr; // 数据库中的实际数据地址
		void *new_data_ptr; // 本地缓存的新数据
		size_t data_size;
		bool is_delete;
	};

	const std::vector<void *> &get_read_set() const { return read_set_; }
	const std::vector<WriteElement> &get_write_set() const { return write_set_; }
	uint64_t get_batch_tid() const { return batch_tid_; }

private:
	uint32_t thread_id_;
	uint32_t thread_num_;
	uint64_t batch_tid_; // 在当前 Batch 中的逻辑 ID

	// 本地读写集
	std::vector<void *> read_set_; // 仅存储 Key (Header指针)
	std::vector<WriteElement> write_set_;

	// 辅助查找，避免重复添加
	// 注意：在 Aria 中，为了性能，执行阶段通常只做简单的 append，冲突检查在 commit 阶段做
	// 但为了 read-your-own-writes，我们需要快速查找 write_set
	// 这里使用简单的线性查找，因为单事务操作数通常较少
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

    void Register(uint32_t thread_id, CC_ARIA *cc) {
        std::lock_guard<std::mutex> lock(mtx_);
        if (registry_.size() <= thread_id) {
            registry_.resize(thread_id + 1);
            commit_status_.resize(thread_id + 1);
        }
        registry_[thread_id] = cc;
    }

    void GlobalBarrier(uint32_t thread_num) {
        std::unique_lock<std::mutex> lock(mtx_);
        arrived_count_++;
        if (arrived_count_ == thread_num) {
            arrived_count_ = 0;
            epoch_++;
            cv_.notify_all();
        } else {
            uint64_t current_epoch = epoch_;
            cv_.wait(lock, [&] { return epoch_ != current_epoch; });
        }
    }

    // --- 新增: Aria 核心优化与状态管理 ---

    // 在 Validation 前清空上一轮的预定表
    void ResetBatch() {
        // 只有第一个到达 Barrier 的线程或者由外部调用清理
        // 为了简化，我们假设 reservation_table_ 在每一轮使用后 clear
        // 这里提供一个非线程安全的 clear，通常在 barrier 后由单线程或并行安全地构建
    }

    // 预定写入：记录哪个 Key 被哪个 Thread 写了 (用于 RAW 依赖检查)
    // 使用 vector 存储所有写此 Key 的 thread_id，以便检查是否存在 thread_id < current_id
    void ReserveWrite(void* key, uint32_t thread_id) {
        std::lock_guard<std::mutex> lock(table_mtx_);
        reservation_table_[key].push_back(thread_id);
    }

    // 检查是否有更早的事务写了我的读集 (RAW Dependency)
    // 返回 true 表示有冲突（应 Abort）
    bool HasRAWDependency(void* key, uint32_t my_thread_id) {
        // 不需要锁，因为 Validation 阶段是只读的
        auto it = reservation_table_.find(key);
        if (it != reservation_table_.end()) {
            for (uint32_t writer_id : it->second) {
                if (writer_id < my_thread_id) {
                    return true;
                }
            }
        }
        return false;
    }

    // 发布 Commit 状态
    void SetCommitStatus(uint32_t thread_id, bool committed) {
        commit_status_[thread_id] = committed;
    }

    bool IsCommitted(uint32_t thread_id) const {
        return commit_status_[thread_id];
    }

    // 清理 Reservation Table (在 Batch 结束时调用)
    void ClearReservation() {
        std::lock_guard<std::mutex> lock(table_mtx_);
        reservation_table_.clear();
    }

    const std::vector<CC_ARIA *> &GetRegistry() const { return registry_; }

private:
    std::vector<CC_ARIA *> registry_;
    // 记录每轮 Batch 中每个线程的提交状态
    std::vector<bool> commit_status_;

    std::mutex mtx_;
    std::condition_variable cv_;
    uint32_t arrived_count_{0};
    uint64_t epoch_{0};

    // Reservation Table: Key -> List of Writer Thread IDs
    std::unordered_map<void*, std::vector<uint32_t>> reservation_table_;
    std::mutex table_mtx_;
};

#endif //H2DB_V2_CC_ARIA_H

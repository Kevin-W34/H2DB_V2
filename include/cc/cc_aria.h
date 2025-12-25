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
		// 事务 ID 在 commit 阶段确定用于排序，或者在这里预分配
		// Aria 通常使用 (BatchID, ThreadID, SequenceInThread) 来排序
		// 这里为了简化，假设每个 Batch 每个线程只跑一个事务
		// 实际 ID = thread_id_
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
// 全局协调器 AriaHelper (单例/静态管理)
// =========================================================
class AriaHelper {
public:
	static AriaHelper &GetInstance() {
		static AriaHelper instance;
		return instance;
	}

	// 注册 Worker 的实例，以便互相访问读写集
	void Register(uint32_t thread_id, CC_ARIA *cc) {
		std::lock_guard<std::mutex> lock(mtx_);
		if (registry_.size() <= thread_id) {
			registry_.resize(thread_id + 1);
		}
		registry_[thread_id] = cc;
	}

	// 全局 Barrier：所有线程到达后才继续
	// 这是一个简单的循环栅栏实现
	void GlobalBarrier(uint32_t thread_num) {
		std::unique_lock<std::mutex> lock(mtx_);
		arrived_count_++;
		if (arrived_count_ == thread_num) {
			arrived_count_ = 0;
			epoch_++; // 进入下一个阶段
			cv_.notify_all();
		} else {
			uint64_t current_epoch = epoch_;
			cv_.wait(lock, [&] { return epoch_ != current_epoch; });
		}
	}

	// 获取所有 Worker 的指针，用于冲突检测
	const std::vector<CC_ARIA *> &GetRegistry() const {
		return registry_;
	}

private:
	std::vector<CC_ARIA *> registry_;
	std::mutex mtx_;
	std::condition_variable cv_;
	uint32_t arrived_count_{0};
	uint64_t epoch_{0};
};

#endif //H2DB_V2_CC_ARIA_H

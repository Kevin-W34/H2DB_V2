#pragma once

#ifndef CC_NOWAIT_H
#define CC_NOWAIT_H

#include <vector>
#include <algorithm>
#include "../../data/cc_config.h"
#include "cc_headers.h"
#include "cc_manager.h"
#include "row.h" // 包含 RowHandle

class CC_NOWAIT : public CCManager {
public:
	CC_NOWAIT() : CCManager() {
		// 初始化内存池资源
		auto *resource = TxnMemoryPool::GetThreadLocalInstance().get_resource();
		access_set_ = std::pmr::vector<AccessElement>(resource);
		write_set_ = std::pmr::vector<WriteElement>(resource);
		access_set_.reserve(128);
		write_set_.reserve(128);
	}

	void begin() override {
		access_set_.clear();
		write_set_.clear();
	}

	void abort() override {
		// 1. 释放所有锁
		release_all_locks();
		// 2. 清空集合
		access_set_.clear();
		write_set_.clear();
		++aborts_;
	}

	// =========================================================
	// 读操作实现
	// =========================================================
	RC read_impl(void *header_ptr, void *data_ptr, size_t data_size, void *out_buffer) override;

	// =========================================================
	// 写操作实现 (Local Write)
	// =========================================================
	RC update_impl(void *header_ptr, void *data_ptr, size_t data_size, const void *in_buffer) override;


	RC insert_impl(void *header_ptr, void *data_ptr, size_t data_size, const void *in_buffer) override;

	// [实现] 删除操作
	RC delete_impl(void *header_ptr) override;

	// =========================================================
	// 提交逻辑
	// =========================================================
	bool commit() override;

private:
	// 锁类型定义
	enum class LockType { SHARED, EXCLUSIVE };

	// 锁标记常量 (利用 64位 lock_info)
	// 最高位为写锁标记，低63位为读者计数
	static constexpr uint64_t WRITER_BIT = 1ULL << 63;
	static constexpr uint64_t READER_COUNT_MASK = ~WRITER_BIT;

	// 记录已获取的锁
	struct AccessElement {
		NOWAITHeader *header;
		LockType type;
	};

	// 记录写操作缓冲
	enum class WriteType { UPDATE, INSERT, DELETE };

	struct WriteElement {
		NOWAITHeader *header;
		void *new_data_ptr; // 本地数据副本
		void *db_data_ptr; // 指向数据库真实数据的指针
		size_t data_size;
		WriteType type;
	};

	// 使用内存池分配的容器
	std::pmr::vector<AccessElement> access_set_;
	std::pmr::vector<WriteElement> write_set_;

	// --- 内部辅助函数 ---

	// 尝试获取共享锁 (Reader)
	bool try_lock_shared(NOWAITHeader *header) {
		uint64_t old_val = header->lock_info.load(std::memory_order_relaxed);
		while (true) {
			// 检查是否有写锁 (最高位)
			if (old_val & WRITER_BIT) {
				return false; // 有写锁，获取失败
			}
			// 尝试增加读者计数
			uint64_t new_val = old_val + 1;
			// 检查计数溢出 (虽然 63位很难溢出)
			if ((new_val & WRITER_BIT) != 0) return false;

			if (header->lock_info.compare_exchange_weak(old_val, new_val, std::memory_order_acquire,
			                                            std::memory_order_relaxed)) {
				return true;
			}
			// CAS 失败会自动更新 old_val，继续循环
		}
	}

	// 尝试获取排他锁 (Writer)
	bool try_lock_exclusive(NOWAITHeader *header) {
		uint64_t old_val = header->lock_info.load(std::memory_order_relaxed);
		// 必须完全无锁 (0) 才能获取 X 锁
		// 优化：如果有读者，且只有我一个读者，应该走 upgrade 逻辑。
		// 但 try_lock_exclusive 通常用于初始获取。
		if (old_val != 0) return false;

		// CAS 0 -> WRITER_BIT
		return header->lock_info.compare_exchange_strong(old_val, WRITER_BIT, std::memory_order_acquire,
		                                                 std::memory_order_relaxed);
	}

	// 尝试将持有的共享锁升级为排他锁 (S -> X)
	bool try_upgrade_lock(NOWAITHeader *header) {
		// 升级前提：我已经持有 S 锁，所以 lock_info 至少为 1。
		// 成功条件：lock_info == 1 (说明只有我这一个读者)
		// 目标：lock_info = WRITER_BIT (清除读者计数，设置写位)

		uint64_t expected = 1;
		if (header->lock_info.compare_exchange_strong(expected, WRITER_BIT, std::memory_order_acquire,
		                                              std::memory_order_relaxed)) {
			return true;
		}
		// 如果 expected 变了 (例如变成了 2)，说明有其他读者，升级失败
		return false;
	}

	// 释放锁
	void unlock_shared(NOWAITHeader *header) {
		header->lock_info.fetch_sub(1, std::memory_order_release);
	}

	void unlock_exclusive(NOWAITHeader *header) {
		header->lock_info.store(0, std::memory_order_release);
	}

	// 检查是否已经持有锁
	AccessElement *find_lock(NOWAITHeader *header) {
		for (auto &elem: access_set_) {
			if (elem.header == header) return &elem;
		}
		return nullptr;
	}

	// 检查是否在写缓冲中
	WriteElement *find_write(NOWAITHeader *header) {
		for (auto &elem: write_set_) {
			if (elem.header == header) return &elem;
		}
		return nullptr;
	}

	// 统一释放所有锁
	void release_all_locks() {
		for (const auto &elem: access_set_) {
			if (elem.type == LockType::SHARED) {
				unlock_shared(elem.header);
			} else {
				unlock_exclusive(elem.header);
			}
		}
	}
};

#endif //CC_2PL_H

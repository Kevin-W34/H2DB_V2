#pragma once

#ifndef CC_2PL_H
#define CC_2PL_H


#include <vector>
#include <algorithm>
#include "../../data/cc_config.h"
#include "cc_headers.h"
#include "cc_manager.h"
#include "row.h" // 包含 RowHandle

class CC_2PL : public CCManager {
public:
	CC_2PL() : CCManager() {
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
	}

	// =========================================================
	// 读操作实现
	// =========================================================
	RC read_impl(void *header_ptr, void *data_ptr, size_t data_size, void *out_buffer) override {
		return RC::OK;
	}

	// =========================================================
	// 写操作实现 (Local Write)
	// =========================================================
	RC update_impl(void *header_ptr, void *data_ptr, size_t data_size, const void *in_buffer) override {
		return RC::OK;
	}

	RC insert_impl(void *header_ptr, void *data_ptr, size_t data_size, const void *in_buffer) override {
		return RC::OK;
	}

	// [实现] 删除操作
	RC delete_impl(void *header_ptr) override {
		return RC::OK;
	}

	// =========================================================
	// 提交逻辑
	// =========================================================
	bool commit() override {
		return true;
	}

private:
	// 锁类型定义
	enum class LockType { SHARED, EXCLUSIVE };

	// 锁标记常量 (利用 64位 lock_info)
	// 最高位为写锁标记，低63位为读者计数
	static constexpr uint64_t WRITER_BIT = 1ULL << 63;
	static constexpr uint64_t READER_COUNT_MASK = ~WRITER_BIT;

	// 记录已获取的锁
	struct AccessElement {
		TwoPLHeader *header;
		LockType type;
	};

	// 记录写操作缓冲
	enum class WriteType { UPDATE, INSERT, DELETE };

	struct WriteElement {
		TwoPLHeader *header;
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
	bool try_lock_shared(TwoPLHeader *header);

	// 尝试获取排他锁 (Writer)
	bool try_lock_exclusive(TwoPLHeader *header);

	// 尝试将持有的共享锁升级为排他锁 (S -> X)
	bool try_upgrade_lock(TwoPLHeader *header);

	// 释放锁
	void unlock_shared(TwoPLHeader *header);

	void unlock_exclusive(TwoPLHeader *header);

	// 检查是否已经持有锁
	AccessElement *find_lock(TwoPLHeader *header);

	// 检查是否在写缓冲中
	WriteElement *find_write(TwoPLHeader *header);

	// 统一释放所有锁
	void release_all_locks();
};

#endif //CC_2PL_H

#pragma once
#ifndef CC_SILO_H
#define CC_SILO_H

#include <vector>
#include <algorithm>
#include "../../data/cc_config.h"
#include "cc_headers.h"
#include "cc_manager.h"
#include "row.h" // 包含 RowHandle

class CC_SILO : public CCManager {
public:
	CC_SILO() : CCManager() {
		auto *resource = TxnMemoryPool::GetThreadLocalInstance().get_resource();
		read_set_ = std::pmr::vector<ReadElement>(resource);
		write_set_ = std::pmr::vector<WriteElement>(resource);
		read_set_.reserve(128);
		write_set_.reserve(128);
	}

	void begin() override {
		read_set_.clear();
		write_set_.clear();
	}

	void abort() override {
		read_set_.clear();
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
	struct ReadElement {
		SILOHeader *header;
		uint64_t tid;
	};

	enum class WriteType { UPDATE, INSERT, DELETE };

	struct WriteElement {
		SILOHeader *header;
		void *new_data_ptr;
		void *db_data_ptr;
		size_t data_size;
		WriteType type; // [新增] 记录操作类型
	};

	std::pmr::vector<ReadElement> read_set_;
	std::pmr::vector<WriteElement> write_set_;

	void unlock_write_set(SILOHeader *stop_at) {
		for (const auto &item: write_set_) {
			if (item.header == stop_at) break;
			item.header->unlock();
		}
	}
};

#endif //CC_SILO_H

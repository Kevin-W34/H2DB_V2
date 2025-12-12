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
	}

	// =========================================================
	// 读操作实现
	// =========================================================
	RC read_impl(void *header_ptr, void *data_ptr, size_t data_size, void *out_buffer) override {
		auto *header = static_cast<SILOHeader *>(header_ptr);
		// 1. 检查 Write Set (Read-your-own-writes)
		// 必须先检查写集，否则会读到旧数据
		for (const auto &w: write_set_) {
			if (w.header == header) {
				if (w.type == WriteType::DELETE) return RC::ABORT; // 已被自己删除
				std::memcpy(out_buffer, w.new_data_ptr, data_size);
				return RC::OK;
			}
		}
		// 2. 第一次读取 TID Word (原子快照)
		uint64_t v1 = header->get_raw_word();
		// 3. 检查锁 (Silo Rule: 如果被锁且不是自己锁的，Abort)
		// 注意：因为我们已经在步骤1检查了写集，如果这里发现锁，那一定是别人锁的
		if (v1 & SILOHeader::LOCK_BIT) {
			return RC::ABORT;
		}
		// 4. 乐观读取数据
		// 必须在检查 TID 之后进行
		std::memcpy(out_buffer, data_ptr, data_size);

		// 检查 Tombstone (逻辑删除)
		// 注意：必须在拷贝数据之后或同时检查，防止数据被覆盖为无效
		if (header->is_deleted()) {
			return RC::ABORT; // 或者 RC::NOT_FOUND
		}
		// 5. 内存屏障 (Compiler + CPU Fence)
		// 确保步骤4的数据读取完成，且不会重排到步骤6之后
		std::atomic_thread_fence(std::memory_order_acquire);
		// 6. 第二次读取 TID Word 并验证
		uint64_t v2 = header->get_raw_word();
		// 验证：TID 未变，且依然未被锁
		if (v1 != v2) {
			return RC::ABORT;
		}
		// 7. 加入读集
		// 记录提取出的 TID (去除锁位，虽然 v1 此时肯定没锁位，但为了严谨)
		read_set_.push_back({header, SILOHeader::extract_tid(v1)});
		return RC::OK;
	}

	// =========================================================
	// 写操作实现 (Local Write)
	// =========================================================
	RC update_impl(void *header_ptr, void *data_ptr, size_t data_size, const void *in_buffer) override {
		auto *header = static_cast<SILOHeader *>(header_ptr);
		// 1. 检查是否已经在写集中
		for (auto &item: write_set_) {
			if (item.header == header) {
				// 覆盖之前的写
				std::memcpy(item.new_data_ptr, in_buffer, data_size);
				return RC::OK;
			}
		}
		// 2. 申请本地内存保存新数据
		void *local_copy = TxnMemoryPool::GetThreadLocalInstance().allocate(data_size);
		std::memcpy(local_copy, in_buffer, data_size);
		// 加入写集时标记为 UPDATE
		write_set_.push_back({
			static_cast<SILOHeader *>(header_ptr),
			local_copy,
			data_ptr,
			data_size,
			WriteType::UPDATE // [标记]
		});
		return RC::OK;
	}

	RC insert_impl(void *header_ptr, void *data_ptr, size_t data_size, const void *in_buffer) override {
		auto *header = static_cast<SILOHeader *>(header_ptr);
		// 1. 检查写集 (防止重复插入)
		for (auto &item: write_set_) {
			if (item.header == header) {
				std::memcpy(item.new_data_ptr, in_buffer, data_size);
				item.type = WriteType::INSERT; // 升级为 Insert
				return RC::OK;
			}
		}
		// 2. 申请本地内存
		void *local_copy = TxnMemoryPool::GetThreadLocalInstance().allocate(data_size);
		std::memcpy(local_copy, in_buffer, data_size);
		// 3. 加入写集，标记为 INSERT
		write_set_.push_back({
			header,
			local_copy,
			data_ptr,
			data_size,
			WriteType::INSERT
		});
		return RC::OK;
	}

	// [实现] 删除操作
	RC delete_impl(void *header_ptr) override {
		auto *header = static_cast<SILOHeader *>(header_ptr);

		// 1. 检查写集
		for (auto &item: write_set_) {
			if (item.header == header) {
				// 无论之前是 INSERT 还是 UPDATE，现在都变为 DELETE
				// 注意：如果是 INSERT 后 DELETE，这行数据实际上从未对其他事务可见，
				// 但我们在 Table 中已经占用了位置 (Tombstone)，所以标记为 DELETE 是正确的。
				item.type = WriteType::DELETE;
				// 数据指针不需要清空，但在 commit 时不会使用
				return RC::OK;
			}
		}
		// 2. 加入写集
		// DELETE 操作不需要 new_data_ptr，data_size 也可以为 0
		write_set_.push_back({
			header,
			nullptr, // new_data_ptr
			nullptr, // db_data_ptr (commit 时不需要写入数据)
			0, // data_size
			WriteType::DELETE
		});
		return RC::OK;
	}

	// =========================================================
	// 提交逻辑
	// =========================================================
	bool commit() override {
		// 1. 排序写集 (防止死锁)
		std::sort(write_set_.begin(), write_set_.end(), [](const WriteElement &a, const WriteElement &b) {
			return a.header < b.header;
		});
		// 2. 锁定写集 (Phase 1)
		for (const auto &item: write_set_) {
			if (!item.header->try_lock()) {
				unlock_write_set(item.header);
				return false;
			}
		}
		// [关键修正] 3. 内存屏障 (Serialization Point)
		// 确保所有的锁都已经获取成功，且对其他核心可见，之后才能读取读集版本。
		// Silo 论文强调：Memory fence to ensure all locks are held before validation.
		std::atomic_thread_fence(std::memory_order_seq_cst);
		// 4. 计算全局 TID (Phase 2)
		// Silo 规则：TID = max(read_set_tid, write_set_tid, local_clock) + 1
		uint64_t max_tid = 0;
		for (const auto &r: read_set_) {
			max_tid = std::max(max_tid, r.tid);
		}
		for (const auto &w: write_set_) {
			// 获取当前最新的 TID（此时我们已经持有锁，所以读取是安全的）
			max_tid = std::max(max_tid, w.header->get_tid());
		}

		// 在真实 Silo 中，这里还应该包含一个 thread-local 的 monotonic clock
		// 假设我们维护了一个简单的本地时钟模拟
		// max_tid = std::max(max_tid, thread_local_epoch_);

		uint64_t new_tid = max_tid + 1;
		// 5. 验证读集 (Phase 2)
		bool validation_passed = true;
		for (const auto &item: read_set_) {
			// 读取当前的 raw word
			// 此时不需要复杂的原子加载，因为有屏障保护，且我们只关心是否被别人修改
			uint64_t current_word = item.header->get_raw_word();
			uint64_t current_tid = SILOHeader::extract_tid(current_word);
			// 验证 A: TID 必须与读取时一致
			if (current_tid != item.tid) {
				validation_passed = false;
				break;
			}
			// 验证 B: 记录不能被锁住 (除非是被本事务锁住)
			if (current_word & SILOHeader::LOCK_BIT) {
				// 检查是否在写集中 (优化：由于写集已排序，可用 std::binary_search)
				// 这里为了代码简洁保留线性查找，生产环境应优化
				bool locked_by_me = false;
				for (const auto &w: write_set_) {
					if (w.header == item.header) {
						locked_by_me = true;
						break;
					}
				}
				if (!locked_by_me) {
					validation_passed = false;
					break;
				}
			}
		}
		if (!validation_passed) {
			unlock_write_set(nullptr);
			return false;
		}
		// 6. 写入并解锁 (Phase 3)
		for (const auto &item: write_set_) {
			if (item.type == WriteType::DELETE) {
				item.header->mark_deleted();
			} else {
				// INSERT 或 UPDATE
				std::memcpy(item.db_data_ptr, item.new_data_ptr, item.data_size);
				// 确保 Tombstone 被清除 (如果是复用 Slot)
				item.header->unmark_deleted();
			}

			// 确保数据写入和 Tombstone 更新在解锁之前完成
			// unlock_with_new_tid 内部使用了 release 语义，这里是安全的
			item.header->unlock_with_new_tid(new_tid);
		}
		return true;
	}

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

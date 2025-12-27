#include "cc_nowait.h"

RC CC_NOWAIT::read_impl(void *header_ptr, void *data_ptr, size_t data_size, void *out_buffer) {
	auto *header = static_cast<NOWAITHeader *>(header_ptr);

	// 1. Read-Your-Own-Writes: 检查是否在写集中
	WriteElement *w_elem = find_write(header);
	if (w_elem) {
		if (w_elem->type == WriteType::DELETE) {
			return RC::ABORT; // 已经被自己删除了
		}
		std::memcpy(out_buffer, w_elem->new_data_ptr, data_size);
		return RC::OK;
	}

	// 2. 检查是否已经持有锁
	AccessElement *lock_elem = find_lock(header);
	if (lock_elem) {
		// 已经持有 S 或 X 锁，直接读取
		if (header->is_deleted()) return RC::ABORT;
		std::memcpy(out_buffer, data_ptr, data_size);
		return RC::OK;
	}

	// 3. 尝试获取共享锁 (S-Lock)
	if (!try_lock_shared(header)) {
		return RC::ABORT; // No-Wait: 冲突即回滚
	}

	// 4. 获取成功，记录锁
	access_set_.push_back({header, LockType::SHARED});

	// 5. 再次检查有效性 (防止在获取锁之前被逻辑删除)
	if (header->is_deleted()) {
		// 即使已删除，我们因为加了锁，所以此时也是安全的。
		// 但业务逻辑上不应读到已删除数据，所以回滚或返回空。
		// 这里选择 ABORT 让上层处理
		return RC::ABORT;
	}

	// 6. 读取数据
	std::memcpy(out_buffer, data_ptr, data_size);
	return RC::OK;
}

// =========================================================
// 写操作实现 (Local Write)
// =========================================================
RC CC_NOWAIT::update_impl(void *header_ptr, void *data_ptr, size_t data_size, const void *in_buffer) {
	auto *header = static_cast<NOWAITHeader *>(header_ptr);

	// 1. 检查锁状态
	AccessElement *lock_elem = find_lock(header);
	if (lock_elem) {
		if (lock_elem->type == LockType::SHARED) {
			// 持有 S 锁，需要升级为 X 锁
			if (!try_upgrade_lock(header)) {
				return RC::ABORT; // 升级失败 (有其他读者)
			}
			lock_elem->type = LockType::EXCLUSIVE;
		}
		// 如果已经是 EXCLUSIVE，直接通过
	} else {
		// 未持有锁，申请 X 锁
		if (!try_lock_exclusive(header)) {
			return RC::ABORT;
		}
		access_set_.push_back({header, LockType::EXCLUSIVE});
	}

	// 2. 检查逻辑删除
	if (header->is_deleted()) {
		return RC::ABORT;
	}

	// 3. 写入本地缓冲 (Local Write)
	WriteElement *w_elem = find_write(header);
	if (w_elem) {
		// 覆盖之前的写
		std::memcpy(w_elem->new_data_ptr, in_buffer, data_size);
		// 如果之前是 INSERT，保持 INSERT；如果是 DELETE，变更为 UPDATE (或者 INSERT)
		if (w_elem->type == WriteType::DELETE) {
			// 语义上 update 一个 delete 的记录通常视为非法，除非是 upsert
			// 这里简单处理：变更为 UPDATE
			w_elem->type = WriteType::UPDATE;
		}
	} else {
		// 新增写集条目
		void *local_copy = TxnMemoryPool::GetThreadLocalInstance().allocate(data_size);
		std::memcpy(local_copy, in_buffer, data_size);
		write_set_.push_back({header, local_copy, data_ptr, data_size, WriteType::UPDATE});
	}

	return RC::OK;
}

RC CC_NOWAIT::insert_impl(void *header_ptr, void *data_ptr, size_t data_size, const void *in_buffer) {
	auto *header = static_cast<NOWAITHeader *>(header_ptr);

	// 对于 Insert，通常数据是新分配的，还没有被别人看到。
	// 但为了统一管理，我们依然获取 X 锁。
	// 假设 header 已经初始化完毕。

	if (!try_lock_exclusive(header)) {
		return RC::ABORT;
	}
	access_set_.push_back({header, LockType::EXCLUSIVE});

	// 加入写集
	void *local_copy = TxnMemoryPool::GetThreadLocalInstance().allocate(data_size);
	std::memcpy(local_copy, in_buffer, data_size);

	// 检查是否已经在写集 (例如 update 后 insert? 逻辑上奇怪但防御性编程)
	WriteElement *w_elem = find_write(header);
	if (w_elem) {
		std::memcpy(w_elem->new_data_ptr, in_buffer, data_size);
		w_elem->type = WriteType::INSERT;
	} else {
		write_set_.push_back({header, local_copy, data_ptr, data_size, WriteType::INSERT});
	}

	return RC::OK;
}

// [实现] 删除操作
RC CC_NOWAIT::delete_impl(void *header_ptr) {
	auto *header = static_cast<NOWAITHeader *>(header_ptr);

	// 1. 获取/升级 X 锁
	AccessElement *lock_elem = find_lock(header);
	if (lock_elem) {
		if (lock_elem->type == LockType::SHARED) {
			if (!try_upgrade_lock(header)) return RC::ABORT;
			lock_elem->type = LockType::EXCLUSIVE;
		}
	} else {
		if (!try_lock_exclusive(header)) return RC::ABORT;
		access_set_.push_back({header, LockType::EXCLUSIVE});
	}

	// 2. 加入写集
	WriteElement *w_elem = find_write(header);
	if (w_elem) {
		w_elem->type = WriteType::DELETE;
	} else {
		write_set_.push_back({header, nullptr, nullptr, 0, WriteType::DELETE});
	}
	return RC::OK;
}

// =========================================================
// 提交逻辑
// =========================================================
bool CC_NOWAIT::commit() {
	// 1. 将写集应用到数据库 (Write Phase)
	for (const auto &item: write_set_) {
		if (item.type == WriteType::DELETE) {
			item.header->mark_deleted();
		} else {
			// INSERT 或 UPDATE
			std::memcpy(item.db_data_ptr, item.new_data_ptr, item.data_size);
			// 如果是 INSERT，确保 tombstone 为 false
			// 如果是重用之前的 DELETE 槽位，这步很重要
			if (item.type == WriteType::INSERT) {
				// Assuming basic header structure allows tombstone access via atomic
				// NOWAITHeader has tombstone_
				std::atomic_thread_fence(std::memory_order_release); // 保证数据写入可见
				// 注意：NOWAITHeader 没有显式 unmark_deleted，这里假设可以直接操作或复用 reset/store
				// 根据 cc_headers.h，NOWAITHeader 有 tombstone_ 但没有 unmark_deleted 方法
				// 我们使用 reset() 的逻辑或者直接 store
				item.header->tombstone_.store(false, std::memory_order_release);
			}
		}
	}

	// 2. 释放所有锁 (Release Phase)
	release_all_locks();

	// 3. 清理
	access_set_.clear();
	write_set_.clear();
	++commits_;
	return true;
}

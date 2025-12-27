#include "cc_bamboo.h"

#include <thread>

CC_BAMBOO::CC_BAMBOO() : CCManager() {
	auto *resource = TxnMemoryPool::GetThreadLocalInstance().get_resource();
	access_set_ = std::pmr::vector<AccessElement>(resource);
	write_set_ = std::pmr::vector<WriteElement>(resource);
	commit_dependencies_ = std::pmr::set<uint64_t>(resource);
}

void CC_BAMBOO::begin() {
	access_set_.clear();
	write_set_.clear();
	commit_dependencies_.clear();

	// [Bamboo] 注册当前事务状态为 RUNNING
	txn_id_ = BambooHelper::GetInstance().get_txn_id();
	BambooHelper::GetInstance().register_txn(txn_id_);
}

void CC_BAMBOO::abort() {
	// [Bamboo] 标记事务为 ABORTED
	BambooHelper::GetInstance().set_abort_status(txn_id_);

	// 回滚与释放锁
	release_all_locks();

	access_set_.clear();
	write_set_.clear();
	commit_dependencies_.clear();
	++aborts_;
}

// -------------------------------------------------------
// 读操作：核心在于处理 Retire 状态
// -------------------------------------------------------
RC CC_BAMBOO::read_impl(void *header_ptr, void *data_ptr, size_t data_size, void *out_buffer) {
	auto *header = static_cast<BambooHeader *>(header_ptr);

	// 1. Read-Your-Own-Writes
	if (auto *w_elem = find_write(header)) {
		if (w_elem->is_delete) return RC::ABORT; // 读取自己删的数据
		std::memcpy(out_buffer, w_elem->new_data_ptr, data_size);
		return RC::OK;
	}

	// 2. 检查是否已持有锁
	if (find_lock(header)) {
		if (header->is_deleted()) return RC::ABORT;
		std::memcpy(out_buffer, data_ptr, data_size);
		return RC::OK;
	}

	// 3. 尝试获取读锁或建立依赖
	uint64_t lock_val = header->lock_info.load(std::memory_order_acquire);
	uint64_t owner = lock_val & TXN_ID_MASK;
	bool is_writer = lock_val & WRITER_BIT;
	bool is_retired = lock_val & RETIRED_BIT;

	if (is_writer) {
		if (owner == txn_id_) {
			// 自己持有的写锁 (应该被 step 2 捕获，防御性)
		} else if (is_retired) {
			// 【Bamboo 核心】：锁是写锁，但已经 Retire。
			// 允许读取（脏读），但必须添加依赖。
			commit_dependencies_.insert(owner);
		} else {
			// 写锁且未 Retire -> 冲突，无法读取
			return RC::ABORT;
		}
	}

	// 4. 读取数据
	// 注意：如果是 Dirty Read，我们读到的是 Writer 原地更新的数据 (假设 In-Place)
	// 或者在 Local Write 模式下，Retire 必须刷盘。
	std::memcpy(out_buffer, data_ptr, data_size);

	// 5. 记录访问 (简化处理：读操作不加物理锁，只记录以便追踪)
	access_set_.push_back({header, LockType::READ, false});

	return RC::OK;
}

// -------------------------------------------------------
// 写操作
// -------------------------------------------------------
RC CC_BAMBOO::update_impl(void *header_ptr, void *data_ptr, size_t data_size, const void *in_buffer) {
	auto *header = static_cast<BambooHeader *>(header_ptr);

	// 1. 获取写锁
	if (!try_lock_write(header)) {
		return RC::ABORT;
	}

	// 2. 添加到写集
	WriteElement *w_elem = find_write(header);
	if (!w_elem) {
		void *local_copy = TxnMemoryPool::GetThreadLocalInstance().allocate(data_size);
		std::memcpy(local_copy, in_buffer, data_size);
		write_set_.push_back({header, local_copy, data_ptr, data_size, false, false});

		// 记录锁持有
		access_set_.push_back({header, LockType::WRITE, false});
	} else {
		std::memcpy(w_elem->new_data_ptr, in_buffer, data_size);
		w_elem->is_delete = false;
	}

	// Bamboo 理想情况应是 In-Place Update 配合 Undo Log。
	// 这里为了适配，我们在 Retire 或 Commit 时刷入数据。
	retire_impl(header_ptr);
	return RC::OK;
}

RC CC_BAMBOO::insert_impl(void *header_ptr, void *data_ptr, size_t data_size, const void *in_buffer) {
	auto *header = static_cast<BambooHeader *>(header_ptr);
	if (!try_lock_write(header)) return RC::ABORT;

	void *local_copy = TxnMemoryPool::GetThreadLocalInstance().allocate(data_size);
	std::memcpy(local_copy, in_buffer, data_size);
	write_set_.push_back({header, local_copy, data_ptr, data_size, true, false});
	access_set_.push_back({header, LockType::WRITE, false});
	retire_impl(header_ptr);
	return RC::OK;
}

RC CC_BAMBOO::delete_impl(void *header_ptr) {
	auto *header = static_cast<BambooHeader *>(header_ptr);
	if (!try_lock_write(header)) return RC::ABORT;

	WriteElement *w_elem = find_write(header);
	if (w_elem) {
		w_elem->is_delete = true;
	} else {
		write_set_.push_back({header, nullptr, nullptr, 0, false, true});
		access_set_.push_back({header, LockType::WRITE, false});
	}
	retire_impl(header_ptr);
	return RC::OK;
}

// -------------------------------------------------------
// Bamboo 特有：Retire
// -------------------------------------------------------
void CC_BAMBOO::retire_impl(void *header_ptr) {
	auto *header = static_cast<BambooHeader *>(header_ptr);

	// 找到我们持有的锁
	AccessElement *elem = find_lock(header);
	if (elem && elem->type == LockType::WRITE && !elem->is_retired) {
		uint64_t expected = header->lock_info.load();
		while (true) {
			if ((expected & TXN_ID_MASK) != txn_id_) break; // 异常

			uint64_t new_val = expected | RETIRED_BIT;
			if (header->lock_info.compare_exchange_weak(expected, new_val)) {
				elem->is_retired = true;

				// 【关键】：Retire 时必须将数据对其他事务可见
				WriteElement *w = find_write(header);
				if (w && !w->is_delete && w->new_data_ptr) {
					std::memcpy(w->db_data_ptr, w->new_data_ptr, w->data_size);
				}
				break;
			}
		}
	}
}

// -------------------------------------------------------
// 提交逻辑
// -------------------------------------------------------
bool CC_BAMBOO::commit() {
	// 1. 级联中止检查 (Cascading Abort Check)
	// 必须等待所有依赖的事务提交
	for (uint64_t dep_txn_id: commit_dependencies_) {
		while (true) {
			auto &helper = BambooHelper::GetInstance();

			if (helper.is_transaction_aborted(dep_txn_id)) {
				// 依赖的事务回滚了，我也必须回滚
				// abort();
				return false;
			}
			if (helper.is_transaction_committed(dep_txn_id)) {
				break; // 依赖解除
			}
			std::this_thread::yield(); // 等待依赖事务完成
		}
	}

	// 2. 将剩余的写集应用到数据库 (如果在 Retire 阶段没做的话)
	for (const auto &item: write_set_) {
		AccessElement *lock = find_lock(item.header);
		if (lock && !lock->is_retired) {
			if (item.is_delete) {
				item.header->mark_deleted();
			} else {
				std::memcpy(item.db_data_ptr, item.new_data_ptr, item.data_size);
				if (item.is_insert) item.header->tombstone_.store(false);
			}
		}
	}

	// 3. [Bamboo] 标记事务为 COMMITTED
	// 必须在释放锁之前设置，这样等待者唤醒后能看到正确状态
	BambooHelper::GetInstance().set_commit_status(txn_id_);

	// 4. 释放锁
	release_all_locks();

	// 5. 清理
	access_set_.clear();
	write_set_.clear();
	commit_dependencies_.clear();
	++commits_;
	return true;
}

// -------------------------------------------------------
// 辅助与锁操作实现
// -------------------------------------------------------
bool CC_BAMBOO::try_lock_write(BambooHeader *header) {
	uint64_t expected = header->lock_info.load(std::memory_order_relaxed);

	if ((expected & TXN_ID_MASK) == txn_id_) return true;

	if (expected != 0) return false;

	uint64_t new_val = WRITER_BIT | txn_id_;
	return header->lock_info.compare_exchange_strong(expected, new_val);
}

void CC_BAMBOO::release_all_locks() {
	for (const auto &elem: access_set_) {
		if (elem.type == LockType::WRITE) {
			elem.header->lock_info.store(0, std::memory_order_release);
		}
	}
}

CC_BAMBOO::AccessElement *CC_BAMBOO::find_lock(BambooHeader *header) {
	for (auto &elem: access_set_) {
		if (elem.header == header) return &elem;
	}
	return nullptr;
}

CC_BAMBOO::WriteElement *CC_BAMBOO::find_write(BambooHeader *header) {
	for (auto &elem: write_set_) {
		if (elem.header == header) return &elem;
	}
	return nullptr;
}

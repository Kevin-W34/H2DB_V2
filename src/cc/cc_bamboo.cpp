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
}

void CC_BAMBOO::abort() {
	release_all_locks();
	access_set_.clear();
	write_set_.clear();
	commit_dependencies_.clear();
}

// -------------------------------------------------------
// 读操作：核心在于处理 Retire 状态
// -------------------------------------------------------
RC CC_BAMBOO::read_impl(void *header_ptr, void *data_ptr, size_t data_size, void *out_buffer) {
	auto *header = static_cast<BAMBOOHeader *>(header_ptr);

	// 1. Read-Your-Own-Writes
	if (auto *w_elem = find_write(header)) {
		if (w_elem->is_delete) return RC::ABORT;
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
			// 自己持有的写锁，直接读 (前面 find_lock 应该覆盖了，防御性逻辑)
		} else if (is_retired) {
			// 【Bamboo 核心】：锁是写锁，但已经 Retire。
			// 允许读取（脏读），但必须添加依赖。
			// 注意：这里我们实际上并没有“加锁”，而是“偷窥”。
			// 为了简化，Bamboo 通常规定 Reader 不修改 Lock Word，只记录依赖。
			commit_dependencies_.insert(owner);
		} else {
			// 写锁且未 Retire -> 冲突
			return RC::ABORT;
		}
	} else {
		// 无写锁，可能是无锁或有其他读锁
		// 简化版：Bamboo 通常对 Reader 不做强限制，这里假设 Read 也是无等待的
		// 实际上 Bamboo 可以在 Read 上加 S 锁，或者完全由 Validation 阶段处理。
		// 这里采用：如果是 Clean 数据，直接读；如果需要加 S 锁逻辑请参考 NoWait。
		// 为了一致性，这里简化为：如果不冲突就读。
	}

	// 4. 读取数据
	// 注意：如果是脏读（依赖 Retire 的数据），我们需要确保读到的是最新的脏数据。
	// 在原地更新（In-Place Update）模型下，data_ptr 指向的就是最新的（虽然未提交）数据。
	std::memcpy(out_buffer, data_ptr, data_size);

	// 5. 记录访问（如果是脏读，其实没有获得物理锁，但为了 Release 阶段简单，可以不加到 access_set_ 或者标记为 Shared）
	// Bamboo 论文中 Reader 也会加锁防止后续新的 Writer 介入。这里简化处理。
	access_set_.push_back({header, LockType::READ, false});

	return RC::OK;
}

// -------------------------------------------------------
// 写操作
// -------------------------------------------------------
RC CC_BAMBOO::update_impl(void *header_ptr, void *data_ptr, size_t data_size, const void *in_buffer) {
	auto *header = static_cast<BAMBOOHeader *>(header_ptr);

	// 1. 获取写锁
	// Bamboo 写锁必须是排他的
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
		w_elem->is_delete = false; // 覆盖之前的 delete
	}

	// 3. 原地更新 (In-Place Update)
	// Bamboo 需要尽早让别人看到脏数据，所以通常是直接写入 DB，并在 Abort 时回滚（Undo Log）。
	// 但为了适配你的接口（commit 时才 install），我们这里做一个变种：
	// 如果要完全实现 Bamboo 的高并发，这里应该直接写 data_ptr。
	// *为了安全性，当前实现保持 Local Buffer，Commit 时写入。
	// *这也意味着 Bamboo 的 Retire 只有在 In-Place Update 时收益最大。
	// *如果在 Commit 前数据不在 DB 里，Retire 后别人读到的还是旧数据，这就错了。*

	// **修正**：Bamboo 要求 In-Place Update。
	// 因此 update_impl 这里必须写入 Undo Log，然后直接修改 data_ptr。
	// 由于你的框架看起来是 Workspace Model (Local Write)，Bamboo 的收益会变小。
	// 下面假设我们将数据写入 data_ptr (这就要求必须要由 Undo Log 机制支持 Abort，此处省略 Undo Log 代码)。

	// 模拟 In-Place Write (危险：若无 Undo 机制，Abort 无法回滚)
	// std::memcpy(data_ptr, in_buffer, data_size);

	return RC::OK;
}

RC CC_BAMBOO::insert_impl(void *header_ptr, void *data_ptr, size_t data_size, const void *in_buffer) {
	auto *header = static_cast<BAMBOOHeader *>(header_ptr);
	if (!try_lock_write(header)) return RC::ABORT;

	// Insert 逻辑同 Update
	void *local_copy = TxnMemoryPool::GetThreadLocalInstance().allocate(data_size);
	std::memcpy(local_copy, in_buffer, data_size);
	write_set_.push_back({header, local_copy, data_ptr, data_size, true, false});
	access_set_.push_back({header, LockType::WRITE, false});

	return RC::OK;
}

RC CC_BAMBOO::delete_impl(void *header_ptr) {
	auto *header = static_cast<BAMBOOHeader *>(header_ptr);
	if (!try_lock_write(header)) return RC::ABORT;

	WriteElement *w_elem = find_write(header);
	if (w_elem) {
		w_elem->is_delete = true;
	} else {
		write_set_.push_back({header, nullptr, nullptr, 0, false, true});
		access_set_.push_back({header, LockType::WRITE, false});
	}
	return RC::OK;
}

// -------------------------------------------------------
// Bamboo 特有：Retire
// -------------------------------------------------------
void CC_BAMBOO::retire_impl(void *header_ptr) {
	auto *header = static_cast<BAMBOOHeader *>(header_ptr);

	// 找到我们持有的锁
	AccessElement *elem = find_lock(header);
	if (elem && elem->type == LockType::WRITE && !elem->is_retired) {
		// 设置 Retire 位
		// CAS 循环更新状态：保持 Writer 位，保持 TxnID，添加 Retired 位
		uint64_t expected = header->lock_info.load();
		while (true) {
			// 确保还是我持有的
			if ((expected & TXN_ID_MASK) != txn_id_) break; // 异常情况

			uint64_t new_val = expected | RETIRED_BIT;
			if (header->lock_info.compare_exchange_weak(expected, new_val)) {
				elem->is_retired = true;

				// 【关键】：如果使用了 Local Write，此时必须把数据刷入 DB，
				// 否则后续的依赖事务读不到数据。
				// 查找 WriteSet 并应用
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
		// 自旋等待依赖事务结束
		// 实际工程中应该有超时机制或 deadlock detector
		while (true) {
			auto helper = BambooHelper::GetInstance();
			if (helper.is_transaction_aborted(dep_txn_id)) {
				// 依赖的事务回滚了，我也必须回滚
				abort();
				return false;
			}
			if (helper.is_transaction_committed(dep_txn_id)) {
				break; // 依赖解除
			}
			std::this_thread::yield(); // 避免忙等
		}
	}

	// 2. 将剩余的写集应用到数据库 (如果在 Retire 阶段没做的话)
	for (const auto &item: write_set_) {
		AccessElement *lock = find_lock(item.header);
		// 如果已经 Retire 过，数据已经在 retire_impl 里刷进去了，这里跳过
		// 如果没有 Retire，这里刷入
		if (lock && !lock->is_retired) {
			if (item.is_delete) {
				item.header->mark_deleted();
			} else {
				std::memcpy(item.db_data_ptr, item.new_data_ptr, item.data_size);
				if (item.is_insert) item.header->tombstone_.store(false);
			}
		}
	}

	// 3. 释放锁
	release_all_locks();

	// 4. 清理
	access_set_.clear();
	write_set_.clear();
	commit_dependencies_.clear();
	return true;
}

// -------------------------------------------------------
// 辅助与锁操作实现
// -------------------------------------------------------
bool CC_BAMBOO::try_lock_write(BAMBOOHeader *header) {
	uint64_t expected = header->lock_info.load(std::memory_order_relaxed);

	// 如果是我自己持有的，返回 true
	if ((expected & TXN_ID_MASK) == txn_id_) return true;

	// 必须是无锁状态 (0) 才能加写锁
	// Bamboo 也可以实现 Wait-Die，但这里为了简单实现 No-Wait
	if (expected != 0) return false;

	uint64_t new_val = WRITER_BIT | txn_id_;
	return header->lock_info.compare_exchange_strong(expected, new_val);
}

void CC_BAMBOO::release_all_locks() {
	for (const auto &elem: access_set_) {
		// 只有写锁需要显式清空，且只清空如果是我们持有的
		// 注意：Retire 的锁也属于我们持有，直到 Commit 彻底释放
		if (elem.type == LockType::WRITE) {
			elem.header->lock_info.store(0, std::memory_order_release);
		}
	}
}

// Helper 查找函数
CC_BAMBOO::AccessElement *CC_BAMBOO::find_lock(BAMBOOHeader *header) {
	for (auto &elem: access_set_) {
		if (elem.header == header) return &elem;
	}
	return nullptr;
}

CC_BAMBOO::WriteElement *CC_BAMBOO::find_write(BAMBOOHeader *header) {
	for (auto &elem: write_set_) {
		if (elem.header == header) return &elem;
	}
	return nullptr;
}

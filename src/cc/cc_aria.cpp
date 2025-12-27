#include "cc_aria.h"

CC_ARIA::CC_ARIA(uint32_t thread_id, uint32_t thread_num, uint32_t batch_size)
	: CCManager(),
	  thread_id_(thread_id),
	  thread_num_(thread_num),
	  batch_size_(batch_size) {
	AriaHelper::GetInstance().Register(thread_id, this);
	// 预留空间，避免频繁 realloc
	auto *resource = TxnMemoryPool::GetThreadLocalInstance().get_resource();
	batch_txns_ = std::pmr::vector<AriaTransaction>(resource);
	batch_txns_.reserve(batch_size);
}

void CC_ARIA::begin() {
	// 1. 获取 Memory Resource
	auto *resource = TxnMemoryPool::GetThreadLocalInstance().get_resource();

	// 2. 如果是 Batch 的第一个事务，确保容器清空 (由 ProcessBatch 负责清理，这里主要为了安全性)
	// 但通常 begin 是在 ProcessBatch 之后被调用，或者在循环中调用。
	// 我们追加一个新的 Context

	// 计算当前事务在 Batch 中的逻辑 ID
	uint64_t global_tid = (static_cast<uint64_t>(thread_id_) << 32) | batch_txns_.size();

	// 构造事务上下文
	batch_txns_.emplace_back(resource);
	auto &txn = batch_txns_.back();
	txn.global_tid = global_tid;

	// 3. 设置当前操作指针
	current_txn_idx_ = batch_txns_.size() - 1;
	curr_read_set_ptr_ = &txn.read_set;
	curr_write_set_ptr_ = &txn.write_set;

	// 预留一些空间优化性能
	curr_read_set_ptr_->reserve(32);
	curr_write_set_ptr_->reserve(8);
}

bool CC_ARIA::commit() {
	// 1. 检查是否达到 Batch 大小
	if (batch_txns_.size() < batch_size_) {
		return true;
	}

	// 2. Batch 已满，触发 Aria 核心协议
	uint32_t committed_cnt = ProcessBatch();

	// 更新统计信息 (注意：这里是一次性更新整个 Batch 的统计)
	commits_ += committed_cnt;
	aborts_ += batch_size_ - committed_cnt;

	// 返回 true/false 此时对 Worker 来说意义变得模糊，
	// 因为这代表了一批事务的结果。通常返回 true 让循环继续即可。
	return true;
}

// --- Read/Write Impl: 使用 curr_ 指针 ---

RC CC_ARIA::read_impl(void *header_ptr, void *data_ptr, size_t data_size, void *out_buffer) {
	if (!curr_write_set_ptr_) return RC::ABORT;

	// 1. Read-your-own-writes (当前事务内)
	for (const auto &w: *curr_write_set_ptr_) {
		if (w.header == header_ptr) {
			if (w.is_delete) return RC::ABORT;
			std::memcpy(out_buffer, w.new_data_ptr, data_size);
			return RC::OK;
		}
	}
	// 2. Read from DB
	std::memcpy(out_buffer, data_ptr, data_size);
	// 3. Add to read set
	curr_read_set_ptr_->push_back(header_ptr);
	return RC::OK;
}

RC CC_ARIA::update_impl(void *header_ptr, void *data_ptr, size_t data_size, const void *in_buffer) {
	if (!curr_write_set_ptr_) return RC::ABORT;

	for (auto &w: *curr_write_set_ptr_) {
		if (w.header == header_ptr) {
			std::memcpy(w.new_data_ptr, in_buffer, data_size);
			w.is_delete = false;
			return RC::OK;
		}
	}
	// 注意：这里的内存分配必须在 Batch 结束前保持有效
	// 假设 Worker 遵守规则：Batch 结束前不 Reset Memory Pool
	void *local_copy = TxnMemoryPool::GetThreadLocalInstance().allocate(data_size);
	std::memcpy(local_copy, in_buffer, data_size);
	curr_write_set_ptr_->push_back({header_ptr, data_ptr, local_copy, data_size, false});
	return RC::OK;
}

RC CC_ARIA::insert_impl(void *header_ptr, void *data_ptr, size_t data_size, const void *in_buffer) {
	return update_impl(header_ptr, data_ptr, data_size, in_buffer);
}

RC CC_ARIA::delete_impl(void *header_ptr) {
	if (!curr_write_set_ptr_) return RC::ABORT;

	for (auto &w: *curr_write_set_ptr_) {
		if (w.header == header_ptr) {
			w.is_delete = true;
			return RC::OK;
		}
	}
	curr_write_set_ptr_->push_back({header_ptr, nullptr, nullptr, 0, true});
	return RC::OK;
}

// --- 核心: Batch 处理逻辑 ---

uint32_t CC_ARIA::ProcessBatch() {
	auto &manager = AriaHelper::GetInstance();
	int committed_count = 0;

	// Phase 1: Barrier & Reservation Construction
	manager.GlobalBarrier(thread_num_);

	// 并行构建 Reservation Table
	for (const auto &txn: batch_txns_) {
		for (const auto &w: txn.write_set) {
			manager.ReserveWrite(w.header, txn.global_tid);
		}
	}

	manager.GlobalBarrier(thread_num_);

	// Phase 2: Deterministic Validation (RAW Check)
	for (auto &txn: batch_txns_) {
		bool valid = true;
		for (void *read_key: txn.read_set) {
			if (manager.HasRAWDependency(read_key, txn.global_tid)) {
				valid = false;
				break;
			}
		}
		txn.committed = valid;
		if (valid) committed_count++;
	}

	manager.GlobalBarrier(thread_num_);

	// Phase 3: Write Phase (With WAW Check)
	// 规则：只有当没有 GlobalTID 更大 的事务写了同一个 Key，我才写真正的 DB
	// "更优胜者" 可能是：
	// 1. 同一线程内，Index 更大的事务
	// 2. ThreadID 更大的其他线程的事务

	const auto &registry = manager.GetRegistry();

	for (int i = 0; i < batch_txns_.size(); ++i) {
		auto &txn = batch_txns_[i];
		if (!txn.committed) continue;

		for (const auto &my_write: txn.write_set) {
			bool i_am_last_writer = true;

			// Check 1: 同线程内，是否有后面的事务覆盖了我？
			for (int k = i + 1; k < batch_txns_.size(); ++k) {
				if (batch_txns_[k].committed) {
					// 只有 Committed 的才算数
					for (const auto &future_w: batch_txns_[k].write_set) {
						if (future_w.header == my_write.header) {
							i_am_last_writer = false;
							break;
						}
					}
				}
				if (!i_am_last_writer) break;
			}
			if (!i_am_last_writer) continue; // 本线程后面有人写了，我不写

			// Check 2: 其他线程 (ThreadID > 我)，是否有事务覆盖了我？
			// 这是一个开销较大的检查，可以通过 ReservationTable 优化 (Reserve 时记录 writer list)
			// 但为了代码一致性，这里演示逻辑。
			// 优化提示: 可以在 ReserveWrite 时把 TID 列表存下来，这里直接查 list 即可

			// 简单实现: 扫描 ID > 我的所有线程
			for (uint32_t other_tid = thread_id_ + 1; other_tid < thread_num_; ++other_tid) {
				CC_ARIA *other_cc = registry[other_tid];
				// 必须访问 other_cc 的 batch_txns_，注意线程安全 (Barrier 保证只读)
				// 这里需要 CC_ARIA 暴露 batch_txns_ 给 friend 或者 public
				// 假设我们通过某种方式能访问 (在 .h 中可以加 friend class CC_ARIA)
				// 为简化代码，假设我们能获取:
				for (const auto &other_txn: other_cc->batch_txns_) {
					if (other_txn.committed) {
						for (const auto &ow: other_txn.write_set) {
							if (ow.header == my_write.header) {
								i_am_last_writer = false;
								goto check_done;
							}
						}
					}
				}
			}

		check_done:
			if (i_am_last_writer) {
				if (my_write.is_delete) {
					// Logic to delete
				} else {
					std::memcpy(my_write.db_data_ptr, my_write.new_data_ptr, my_write.data_size);
				}
			}
		}
	}

	// Phase 4: Cleanup
	manager.GlobalBarrier(thread_num_);

	if (thread_id_ == 0) {
		manager.ClearReservation();
	}

	manager.GlobalBarrier(thread_num_);

	// Reset local state for next batch
	batch_txns_.clear();
	curr_read_set_ptr_ = nullptr;
	curr_write_set_ptr_ = nullptr;

	return committed_count;
}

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
		for (void *read_key: txn.read_set) {
			manager.ReserveRead(read_key, txn.global_tid);
		}
	}

	manager.GlobalBarrier(thread_num_);

	// Phase 2: Deterministic Validation (Rule 2: WAW, RAW, WAR)
	for (auto &txn: batch_txns_) {
		bool has_waw = false;
		bool has_raw = false;
		bool has_war = false;

		// 1. Check WAW: Do I overwrite someone earlier? (My Writes vs Write Table)
		// 论文规则: if WAW(T, writes) -> Abort
		for (const auto &w : txn.write_set) {
			if (manager.HasDependency(w.header, txn.global_tid, AriaHelper::WRITE_TABLE)) {
				has_waw = true;
				break;
			}
		}

		if (has_waw) {
			txn.committed = false;
			continue; // Early abort
		}

		// 2. Check RAW: Do I read something written by someone earlier? (My Reads vs Write Table)
		for (void *read_key : txn.read_set) {
			if (manager.HasDependency(read_key, txn.global_tid, AriaHelper::WRITE_TABLE)) {
				has_raw = true;
				break;
			}
		}

		// 3. Check WAR: Do I overwrite something read by someone earlier? (My Writes vs Read Table)
		for (const auto &w : txn.write_set) {
			if (manager.HasDependency(w.header, txn.global_tid, AriaHelper::READ_TABLE)) {
				has_war = true;
				break;
			}
		}

		// Aria Reordering Rule 2:
		// Commit if NOT (WAW) AND NOT (RAW AND WAR)
		// 这里的逻辑变换为：允许 RAW 存在，只要不存在 WAR。
		// 如果既有 RAW 又有 WAR (形成依赖环)，则必须 Abort。
		if (has_raw && has_war) {
			txn.committed = false;
		} else {
			txn.committed = true;
			committed_count++;
		}
	}

	manager.GlobalBarrier(thread_num_);

	// Phase 3: Write Phase
	// 由于 Phase 2 已经通过 WAW 检查排除了同一 Key 的多重写冲突（只有最早的 TID 能存活），
	// 这里不再需要复杂的 "Last Writer" 检查，直接写入即可。
	for (auto &txn: batch_txns_) {
		if (!txn.committed) continue;

		for (auto &w: txn.write_set) {
			if (w.is_delete) {
				// Delete logic (skip for basic impl)
			} else {
				std::memcpy(w.db_data_ptr, w.new_data_ptr, w.data_size);
			}
		}
	}

	// Phase 4: Cleanup
	manager.GlobalBarrier(thread_num_);

	if (thread_id_ == 0) {
		// manager.ClearReservation(thread_id_, thread_num_);
		manager.ClearReservation();
	}

	manager.GlobalBarrier(thread_num_);

	// Reset local state
	batch_txns_.clear();
	curr_read_set_ptr_ = nullptr;
	curr_write_set_ptr_ = nullptr;

	return committed_count;
}

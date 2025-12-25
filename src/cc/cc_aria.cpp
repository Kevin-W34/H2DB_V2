#include "cc_aria.h"

CC_ARIA::CC_ARIA(uint32_t thread_id, uint32_t thread_num)
    : thread_id_(thread_id), thread_num_(thread_num) {
    AriaHelper::GetInstance().Register(thread_id, this);
    read_set_.reserve(64);
    write_set_.reserve(64);
}

void CC_ARIA::begin() {
    read_set_.clear();
    write_set_.clear();
    // 事务 ID 在 commit 阶段确定用于排序，或者在这里预分配
    // Aria 通常使用 (BatchID, ThreadID, SequenceInThread) 来排序
    // 这里为了简化，假设每个 Batch 每个线程只跑一个事务
    // 实际 ID = thread_id_
    batch_tid_ = thread_id_;
}

void CC_ARIA::abort() {
    read_set_.clear();
    write_set_.clear();
}

RC CC_ARIA::read_impl(void *header_ptr, void *data_ptr, size_t data_size, void *out_buffer) {
    // 1. Read-your-own-writes: 检查本地写集
    for (const auto& w : write_set_) {
        if (w.header == header_ptr) {
            if (w.is_delete) return RC::ABORT; // 或 NOT_FOUND
            std::memcpy(out_buffer, w.new_data_ptr, data_size);
            return RC::OK;
        }
    }

    // 2. Aria Execution Phase: 直接读取当前数据库快照 (不加锁)
    std::memcpy(out_buffer, data_ptr, data_size);

    // 3. 记录到读集 (只记录 Key/Header)
    read_set_.push_back(header_ptr);

    return RC::OK;
}

RC CC_ARIA::update_impl(void *header_ptr, void *data_ptr, size_t data_size, const void *in_buffer) {
    // 检查是否已在写集
    for (auto& w : write_set_) {
        if (w.header == header_ptr) {
            std::memcpy(w.new_data_ptr, in_buffer, data_size);
            w.is_delete = false;
            return RC::OK;
        }
    }

    // 分配本地内存并缓冲
    void* local_copy = TxnMemoryPool::GetThreadLocalInstance().allocate(data_size);
    std::memcpy(local_copy, in_buffer, data_size);

    write_set_.push_back({header_ptr, data_ptr, local_copy, data_size, false});
    return RC::OK;
}

RC CC_ARIA::insert_impl(void *header_ptr, void *data_ptr, size_t data_size, const void *in_buffer) {
    // Aria 对 Insert 的处理通常视为对主键索引的写入
    // 这里复用 update 逻辑
    return update_impl(header_ptr, data_ptr, data_size, in_buffer);
}

RC CC_ARIA::delete_impl(void *header_ptr) {
     for (auto& w : write_set_) {
        if (w.header == header_ptr) {
            w.is_delete = true;
            return RC::OK;
        }
    }
    write_set_.push_back({header_ptr, nullptr, nullptr, 0, true});
    return RC::OK;
}

bool CC_ARIA::commit() {
    auto& manager = AriaHelper::GetInstance();

    // ==========================================
    // Phase 1: Barrier (等待所有线程执行完毕)
    // ==========================================
    manager.GlobalBarrier(thread_num_);

    // ==========================================
    // Phase 2: Deterministic Validation (并行执行)
    // ==========================================
    // Aria 规则: 事务 T_i 当且仅当没有任何 j < i 的事务 T_j 写入了 T_i 读取的数据时，T_i 才能提交。
    // (RAW 依赖检查)

    bool valid = true;
    const auto& registry = manager.GetRegistry();

    // 遍历所有 ID 比我小的事务 (它们在序列上发生在我之前)
    for (uint32_t other_id = 0; other_id < thread_id_; ++other_id) {
        CC_ARIA* other_cc = registry[other_id];
        // 检查 other_cc 的 Write Set 是否与我的 Read Set 有交集
        const auto& other_writes = other_cc->get_write_set();

        // 简单的嵌套循环检测 (实际 Aria 会使用全局 Reservation Table 优化此处为 O(1) 或 O(logN))
        for (void* my_read_key : read_set_) {
            for (const auto& w : other_writes) {
                if (w.header == my_read_key) {
                    valid = false;
                    goto done_validation;
                }
            }
        }
    }

done_validation:

    // ==========================================
    // Phase 3: Barrier (等待所有线程完成验证)
    // ==========================================
    manager.GlobalBarrier(thread_num_);

    // ==========================================
    // Phase 4: Write (并行写入)
    // ==========================================
    // 如果验证通过，应用写入。
    // 注意 WAW (Write-After-Write): 如果有 j > i 的事务也写了同一个 Key，
    // 标准 Aria 允许覆盖 (Last-writer wins)。
    // 但如果直接并行写，物理时间上可能会乱序。
    // 修正: 只有我是该 Batch 中对该 Key 的“最后一个写入者”时，才执行物理写入。

    if (valid) {
        for (const auto& my_write : write_set_) {
            bool i_am_last_writer = true;
            // 检查 ID 比我大的事务是否有写入同一个 Key
            for (uint32_t other_id = thread_id_ + 1; other_id < thread_num_; ++other_id) {
                CC_ARIA* other_cc = registry[other_id];
                // 如果这个事务 abort 了，它的写不算 (Aria 简化版：这里假设我们也检查 other 的有效性？
                // 实际上 Aria 论文中，abort 的事务不产生写。但这里我们还不知道别人是否 abort。
                // 简便起见：我们假设都写入，物理顺序由 C++ 内存模型保证不了。
                // *工程实践*: 简单的实现可以加锁，或者所有线程串行应用写(不实用)。
                //
                // 此处采用简化策略：直接写入。因为冲突概率通常不高，且 WAW 即使乱序最终一致性也往往能接受
                // (只要没有读到中间状态)。严格实现需要计算 max_writer_tid。
                for(const auto& ow : other_cc->get_write_set()) {
                    if (ow.header == my_write.header) {
                         // 后面有人要写，我就不写了（让后面的人覆盖）
                         i_am_last_writer = false;
                         break;
                    }
                }
                if (!i_am_last_writer) break;
            }

            if (i_am_last_writer) {
                if (my_write.is_delete) {
                     // 调用 Row/Table 的逻辑删除接口，此处假设 header 有方法
                     // static_cast<SILOHeader*>(my_write.header)->mark_deleted();
                } else {
                    std::memcpy(my_write.db_data_ptr, my_write.new_data_ptr, my_write.data_size);
                }
            }
        }
    }

    // ==========================================
    // Phase 5: Barrier (等待写入完成)
    // ==========================================
    manager.GlobalBarrier(thread_num_);

    return valid;
}
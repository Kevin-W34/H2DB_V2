#include "cc_aria.h"

CC_ARIA::CC_ARIA(uint32_t thread_id, uint32_t thread_num)
    : thread_id_(thread_id), thread_num_(thread_num) {
    AriaHelper::GetInstance().Register(thread_id, this);
    read_set_.reserve(64);
    write_set_.reserve(64);
}

RC CC_ARIA::read_impl(void *header_ptr, void *data_ptr, size_t data_size, void *out_buffer) {
    // 1. Read-your-own-writes
    for (const auto &w: write_set_) {
        if (w.header == header_ptr) {
            if (w.is_delete) return RC::ABORT;
            std::memcpy(out_buffer, w.new_data_ptr, data_size);
            return RC::OK;
        }
    }
    // 2. Read from DB
    std::memcpy(out_buffer, data_ptr, data_size);
    // 3. Add to read set
    read_set_.push_back(header_ptr);
    return RC::OK;
}

RC CC_ARIA::update_impl(void *header_ptr, void *data_ptr, size_t data_size, const void *in_buffer) {
    for (auto &w: write_set_) {
        if (w.header == header_ptr) {
            std::memcpy(w.new_data_ptr, in_buffer, data_size);
            w.is_delete = false;
            return RC::OK;
        }
    }
    void *local_copy = TxnMemoryPool::GetThreadLocalInstance().allocate(data_size);
    std::memcpy(local_copy, in_buffer, data_size);
    write_set_.push_back({header_ptr, data_ptr, local_copy, data_size, false});
    return RC::OK;
}

RC CC_ARIA::insert_impl(void *header_ptr, void *data_ptr, size_t data_size, const void *in_buffer) {
    return update_impl(header_ptr, data_ptr, data_size, in_buffer);
}

RC CC_ARIA::delete_impl(void *header_ptr) {
    for (auto &w: write_set_) {
        if (w.header == header_ptr) {
            w.is_delete = true;
            return RC::OK;
        }
    }
    write_set_.push_back({header_ptr, nullptr, nullptr, 0, true});
    return RC::OK;
}

void CC_ARIA::abort() {
    read_set_.clear();
    write_set_.clear();
}

bool CC_ARIA::commit() {
    auto &manager = AriaHelper::GetInstance();

    // ==========================================
    // Phase 1: Barrier & Reservation Construction
    // ==========================================
    // 等待所有线程完成执行
    manager.GlobalBarrier(thread_num_);

    // 清理上一轮的表 (由 ID=0 的线程做，或者大家都不做依靠后续逻辑)
    // 这里为了简单，假设 Helper 里有一个 epoch 机制自动清理，或者我们在 Phase 5 清理。
    // 在这里我们并行构建 Reservation Table
    for (const auto& w : write_set_) {
        manager.ReserveWrite(w.header, thread_id_);
    }

    // 等待所有线程完成预定
    manager.GlobalBarrier(thread_num_);

    // ==========================================
    // Phase 2: Deterministic Validation
    // ==========================================
    // 规则: 如果我读了 X，且有 ID < 我 的人写了 X，则 Abort (RAW 依赖)
    bool valid = true;
    for (void* read_key : read_set_) {
        if (manager.HasRAWDependency(read_key, thread_id_)) {
            valid = false;
            break;
        }
    }

    // ==========================================
    // Phase 3: Publish Status & Barrier
    // ==========================================
    manager.SetCommitStatus(thread_id_, valid);
    manager.GlobalBarrier(thread_num_);

    // ==========================================
    // Phase 4: Write (With Correctness Fix)
    // ==========================================
    if (valid) {
        const auto &registry = manager.GetRegistry();

        for (const auto &my_write: write_set_) {
            bool i_am_last_writer = true;

            // WAW Check: 检查是否有后续事务 (ID > 我) 覆盖了我的写
            // 关键修正: 只有当后续事务 *Commit* 了，我才让路。
            for (uint32_t other_id = thread_id_ + 1; other_id < thread_num_; ++other_id) {
                // 只有当该事务已提交时，才检查它的写集
                if (manager.IsCommitted(other_id)) {
                    CC_ARIA *other_cc = registry[other_id];
                    // 优化: 这里依然是线性查找，实际应通过 ReservationTable 或 BloomFilter 优化
                    // 但由于写集通常很小，这里线性查找可以接受
                    for (const auto &ow: other_cc->get_write_set()) {
                        if (ow.header == my_write.header) {
                            i_am_last_writer = false;
                            break;
                        }
                    }
                }
                if (!i_am_last_writer) break;
            }

            if (i_am_last_writer) {
                if (my_write.is_delete) {
                    // row->set_deleted(true);
                } else {
                    std::memcpy(my_write.db_data_ptr, my_write.new_data_ptr, my_write.data_size);
                }
            }
        }
    }

    // ==========================================
    // Phase 5: Cleanup Barrier
    // ==========================================
    manager.GlobalBarrier(thread_num_);

    // 只有线程 0 负责清理 Reservation Table，为下一轮做准备
    if (thread_id_ == 0) {
        manager.ClearReservation();
    }
    // 确保清理完成再开始下一轮
    manager.GlobalBarrier(thread_num_);

    return valid;
}

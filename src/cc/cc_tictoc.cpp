#include "cc_tictoc.h"

RC CC_TICTOC::read_impl(void *header_ptr, void *data_ptr, size_t data_size, void *out_buffer) {
    auto *header = static_cast<TICTOCHeader *>(header_ptr);

    // 1. 检查 Write Set (Read-your-own-writes)
    for (const auto &w: write_set_) {
        if (w.header == header) {
            if (w.type == WriteType::DELETE) return RC::ABORT;
            std::memcpy(out_buffer, w.new_data_ptr, data_size);
            return RC::OK;
        }
    }

    // 2. 乐观读取循环
    uint64_t wts1, rts1, wts2;
    // TicToc 允许读取时进行重试直到一致
    const int max_retries = 10;
    int tries = 0;

    do {
        if (++tries > max_retries) return RC::ABORT;

        wts1 = header->get_raw_wts();
        // 检查是否被锁
        if (wts1 & TICTOCHeader::LOCK_BIT) {
            return RC::ABORT;
        }

        rts1 = header->get_rts();

        // 读取数据
        std::memcpy(out_buffer, data_ptr, data_size);

        // 检查 Tombstone
        if (header->is_deleted()) {
             return RC::ABORT;
        }

        std::atomic_thread_fence(std::memory_order_acquire);
        wts2 = header->get_raw_wts();

    } while (wts1 != wts2);

    // 3. 加入读集
    // 注意：TicToc 记录的是读取时观察到的 wts 和 rts
    read_set_.push_back({header, TICTOCHeader::extract_wts(wts1), rts1});
    return RC::OK;
}

RC CC_TICTOC::update_impl(void *header_ptr, void *data_ptr, size_t data_size, const void *in_buffer) {
    auto *header = static_cast<TICTOCHeader *>(header_ptr);
    for (auto &item: write_set_) {
        if (item.header == header) {
            std::memcpy(item.new_data_ptr, in_buffer, data_size);
            return RC::OK;
        }
    }
    void *local_copy = TxnMemoryPool::GetThreadLocalInstance().allocate(data_size);
    std::memcpy(local_copy, in_buffer, data_size);
    write_set_.push_back({header, local_copy, data_ptr, data_size, WriteType::UPDATE});
    return RC::OK;
}

RC CC_TICTOC::insert_impl(void *header_ptr, void *data_ptr, size_t data_size, const void *in_buffer) {
    auto *header = static_cast<TICTOCHeader *>(header_ptr);
    for (auto &item: write_set_) {
        if (item.header == header) {
            std::memcpy(item.new_data_ptr, in_buffer, data_size);
            item.type = WriteType::INSERT;
            return RC::OK;
        }
    }
    void *local_copy = TxnMemoryPool::GetThreadLocalInstance().allocate(data_size);
    std::memcpy(local_copy, in_buffer, data_size);
    write_set_.push_back({header, local_copy, data_ptr, data_size, WriteType::INSERT});
    return RC::OK;
}

RC CC_TICTOC::delete_impl(void *header_ptr) {
    auto *header = static_cast<TICTOCHeader *>(header_ptr);
    for (auto &item: write_set_) {
        if (item.header == header) {
            item.type = WriteType::DELETE;
            return RC::OK;
        }
    }
    write_set_.push_back({header, nullptr, nullptr, 0, WriteType::DELETE});
    return RC::OK;
}

bool CC_TICTOC::commit() {
    // 1. 排序写集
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

    std::atomic_thread_fence(std::memory_order_seq_cst);

    // 3. 计算 Commit TS
    uint64_t commit_ts = 0;
    // 3.1 必须大于读集中所有的 wts
    for (const auto &r: read_set_) {
        commit_ts = std::max(commit_ts, r.wts);
    }
    // 3.2 必须大于写集中所有的 wts (模拟时钟推进)
    for (const auto &w: write_set_) {
        commit_ts = std::max(commit_ts, w.header->get_wts());
    }
    // TicToc 逻辑：commit_ts 至少为 max_observed_ts + 1
    commit_ts += 1;

    // 4. 验证读集 (Phase 2)
    bool validation_passed = true;
    for (auto &r: read_set_) {
        // 读取当前 WTS 和 RTS
        uint64_t curr_raw_wts = r.header->get_raw_wts();
        uint64_t curr_wts = TICTOCHeader::extract_wts(curr_raw_wts);

        // 4.1 WTS 必须一致
        if (curr_wts != r.wts) {
            // 除非是自己锁定的
            bool locked_by_me = false;
            if (curr_raw_wts & TICTOCHeader::LOCK_BIT) {
                // 检查是否在写集
                for (const auto &w: write_set_) {
                    if (w.header == r.header) {
                        locked_by_me = true;
                        break;
                    }
                }
            }
            if (!locked_by_me) {
                validation_passed = false;
                break;
            }
        }

        // 4.2 检查是否被他人锁定
        if ((curr_raw_wts & TICTOCHeader::LOCK_BIT)) {
             bool locked_by_me = false;
             for(const auto& w : write_set_) {
                 if(w.header == r.header) { locked_by_me = true; break; }
             }
             if(!locked_by_me) {
                 validation_passed = false;
                 break;
             }
        }

        // 4.3 检查 RTS 有效性并尝试扩展
        uint64_t curr_rts = r.header->get_rts();
        if (curr_rts < commit_ts) {
            // RTS 太旧，尝试更新 RTS 到 commit_ts (扩展有效期)
            // 注意：我们必须确保在更新 RTS 期间 WTS 没有改变
            uint64_t check_wts_before = r.header->get_wts();
            if (check_wts_before != r.wts) {
                validation_passed = false;
                break;
            }

            // 尝试 CAS 更新 RTS
            // 实际上 TicToc 论文中可以只做原子 max 更新
            r.header->update_rts(commit_ts);

            // 再次检查 WTS 是否改变 (防止更新 RTS 期间发生了写)
            uint64_t check_wts_after = r.header->get_wts();
             if (check_wts_after != r.wts) {
                validation_passed = false;
                break;
            }
        }
    }

    if (!validation_passed) {
        unlock_write_set(nullptr); // nullptr 表示解锁所有持锁对象
        return false;
    }

    // 5. 写入并解锁 (Phase 3)
    for (const auto &item: write_set_) {
        if (item.type == WriteType::DELETE) {
            item.header->mark_deleted();
        } else {
            std::memcpy(item.db_data_ptr, item.new_data_ptr, item.data_size);
            item.header->unmark_deleted();
        }

        // 更新 RTS：写操作不仅更新了版本，也相当于一次读取（或隐含了该版本在 commit_ts 有效）
        // TicToc 通常将写的 RTS 设置为 commit_ts
        item.header->update_rts(commit_ts);

        // 解锁并更新 WTS
        item.header->unlock(commit_ts);
    }

    ++commits_;
    return true;
}
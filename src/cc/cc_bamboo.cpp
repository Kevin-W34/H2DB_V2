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

    txn_id_ = BambooHelper::GetInstance().get_txn_id();
    BambooHelper::GetInstance().register_txn(txn_id_);
}

void CC_BAMBOO::abort() {
    BambooHelper::GetInstance().set_abort_status(txn_id_);

    // [Fix] Undo Logic: 回滚已经 Apply 到全局 DB 的数据
    for (auto &item : write_set_) {
        if (item.is_applied) {
            // 恢复 Update
            if (!item.is_insert && !item.is_delete && item.old_data_ptr) {
                std::memcpy(item.db_data_ptr, item.old_data_ptr, item.data_size);
            }
            // 回滚 Insert (恢复 Tombstone)
            else if (item.is_insert) {
                // 假设 BambooHeader 有 tombstone_ 且 true 表示被删除/未生效
                item.header->tombstone_.store(true, std::memory_order_release);
            }
            // 回滚 Delete (取消删除标记)
            else if (item.is_delete) {
                // 假设 BambooHeader 提供了 unmark_deleted 或直接操作
                // 这里假设 unmark_deleted() 存在，或者我们需要手动清除 delete bit
                // item.header->unmark_deleted();
                // 如果没有 unmark 接口，通常是反向操作 mark_deleted 的逻辑
                 item.header->tombstone_.store(false, std::memory_order_release);
            }
        }
    }

    release_all_locks();

    access_set_.clear();
    write_set_.clear();
    commit_dependencies_.clear();
    ++aborts_;
}

// -------------------------------------------------------
// 读操作：增加 Spin Wait 和 乐观校验
// -------------------------------------------------------
RC CC_BAMBOO::read_impl(void *header_ptr, void *data_ptr, size_t data_size, void *out_buffer) {
    auto *header = static_cast<BambooHeader *>(header_ptr);

    // 1. Read-Your-Own-Writes
    if (auto *w_elem = find_write(header)) {
        if (w_elem->is_delete) return RC::ABORT;
        std::memcpy(out_buffer, w_elem->new_data_ptr, data_size);
        return RC::OK;
    }

    // 2. 检查本地是否已有锁
    if (find_lock(header)) {
        if (header->is_deleted()) return RC::ABORT;
        std::memcpy(out_buffer, data_ptr, data_size);
        return RC::OK;
    }

    // 3. [Fix] 乐观读循环
    // 允许读取：(无锁) OR (有锁 && Retired)
    // 拒绝读取：(有锁 && Active && Not Self)
    uint64_t v1, v2;
    int retries = 0;

    while (true) {
        v1 = header->lock_info.load(std::memory_order_acquire);
        uint64_t owner = v1 & TXN_ID_MASK;
        bool is_writer = v1 & WRITER_BIT;
        bool is_retired = v1 & RETIRED_BIT;

        // 情况 A: 活跃写锁 (Conflict)
        if (is_writer && !is_retired) {
            if (owner == txn_id_) {
                // 自己持有的锁，应该在 step 2 捕获，这里防御性处理
                std::memcpy(out_buffer, data_ptr, data_size);
                return RC::OK;
            }
            // 自旋等待
            if (retries++ < SPIN_LIMIT) {
                _mm_pause();
                continue;
            }
            return RC::ABORT; // 超时中止
        }

        // 情况 B: Retired 写锁 (Dirty Read with Dependency)
        if (is_writer && is_retired) {
            commit_dependencies_.insert(owner);
        }

        // 4. 执行读取 (Optimistic Read)
        std::memcpy(out_buffer, data_ptr, data_size);

        // 5. 校验锁状态未变 (防止读取过程中发生 torn write)
        std::atomic_thread_fence(std::memory_order_acquire);
        v2 = header->lock_info.load(std::memory_order_acquire);

        if (v1 != v2) {
            // 锁状态发生变化，数据可能不一致，重试
            // 如果 v2 变成了 Retired，也许我们可以重用，但简单起见 retry
            if (retries++ < SPIN_LIMIT) continue;
            return RC::ABORT;
        }

        // 读取成功
        break;
    }

    // 6. 记录访问 (用于 commit 阶段验证，或者仅仅保持 read set 语义)
    access_set_.push_back({header, LockType::READ, false});
    return RC::OK;
}

// -------------------------------------------------------
// 写操作：分配 Undo Buffer
// -------------------------------------------------------
RC CC_BAMBOO::update_impl(void *header_ptr, void *data_ptr, size_t data_size, const void *in_buffer) {
    auto *header = static_cast<BambooHeader *>(header_ptr);

    if (!try_lock_write(header)) return RC::ABORT;

    WriteElement *w_elem = find_write(header);
    if (!w_elem) {
        auto &pool = TxnMemoryPool::GetThreadLocalInstance();
        void *local_copy = pool.allocate(data_size);
        void *undo_copy = pool.allocate(data_size); // [Fix] 分配 undo buffer

        std::memcpy(local_copy, in_buffer, data_size);
        // db_data_ptr 暂不修改，wait for retire/commit
        write_set_.push_back({header, local_copy, data_ptr, undo_copy, data_size, false, false, false});
        access_set_.push_back({header, LockType::WRITE, false});
    } else {
        std::memcpy(w_elem->new_data_ptr, in_buffer, data_size);
        w_elem->is_delete = false;
    }

    retire_impl(header_ptr);
    return RC::OK;
}

RC CC_BAMBOO::insert_impl(void *header_ptr, void *data_ptr, size_t data_size, const void *in_buffer) {
    auto *header = static_cast<BambooHeader *>(header_ptr);
    if (!try_lock_write(header)) return RC::ABORT;

    auto &pool = TxnMemoryPool::GetThreadLocalInstance();
    void *local_copy = pool.allocate(data_size);
    // Insert 不需要 undo data，但为了结构一致性可以置空或分配
    write_set_.push_back({header, local_copy, data_ptr, nullptr, data_size, true, false, false});
    std::memcpy(local_copy, in_buffer, data_size);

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
        // Delete 同样不需要 full undo data，只需要恢复 flag
        write_set_.push_back({header, nullptr, nullptr, nullptr, 0, false, true, false});
        access_set_.push_back({header, LockType::WRITE, false});
    }
    retire_impl(header_ptr);
    return RC::OK;
}

// -------------------------------------------------------
// Retire: 核心修复
// -------------------------------------------------------
void CC_BAMBOO::retire_impl(void *header_ptr) {
    auto *header = static_cast<BambooHeader *>(header_ptr);

    // 必须确保我们拥有锁，并且还未 Retire
    AccessElement *elem = find_lock(header);
    WriteElement *w_elem = find_write(header);

    if (elem && elem->type == LockType::WRITE && !elem->is_retired) {
        // [Fix] 1. 先进行 In-Place Update (Dirty Write)
        // 只有 Update 操作需要备份数据，Insert/Delete 操作元数据
        if (w_elem && !w_elem->is_applied) {
            if (w_elem->is_delete) {
                header->mark_deleted();
            }
            else if (w_elem->is_insert) {
                 // Insert 通常不需要覆盖旧数据，只是写入新位置并激活
                 std::memcpy(w_elem->db_data_ptr, w_elem->new_data_ptr, w_elem->data_size);
                 // tombstone 翻转通常在 lock bit 修改后或者此时做
                 // Bamboo 中 insert 可见性受锁控制，这里只是填数据
            }
            else if (w_elem->new_data_ptr) {
                // UPDATE: 必须备份!
                std::memcpy(w_elem->old_data_ptr, w_elem->db_data_ptr, w_elem->data_size);
                std::memcpy(w_elem->db_data_ptr, w_elem->new_data_ptr, w_elem->data_size);
            }
            w_elem->is_applied = true; // 标记已写入全局内存
        }

        // [Fix] 2. 确保内存写入对其他核心可见
        std::atomic_thread_fence(std::memory_order_release);

        // [Fix] 3. 最后修改 Header 状态为 RETIRED
        // CAS 循环确保正确设置位
        uint64_t expected = header->lock_info.load(std::memory_order_relaxed);
        while (true) {
            if ((expected & TXN_ID_MASK) != txn_id_) break; // Should not happen

            uint64_t new_val = expected | RETIRED_BIT;
            if (header->lock_info.compare_exchange_weak(expected, new_val, std::memory_order_release)) {
                elem->is_retired = true;
                break;
            }
        }
    }
}

// -------------------------------------------------------
// 提交逻辑
// -------------------------------------------------------
bool CC_BAMBOO::commit() {
    // 1. 等待依赖 (Cascading Wait)
    for (uint64_t dep_txn_id: commit_dependencies_) {
        while (true) {
            auto &helper = BambooHelper::GetInstance();
            if (helper.is_transaction_aborted(dep_txn_id)) {
                return false; // 级联中止
            }
            if (helper.is_transaction_committed(dep_txn_id)) {
                break;
            }
            _mm_pause(); // Yield or Pause
        }
    }

    // 2. 剩余的 Write Set 应用 (如果在 Retire 阶段没做)
    // 理论上 Bamboo 鼓励尽早 Retire，但可能有些没触发 Retire
    for (auto &item: write_set_) {
        if (!item.is_applied) {
            AccessElement *lock = find_lock(item.header);
            if (lock && !lock->is_retired) {
                // 标准的 2PL 提交时写入
                if (item.is_delete) {
                    item.header->mark_deleted();
                } else if (item.is_insert) {
                     item.header->tombstone_.store(false, std::memory_order_release);
                } else {
                    std::memcpy(item.db_data_ptr, item.new_data_ptr, item.data_size);
                }
            }
        } else {
            // 如果已经是 Insert 且 applied，确保 tombstone 正确 (生效)
            if (item.is_insert) {
                 item.header->tombstone_.store(false, std::memory_order_release);
            }
        }
    }

    // 3. 设置状态为 COMMITTED
    BambooHelper::GetInstance().set_commit_status(txn_id_);

    // 4. 释放锁
    release_all_locks();

    access_set_.clear();
    write_set_.clear();
    commit_dependencies_.clear();
    ++commits_;
    return true;
}

// -------------------------------------------------------
// 辅助函数
// -------------------------------------------------------
bool CC_BAMBOO::try_lock_write(BambooHeader *header) {
    // [Fix] Spin Wait for write lock
    int retries = 0;
    while (true) {
        uint64_t expected = header->lock_info.load(std::memory_order_relaxed);

        // 如果已经是自己的锁
        if ((expected & TXN_ID_MASK) == txn_id_) return true;

        // 如果被别人持有 (Writer bit set)
        if (expected & WRITER_BIT) {
            if (retries++ < SPIN_LIMIT) {
                _mm_pause();
                continue;
            }
            return false; // Lock busy
        }

        // 尝试获取锁
        uint64_t new_val = WRITER_BIT | txn_id_;
        if (header->lock_info.compare_exchange_strong(expected, new_val, std::memory_order_acq_rel)) {
            return true;
        }
        // CAS failed, retry loop
    }
}

void CC_BAMBOO::release_all_locks() {
    for (const auto &elem: access_set_) {
        if (elem.type == LockType::WRITE) {
            // 直接清零释放 (Unlock)
            // 注意：不应该修改 Tombstone，只清锁位
            // 但这里 lock_info 存储的是 owner + bits，直接置 0 表示无锁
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
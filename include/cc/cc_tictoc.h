#pragma once

#ifndef CC_TICTOC_H
#define CC_TICTOC_H


#include <vector>
#include <algorithm>
#include <condition_variable>
#include <oneapi/tbb/concurrent_hash_map.h>

#include "../../data/cc_config.h"
#include "cc_headers.h"
#include "cc_manager.h"
#include "row.h" // 包含 RowHandle

class CC_TICTOC : public CCManager {
public:
    CC_TICTOC() : CCManager() {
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
        ++aborts_;
    }

    // =========================================================
    // 读写接口
    // =========================================================
    RC read_impl(void *header_ptr, void *data_ptr, size_t data_size, void *out_buffer) override;

    RC update_impl(void *header_ptr, void *data_ptr, size_t data_size, const void *in_buffer) override;

    RC insert_impl(void *header_ptr, void *data_ptr, size_t data_size, const void *in_buffer) override;

    RC delete_impl(void *header_ptr) override;

    // =========================================================
    // 提交逻辑
    // =========================================================
    bool commit() override;

private:
    struct ReadElement {
        TICTOCHeader *header;
        uint64_t wts;
        uint64_t rts;
    };

    enum class WriteType { UPDATE, INSERT, DELETE };

    struct WriteElement {
        TICTOCHeader *header;
        void *new_data_ptr;
        void *db_data_ptr;
        size_t data_size;
        WriteType type;
    };

    std::pmr::vector<ReadElement> read_set_;
    std::pmr::vector<WriteElement> write_set_;

    void unlock_write_set(TICTOCHeader *stop_at) {
        for (const auto &item: write_set_) {
            if (item.header == stop_at) break;
            // 解锁时保持原 WTS 不变（因为是 Abort）
            // 但需要清除锁位
            uint64_t raw = item.header->get_raw_wts();
            item.header->wts_.store(raw & (~TICTOCHeader::LOCK_BIT), std::memory_order_release);
        }
    }
};

#endif //CC_TICTOC_H
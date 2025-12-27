#pragma once

#ifndef CC_MANAGER_H
#define CC_MANAGER_H

#include "../../data/cc_config.h"
#include "memory_pool.h"
#include "row.h"

class CCManager {
public:
	CCManager() = default;

	virtual ~CCManager() = default;

	void set_txn_id(const uint64_t txn_id) { txn_id_ = txn_id; }
	uint64_t get_txn_id() const { return txn_id_; }
	uint64_t get_commit() const { return commits_; }
	uint64_t get_abort() const { return aborts_; }
	virtual bool should_reset_memory() { return true; }

	// ==========================
	// 事务生命周期接口
	// ==========================
	virtual void begin() = 0;

	virtual bool commit() = 0;

	virtual void abort() = 0;

	// ==========================
	// 数据访问接口 (底层虚函数)
	// ==========================
	// 参数说明：
	// header_ptr: 指向 Row Header 的指针 (void* 实现多态)
	// data_ptr: 指向 Row Body 的指针
	// data_size: 数据大小
	// out_buffer: 读操作的目标缓冲区 / 写操作的源数据

	virtual RC read_impl(void *header_ptr, void *data_ptr, size_t data_size, void *out_buffer) = 0;

	virtual RC update_impl(void *header_ptr, void *data_ptr, size_t data_size, const void *in_buffer) = 0;

	virtual RC insert_impl(void *header_ptr, void *data_ptr, size_t data_size, const void *in_buffer) = 0;

	virtual RC delete_impl(void *header_ptr) = 0;

	// ==========================
	// 模板辅助函数 (供 Worker 调用)
	// ==========================
	// 这里的 HeaderPolicy 是为了适配 RowHandle 的类型，但在调用虚函数时会被擦除为 void*

	template<typename HeaderPolicy, typename SchemaType>
	RC read(RowHandle<HeaderPolicy> handle, SchemaType &out_data) {
		return read_impl(handle.header(), handle.template body<SchemaType>(), sizeof(SchemaType), &out_data);
	}

	template<typename HeaderPolicy, typename SchemaType>
	RC update(RowHandle<HeaderPolicy> handle, const SchemaType &in_data) {
		return update_impl(handle.header(), handle.template body<SchemaType>(), sizeof(SchemaType), &in_data);
	}

	template<typename HeaderPolicy, typename SchemaType>
	RC insert(RowHandle<HeaderPolicy> handle, const SchemaType &in_data) {
		return insert_impl(handle.header(), handle.template body<SchemaType>(), sizeof(SchemaType), &in_data);
	}

protected:
	uint64_t txn_id_{0};
	uint64_t commits_{0};
	uint64_t aborts_{0};
};


#endif //CC_MANAGER_H

#pragma once

#ifndef ROW_H
#define ROW_H

#include <atomic>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include "memory_pool.h" // 引入你的内存池

template<typename HeaderPolicy>
class RowHandle {
public:
	// 从原始指针构造
	explicit RowHandle(void *raw_ptr)
		: raw_ptr_(static_cast<char *>(raw_ptr)) {
	}

	// 获取 Header (强类型)
	HeaderPolicy *header() const {
		return reinterpret_cast<HeaderPolicy *>(raw_ptr_);
	}

	// 获取 Body (业务数据)
	template<typename SchemaType>
	SchemaType *body() const {
		// 自动根据 HeaderType 的大小计算偏移量
		// 此时编译器会优化为常数偏移，零开销
		return reinterpret_cast<SchemaType *>(raw_ptr_ + sizeof(HeaderPolicy));
	}

	// 获取原始指针
	void *raw() const { return raw_ptr_; }

private:
	char *raw_ptr_;
};

#endif //ROW_H

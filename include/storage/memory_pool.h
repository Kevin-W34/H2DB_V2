#pragma once

#ifndef MEMORY_PLL_H
#define MEMORY_PLL_H

#include <memory_resource>
#include <vector>
#include <array>
#include <cstddef>
#include <new>
#include <mutex>
#include <list>
#include <utility>

// ==========================================
// 1. 全局系统内存池 (用于 Table, Index 存储)
// ==========================================
class GlobalMemoryPool {
public:
	GlobalMemoryPool(const GlobalMemoryPool &) = delete;

	GlobalMemoryPool &operator=(const GlobalMemoryPool &) = delete;

	// 获取全局单例
	static GlobalMemoryPool &GetInstance() {
		// C++11 Magic Static: 保证线程安全的单例初始化
		static GlobalMemoryPool instance;
		return instance;
	}

	// 分配内存 (线程安全)
	// 内部有锁，但 synchronized_pool_resource 做了极佳的优化
	void *allocate(size_t bytes, size_t alignment = 16) {
		return resource_.allocate(bytes, alignment);
	}

	// 释放内存 (支持回收复用)
	// 表数据删除时必须调用此接口
	void deallocate(void *p, size_t bytes, size_t alignment = 16) {
		resource_.deallocate(p, bytes, alignment);
	}

	// 获取底层资源句柄 (供 std::pmr::vector 使用)
	std::pmr::memory_resource *get_resource() {
		return &resource_;
	}

	// 辅助：构造对象
	template<typename T, typename... Args>
	T *new_object(Args &&... args) {
		void *ptr = allocate(sizeof(T), alignof(T));
		return new(ptr) T(std::forward<Args>(args)...);
	}

	// 辅助：销毁对象
	template<typename T>
	void delete_object(T *ptr) {
		if (ptr) {
			ptr->~T();
			deallocate(ptr, sizeof(T), alignof(T));
		}
	}

private:
	GlobalMemoryPool() : resource_(std::pmr::new_delete_resource()) {
	}

	~GlobalMemoryPool() = default;

	// 核心：线程安全的池化资源
	// 它会自动管理不同大小的内存块 (Pools)，并处理线程竞争
	std::pmr::synchronized_pool_resource resource_;
};

// ==========================================
// 2. 事务局部内存池 (原 MemoryPool，用于临时计算)
// ==========================================
class TxnMemoryPool {
public:
	static constexpr size_t kDefaultBufferSize = 5 * 1024 * 1024;

	TxnMemoryPool()
		: buffer_resource_(std::pmr::new_delete_resource())
		  , pool_(&buffer_resource_) {
	}

	TxnMemoryPool(const TxnMemoryPool &) = delete;

	TxnMemoryPool &operator=(const TxnMemoryPool &) = delete;

	~TxnMemoryPool() = default;

	// 获取当前线程的实例
	static TxnMemoryPool &GetThreadLocalInstance() {
		static thread_local TxnMemoryPool instance;
		return instance;
	}

	// 极速分配 (无锁)
	void *allocate(size_t bytes, size_t alignment = 16) {
		return pool_.allocate(bytes, alignment);
	}

	// 空操作 (事务内存不单独释放)
	void deallocate(void *p, size_t bytes, size_t alignment = 16) {
	}

	// 事务结束时重置
	void reset() { pool_.release(); }
	std::pmr::memory_resource *get_resource() { return &pool_; }

private:
	std::pmr::synchronized_pool_resource buffer_resource_;
	std::pmr::monotonic_buffer_resource pool_;
};


#endif //MEMORY_PLL_H

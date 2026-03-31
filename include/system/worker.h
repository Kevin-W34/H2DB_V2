#pragma once

#ifndef WORKER_H
#define WORKER_H

#include <thread>
#include <atomic>
#include "workload.h"
#include "database.h"
#include "bind_core.h"
#include "cc_factory.h"
#include "worker_stats.h"
#include "memory_pool.h"

#define LATENCY_STATISTICS 1

#define ENABLE_PREFETCH 1

class CCManager;
// 前置声明
class Workload;

class Worker {
public:
	Worker(uint32_t thread_id, Workload *workload,
	       Database *db)
		: thread_id_(thread_id), workload_(workload),
		  db_(db) {
		register_cc(thread_id, workload_->GetConfig(), cc_manager_);
	}

	virtual ~Worker() = default;

	// ==========================
	// 核心生命周期接口
	// ==========================
	// 初始化 (分配内存，建立连接等)
	virtual void Init() = 0;

	// 运行 (核心循环)
	void run();

	void start() { running_.store(true, std::memory_order_release); }
	void stop() { running_.store(false, std::memory_order_release); }

	// 获取统计信息
	WorkerStats GetStats() const { return stats_; }
	// 获取线程 ID
	uint32_t GetThreadId() const { return thread_id_; }

	virtual void PrintStats() const = 0;

	virtual void clear() =0;

protected:
	// 辅助函数：绑核
	void BindCore() const {
		// 调用 utils/bind_core.h 中的实现
		bind_core(thread_id_);
	}

	// 纯虚函数：执行具体的基准测试逻辑
	// 注意：子类在实现这个函数时，应该利用 memory_resource_
	virtual void RunBenchmark() =0;

	// [新增] 辅助函数：获取当前线程的内存资源句柄
	// 子类可以用这个 allocator 来创建 std::pmr::vector 等容器
	std::pmr::memory_resource *GetMemoryResource() {
		return TxnMemoryPool::GetThreadLocalInstance().get_resource();
	}

	// [新增] 辅助函数：重置内存池
	// 子类需要在适当的时候（例如每个事务结束后）调用它
	void ResetMemoryPool() {
		TxnMemoryPool::GetThreadLocalInstance().reset();
	}

	uint32_t thread_id_;
	Workload *workload_; // 指向负载生成器
	Database *db_; // 指向全局数据库对象
	CCManager *cc_manager_;
	WorkerStats stats_{}; // 本线程的统计信息

	// 控制运行状态的标志位 (通常由主线程控制)
	std::atomic<bool> running_{true};
};
#endif //WORKER_H

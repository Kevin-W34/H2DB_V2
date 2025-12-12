#pragma once

#ifndef WORKLOAD_H
#define WORKLOAD_H

#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "database.h"
#include "../../data/workload_config.h"

class Worker;
class Database;

class Workload {
public:
	// 定义 PMR 类型的 Worker 容器
	// 注意：这里存储的是 unique_ptr，容器本身的扩容/重分配将使用 GlobalMemoryPool
	using WorkerPtr = std::unique_ptr<Worker>;
	using WorkerVector = std::vector<WorkerPtr, std::pmr::polymorphic_allocator<WorkerPtr> >;

	/**
	 * @brief Constructor
	 * 初始化 workers_ 向量，使其使用全局内存池
	 */
	explicit Workload(const WorkloadConfig &config, Database *db)
		: config_(config),
		  db_(db),
		  // 初始化 PMR vector，指定使用 GlobalMemoryPool
		  workers_(std::pmr::polymorphic_allocator<WorkerPtr>(GlobalMemoryPool::GetInstance().get_resource())) {
	}

	virtual ~Workload() = default;

	// Delete copy and move semantics to prevent slicing and unintended copies.
	Workload(const Workload &) = delete;

	Workload &operator=(const Workload &) = delete;

	Workload(Workload &&) = delete;

	Workload &operator=(Workload &&) = delete;

	void run();

	const WorkloadConfig &GetConfig() const { return config_; }

protected:
	WorkloadConfig config_;
	Database *db_; // Non-owning pointer to the database instance.
	WorkerVector workers_;

	/// @brief 加载初始数据
	virtual void LoadData() = 0;

	/// @brief 工厂方法：根据 config 创建具体的 Worker (CPU/GPU/Hybrid)
	virtual std::unique_ptr<Worker> CreateWorker(uint32_t id) = 0;

	/// @brief 汇总统计信息并打印
	virtual void CalculateAndReportStats() =0;

	// [新增建议] 辅助函数：在 LoadData 期间获取临时内存池
	// 用于创建加载数据时需要的临时 buffer，避免污染全局堆
	std::pmr::memory_resource *GetTempMemoryResource() {
		return TxnMemoryPool::GetThreadLocalInstance().get_resource();
	}

	// [新增建议] 辅助函数：重置临时内存池
	void ResetTempMemory() {
		TxnMemoryPool::GetThreadLocalInstance().reset();
	}
};

#endif //WORKLOAD_H

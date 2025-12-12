#pragma once

#ifndef WORKER_STATS_H
#define WORKER_STATS_H

#include <cstdint>
#include <chrono>

struct WorkerStats {
	uint64_t commits{0}; // 成功提交的事务数
	uint64_t aborts{0}; // 中止的事务数
	uint64_t total_latency{0}; // 总延迟 (us)

	// 细粒度统计 (可选，根据宏定义开启以减少开销)
	uint64_t index_time{0}; // 索引访问时间
	uint64_t commit_time{0}; // 提交阶段时间
	uint64_t wait_time{0}; // 等待锁/资源时间

	uint64_t gen_time{0}; // 生成事务时间
	uint64_t exec_time{0}; // 执行事务时间
};

#endif //WORKER_STATS_H

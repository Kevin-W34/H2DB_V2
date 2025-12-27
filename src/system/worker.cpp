#include "worker.h"

void Worker::run() {
	// 1. 绑核
	BindCore();

	// 3. 确保内存池是干净的
	ResetMemoryPool();

	// 4. 执行核心循环
	// 注意：具体的 reset 逻辑通常在 RunBenchmark 内部的循环中调用
	// 因为我们不知道子类是跑 TPCC 还是 YCSB，也不知道事务的边界在哪里
	RunBenchmark();

	stats_.commits = cc_manager_->get_commit();
	stats_.aborts = cc_manager_->get_abort();

	// 6. 线程退出前最后的重置，释放大块内存回系统
	ResetMemoryPool();
}

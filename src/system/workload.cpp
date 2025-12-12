#include "workload.h"
#include "worker.h"

void Workload::run() {
	std::cout << "[Workload] Starting Benchmark..." << std::endl;
	// 1. 初始化 Schema (如果尚未初始化)
	std::cout << "[Workload] Initializing Schema..." << std::endl;
	db_->init_schema();
	// 2. 加载数据
	std::cout << "[Workload] Loading Data..." << std::endl;
	LoadData();
	// 3. 准备 GPU 资源 (如果是 GPU 模式)
	if (config_.use_gpu) {
		std::cout << "[Workload] Preparing GPU Resources..." << std::endl;
		db_->PrepareGpuResources();
	} else {
		std::cout << "[Workload] Skip preparing GPU Resources..." << std::endl;
	}
	// 4. 创建 Workers
	std::cout << "[Workload] Creating " << config_.num_threads << " workers..." << std::endl;
	workers_.clear();
	workers_.reserve(config_.num_threads);
	for (auto i = 0; i < config_.num_threads; ++i) {
		workers_.push_back(CreateWorker(i));
	}
	if (config_.use_gpu) {
		std::cout << "[Workload] Preparing GPU worker Resources..." << std::endl;
		for (auto &worker: workers_) {
			worker->Init();
		}
	} else {
		std::cout << "[Workload] Skip preparing GPU worker Resources..." << std::endl;
	}
	// 5. 启动线程
	std::this_thread::sleep_for(std::chrono::milliseconds(100));
	std::cout << "[Workload] Launching threads..." << std::endl;
	std::vector<std::thread> workers_threads;
	workers_threads.reserve(workers_.size());
	for (auto &worker: workers_) {
		// 调用 Worker 基类的 run
		workers_threads.emplace_back(&Worker::run, worker.get());
	}

	// 6. 运行指定时间
	std::cout << "[Workload] Running for " << config_.duration_seconds << " seconds..." << std::endl;
	std::this_thread::sleep_for(std::chrono::seconds(config_.duration_seconds));

	// 7. 发送停止信号
	std::cout << "[Workload] Time is up! Stopping workers..." << std::endl;
	for (auto &worker: workers_) {
		worker->stop(); // 将 running_ 设为 false
	}

	// 8. 等待线程结束
	for (auto &t: workers_threads) {
		if (t.joinable()) t.join();
	}
	// 9. 统计与清理
	CalculateAndReportStats();

	if (config_.use_gpu) {
		std::cout << "[Workload] Releasing GPU Resources..." << std::endl;
		db_->FreeGpuResources();
	} else {
		std::cout << "[Workload] Skip releasing GPU Resources..." << std::endl;
	}

	if (config_.use_gpu) {
		std::cout << "[Workload] Releasing GPU worker Resources..." << std::endl;
		for (auto &worker: workers_) {
			worker->clear();
		}
	} else {
		std::cout << "[Workload] Skip releasing GPU worker Resources..." << std::endl;
	}
}

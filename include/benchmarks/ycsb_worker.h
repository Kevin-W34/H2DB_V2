#pragma once

#ifndef YCSB_WORKER_H
#define YCSB_WORKER_H


#include "cc_factory.h"
#include "worker.h"
#include "ycsb_database.h"
#include "ycsb_query.h"
#include "ycsb_random.h"
#include "gpu_interface.h"

template<typename HeaderPolicy>
class YCSBCpuWorker : public Worker {
	YCSBCpuWorker(uint32_t id, Workload *workload, Database *db)
		: Worker(id, workload, db) {
	}

	void Init() override {
	}

	void clear() override {
	}

	void PrintStats() const override {
		auto total_txns = stats_.commits + stats_.aborts;
		std::cout << "  Worker " << GetThreadId() << ":" << std::endl;
		std::cout << "    total txns: " << total_txns
				<< ", commits: " << stats_.commits
				<< ", aborts: " << stats_.aborts << std::endl;
		std::cout << "    avg gen time    : " << stats_.gen_time / total_txns << "ns" << std::endl;
		std::cout << "    avg exec time   : " << stats_.exec_time / total_txns << "μs" << std::endl;
	}

protected:
	YCSBRandom rng_{};
	YCSB_query query_{};

	void RunBenchmark() override {
		while (running_.load(std::memory_order_acquire)) {
		}
	}

	void GenerateQuery() {
	}

	void RunQuery() {
	}
};

inline static std::atomic<bool> glb_running_flag{false};
inline static std::mutex glb_running_mtx;

template<typename HeaderPolicy>
class YCSBGpuWorker : public Worker {
public:
	YCSBGpuWorker(uint32_t id, Workload *wl, Database *db)
		: Worker(id, wl, db),
		  queries_(GetMemoryResource()) {
		batch_size_ = wl->GetConfig().batch_size;
	}

	void Init() override {
		std::cout << "[Worker] worker " << GetThreadId() << " initializing for GPU..." << std::endl;
		init_gpu(workload_->GetConfig(), gpu_handle_);
	}

	void clear() override {
		std::cout << "[Worker] worker " << GetThreadId() << " cleaning for GPU..." << std::endl;
		print_gpu_stats(workload_->GetConfig(), gpu_handle_);
		clear_gpu(workload_->GetConfig(), gpu_handle_);
	}

	void PrintStats() const override {
		auto total_txns = stats_.commits + stats_.aborts;
		std::cout << "  Worker " << GetThreadId() << ":" << std::endl;
		std::cout << "    total txns: " << total_txns
				<< ", batch cnt: " << batch_cnt_
				<< ", commits: " << stats_.commits
				<< ", aborts: " << stats_.aborts << std::endl;
		std::cout << "    avg gen txn time    : " << stats_.gen_time / total_txns << "ns" << std::endl;
		std::cout << "    avg exec txn time   : " << stats_.exec_time / total_txns << "μs" << std::endl;
		std::cout << "    avg gen batch time  : " << stats_.gen_time / 1'000 / batch_cnt_ << "μs" << std::endl;
		std::cout << "    avg exec batch time : " << stats_.exec_time / batch_cnt_ << "μs" << std::endl;
	}

protected:
	YCSBRandom rng_; // 假设的随机数类
	std::pmr::vector<YCSB_query> queries_;
	uint32_t batch_size_{0};
	uint32_t commit_cnt_{0};
	uint32_t abort_cnt_{0};
	uint32_t batch_cnt_{0};
	uint32_t txn_id_{0};

	void *gpu_handle_{nullptr};
	uint64_t run_time_{0};

	void RunBenchmark() override {
	}

	void GenerateQuery() {
	}

	void RunTxnOnGPU() {
	}
};

#endif //YCSB_WORKER_H

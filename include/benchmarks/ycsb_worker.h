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
public:
	YCSBCpuWorker(uint32_t id, Workload *workload, Database *db, ScrambledZipfianGenerator *zipf_gen)
		: Worker(id, workload, db), zipf_gen_(zipf_gen) {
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
	ScrambledZipfianGenerator *zipf_gen_;

	void RunBenchmark() override {
		while (running_.load(std::memory_order_acquire)) {
			// 1. 事务开始前重置内存池
			ResetMemoryPool();

			// 2. 生成随机事务类型
			bool commit = false;

			cc_manager_->begin();
			GenerateQuery();
			commit = RunQuery();

			if (commit) {
				commit = cc_manager_->commit();
			}

			if (commit) {
				++stats_.commits;
			} else {
				cc_manager_->abort();
				++stats_.aborts;
			}
		}
	}

	void GenerateQuery() {
		auto start = std::chrono::high_resolution_clock::now();
		std::memset(&query_, 0, sizeof(YCSB_query));
		const auto &config = workload_->GetConfig();

		for (int i = 0; i < YCSB_REQ_PER_TXN; ++i) {
			YCSB_Request &req = query_.requests[i];

			req.key = zipf_gen_->Next(rng_);

			double r = rng_.RandomDouble();
			if (r < config.read_ratio) {
				req.op = YCSB_OP::READ;
			} else {
				req.op = YCSB_OP::UPDATE;
			}

			// req.field_id = rng_.Uniform(0, YCSB_FIELD_COUNT - 1);
		}

		auto stop = std::chrono::high_resolution_clock::now();
		stats_.gen_time += std::chrono::duration_cast<std::chrono::nanoseconds>(stop - start).count();
	}

	bool RunQuery() {
		auto ycsb_db = static_cast<YCSBDatabase<HeaderPolicy> *>(db_);
		if (!ycsb_db)throw std::runtime_error("Invalid Database Type");
		auto start = std::chrono::high_resolution_clock::now();
		RC rc = {};
		for (int i = 0; i < YCSB_REQ_PER_TXN; ++i) {
			YCSB_Request &req = query_.requests[i];
			YCSB_Table row = {};
			// 伪代码示例
			auto ycsb_key = req.key;
			auto ycsb_handle = ycsb_db->template get_table<YCSB_Table, HeaderPolicy, Table_CHM>("ycsb")
					->get_row(MakeYCSBKey(ycsb_key));
			if (req.op == YCSB_OP::READ) {
				rc = cc_manager_->read(ycsb_handle, row);
			} else if (req.op == YCSB_OP::UPDATE) {
				rc = cc_manager_->update(ycsb_handle, row);
			} else {
			}

			if (rc == RC::ABORT) {
				return false;
			}
		}

		auto stop = std::chrono::high_resolution_clock::now();
		stats_.exec_time += std::chrono::duration_cast<std::chrono::microseconds>(stop - start).count();
		return true;
	}
};

inline static std::atomic<bool> glb_ycsb_running_flag{false};
inline static std::mutex glb_ycsb_running_mtx;

template<typename HeaderPolicy>
class YCSBGpuWorker : public Worker {
public:
	YCSBGpuWorker(uint32_t id, Workload *wl, Database *db, ScrambledZipfianGenerator *zipf_gen)
		: Worker(id, wl, db),
		  queries_(GetMemoryResource()),
		  zipf_gen_(zipf_gen) {
		batch_size_ = wl->GetConfig().batch_size;
		queries_.reserve(batch_size_);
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
	ScrambledZipfianGenerator *zipf_gen_;

	uint32_t batch_size_{0};
	uint32_t commit_cnt_{0};
	uint32_t abort_cnt_{0};
	uint32_t batch_cnt_{0};
	uint32_t txn_id_{0};

	void *gpu_handle_{nullptr};
	uint64_t run_time_{0};

	void RunBenchmark() override {
		while (running_.load(std::memory_order_acquire)) {
			// 1. 事务开始前重置内存池
			ResetMemoryPool();
			auto start = std::chrono::high_resolution_clock::now();
			for (auto i = 0; i < batch_size_; ++i) {
				GenerateQuery();
			}
			auto flag = std::chrono::high_resolution_clock::now();
			RunTxnOnGPU();
			auto stop = std::chrono::high_resolution_clock::now();
			stats_.gen_time += std::chrono::duration_cast<std::chrono::nanoseconds>(flag - start).count();
			stats_.exec_time += std::chrono::duration_cast<std::chrono::microseconds>(stop - flag).count();

			stats_.commits += commit_cnt_;
			stats_.aborts += abort_cnt_;

			commit_cnt_ = 0;
			abort_cnt_ = 0;

			txn_id_ = 0;

			++batch_cnt_;
			queries_.clear();
		}
	}

	void GenerateQuery() {
		YCSB_query query = {};
		const auto &config = workload_->GetConfig();

		for (int i = 0; i < YCSB_REQ_PER_TXN; ++i) {
			YCSB_Request &req = query.requests[i];

			// 1. 生成 Key (使用 Zipfian 分布)
			req.key = zipf_gen_->Next(rng_);

			// 2. 决定操作类型 (Read 或 Update)
			// 假设 config.read_ratio 是 0.0 到 1.0 (例如 0.5)
			// 如果 rng_.RandomDouble() < read_ratio 则为 READ，否则为 UPDATE
			// 这里假设 config 中有 read_ratio 字段
			double r = rng_.RandomDouble();
			if (r < config.read_ratio) {
				req.op = YCSB_OP::READ;
			} else {
				req.op = YCSB_OP::UPDATE;
			}

			// 3. 决定涉及的字段
			// 标准 YCSB 可能读写所有字段，或者特定字段。
			// 这里随机选择一个字段进行更新，或者读取。
			// 如果需要访问整行，逻辑需要在 Execute 阶段处理。
			// req.field_id = rng_.Uniform(0, YCSB_FIELD_COUNT - 1);
		}
		query.txn_id = txn_id_++;
		queries_.push_back(query);
	}

	void RunTxnOnGPU() {
		import_ycsb_queries(workload_->GetConfig(), queries_.data(), gpu_handle_);

		// 锁
		{
			std::lock_guard lock(glb_ycsb_running_mtx);

			run_gpu(workload_->GetConfig(), gpu_handle_,
			        db_->get_gpu_db_handle());
		}

		get_gpu_results(workload_->GetConfig(), gpu_handle_,
		                commit_cnt_, abort_cnt_);
	}
};

#endif //YCSB_WORKER_H

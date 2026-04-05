#pragma once

#ifndef YCSB_WORKER_H
#define YCSB_WORKER_H

#include <set>
#include <unordered_map>

#include "cc_factory.h"
#include "experiment_config.h"
#include "worker.h"
#include "ycsb_database.h"
#include "ycsb_query.h"
#include "ycsb_random.h"
#include "gpu_interface.h"

inline uint64_t GetYCSBTableSize(const Workload *workload) {
	return workload->GetConfig().scale_factor * YCSB_SF_UNIT_SIZE;
}

inline uint64_t GetYCSBHotsetSize(uint64_t table_size) {
	if (table_size == 0) return 0;
	uint64_t hotset_size = table_size * H2DB_YCSB_HOTSPOT_HOTSET_PERCENT / 100;
	if (hotset_size == 0) hotset_size = 1;
	return std::min(hotset_size, table_size);
}

inline uint64_t NextYCSBRequestKey(YCSBRandom &rng,
                                   ScrambledZipfianGenerator *zipf_gen,
                                   uint64_t table_size) {
#if H2DB_YCSB_ENABLE_HOTSPOT
	const uint64_t hotset_size = GetYCSBHotsetSize(table_size);
	if (hotset_size >= table_size) {
		return rng.UniformDist(0, table_size - 1);
	}
	if (rng.RandomDouble() < static_cast<double>(H2DB_YCSB_HOTSPOT_ACCESS_PERCENT) / 100.0) {
		return rng.UniformDist(0, hotset_size - 1);
	}
	return rng.UniformDist(hotset_size, table_size - 1);
#else
	return zipf_gen->Next(rng);
#endif
}

inline void RecordYCSBContentionStats(const YCSB_query *queries,
                                      size_t query_count,
                                      WorkerStats &stats) {
#if H2DB_YCSB_ENABLE_CONTENTION_STATS
	if (queries == nullptr || query_count == 0) return;

	std::unordered_map<uint32_t, uint32_t> key_frequency;
	key_frequency.reserve(query_count * YCSB_REQ_PER_TXN);

	uint64_t total_requests = 0;
	uint64_t hot_accesses = 0;
	uint64_t max_key_frequency = 0;

	for (size_t query_idx = 0; query_idx < query_count; ++query_idx) {
		for (int req_idx = 0; req_idx < YCSB_REQ_PER_TXN; ++req_idx) {
			const auto key = queries[query_idx].requests[req_idx].key;
			const auto count = ++key_frequency[key];
			max_key_frequency = std::max<uint64_t>(max_key_frequency, count);
			++total_requests;
		}
	}

	uint64_t hot_key_count = 0;
	for (const auto &[key, count]: key_frequency) {
		(void) key;
		if (count > H2DB_SUBSTREAM_POPULAR_KEY_THRESHOLD) {
			++hot_key_count;
			hot_accesses += count;
		}
	}

	stats.record_contention_sample(total_requests,
	                               key_frequency.size(),
	                               hot_key_count,
	                               hot_accesses,
	                               max_key_frequency);
#else
	(void) queries;
	(void) query_count;
	(void) stats;
#endif
}

template<typename HeaderPolicy>
class YCSBCpuWorker : public Worker {
public:
	YCSBCpuWorker(uint32_t id, Workload *workload, Database *db, ScrambledZipfianGenerator *zipf_gen)
		: Worker(id, workload, db),
		  zipf_gen_(zipf_gen) {
	}

	void Init() override {
	}

	void clear() override {
	}

	void PrintStats() const override {
		auto total_txns = stats_.commits + stats_.aborts;
		std::cout << "  YCSBCPUWorker " << GetThreadId() << ":" << std::endl;
		std::cout << "    total txns: " << total_txns
				<< ", commits: " << stats_.commits
				<< ", aborts: " << stats_.aborts << std::endl;
		std::cout << "    avg gen time    : " << stats_.gen_time / total_txns << "ns" << std::endl;
		std::cout << "    avg exec time   : " << stats_.exec_time / total_txns << "μs" << std::endl;
#ifdef LATENCY_STATISTICS
		stats_.print_latencies("Txn");
#endif
#if H2DB_YCSB_ENABLE_CONTENTION_STATS
		stats_.print_contention("Txn");
#endif
	}

protected:
	YCSBRandom rng_{};
	YCSB_query query_{};
	ScrambledZipfianGenerator *zipf_gen_;

	void RunBenchmark() override {
		while (running_.load(std::memory_order_acquire)) {
			// 1. 事务开始前重置内存池
			// ResetMemoryPool();

			// 2. 生成随机事务类型
			bool commit = false;
#ifdef LATENCY_STATISTICS
			auto start = std::chrono::high_resolution_clock::now();
#endif
			cc_manager_->begin();
			GenerateQuery();
			commit = RunQuery();

			if (commit) {
				commit = cc_manager_->commit();
			}

			if (!commit) {
				cc_manager_->abort();
			}

			if (cc_manager_->should_reset_memory()) {
				ResetMemoryPool();
			}
#ifdef LATENCY_STATISTICS
			auto stop = std::chrono::high_resolution_clock::now();
			stats_.latencies.push_back(std::chrono::duration_cast<std::chrono::microseconds>(stop - start).count());
#endif
			RecordYCSBContentionStats(&query_, 1, stats_);
		}
#ifdef LATENCY_STATISTICS
		stats_.sort_latencies();
#elif H2DB_YCSB_ENABLE_CONTENTION_STATS
		stats_.sort_latencies();
#endif
		stats_.commits = cc_manager_->get_commit();
		stats_.aborts = cc_manager_->get_abort();
	}

	void GenerateQuery() {
		std::pmr::set<uint64_t> unique_keys(GetMemoryResource());

		auto start = std::chrono::high_resolution_clock::now();
		std::memset(&query_, 0, sizeof(YCSB_query));
		const auto &config = workload_->GetConfig();
		const auto table_size = GetYCSBTableSize(workload_);

		while (unique_keys.size() < YCSB_REQ_PER_TXN) {
			auto key = NextYCSBRequestKey(rng_, zipf_gen_, table_size);
			unique_keys.insert(key); // 使用 set 自动去重
		}

		auto i = 0;
		for (auto uni_key: unique_keys) {
			YCSB_Request &req = query_.requests[i++];

			req.key = uni_key;

			double r = rng_.RandomDouble();
			if (r < config.read_ratio) {
				req.op = YCSB_OP::READ;
			} else {
				req.op = YCSB_OP::UPDATE;
			}
		}
		unique_keys.clear();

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
		  zipf_gen_(zipf_gen),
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
		std::cout << "  YCSBGPUWorker " << GetThreadId() << ":" << std::endl;
		std::cout << "    total txns: " << total_txns
				<< ", batch cnt: " << batch_cnt_
				<< ", commits: " << stats_.commits
				<< ", aborts: " << stats_.aborts << std::endl;
		std::cout << "    avg gen txn time    : " << stats_.gen_time / total_txns << "ns" << std::endl;
		std::cout << "    avg exec txn time   : " << stats_.exec_time / total_txns << "μs" << std::endl;
		std::cout << "    avg gen batch time  : " << stats_.gen_time / 1'000 / batch_cnt_ << "μs" << std::endl;
		std::cout << "    avg exec batch time : " << stats_.exec_time / batch_cnt_ << "μs" << std::endl;
#ifdef LATENCY_STATISTICS
		stats_.print_latencies("Batch");
#endif
#if H2DB_YCSB_ENABLE_CONTENTION_STATS
		stats_.print_contention("Batch");
#endif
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
			queries_.reserve(batch_size_);
			auto start = std::chrono::high_resolution_clock::now();
			for (auto i = 0; i < batch_size_; ++i) {
				GenerateQuery();
			}
			RecordYCSBContentionStats(queries_.data(), queries_.size(), stats_);
			auto flag = std::chrono::high_resolution_clock::now();
			RunTxnOnGPU();
			auto stop = std::chrono::high_resolution_clock::now();
			stats_.gen_time += std::chrono::duration_cast<std::chrono::nanoseconds>(flag - start).count();
			stats_.exec_time += std::chrono::duration_cast<std::chrono::microseconds>(stop - flag).count();

#ifdef LATENCY_STATISTICS
			stats_.batch_latencies.
					push_back(std::chrono::duration_cast<std::chrono::microseconds>(stop - start).count());
#endif
			stats_.commits += commit_cnt_;
			stats_.aborts += abort_cnt_;

			commit_cnt_ = 0;
			abort_cnt_ = 0;

			txn_id_ = 0;

			++batch_cnt_;
			queries_.clear();
		}
#ifdef LATENCY_STATISTICS
		stats_.sort_latencies();
#elif H2DB_YCSB_ENABLE_CONTENTION_STATS
		stats_.sort_latencies();
#endif
	}

	void GenerateQuery() {
		std::pmr::set<uint64_t> unique_keys(GetMemoryResource());
		YCSB_query query = {};
		std::memset(&query, 0, sizeof(YCSB_query));
		const auto &config = workload_->GetConfig();
		const auto table_size = GetYCSBTableSize(workload_);

		while (unique_keys.size() < YCSB_REQ_PER_TXN) {
			auto key = NextYCSBRequestKey(rng_, zipf_gen_, table_size);
			unique_keys.insert(key); // 使用 set 自动去重
		}

		auto i = 0;
		for (auto uni_key: unique_keys) {
			YCSB_Request &req = query.requests[i++];

			req.key = uni_key;

			double r = rng_.RandomDouble();
			if (r < config.read_ratio) {
				req.op = YCSB_OP::READ;
			} else {
				req.op = YCSB_OP::UPDATE;
			}
		}
		query.txn_id = txn_id_++;

		unique_keys.clear();
		queries_.push_back(query);
	}

	void RunTxnOnGPU() {
#ifdef ENABLE_PREFETCH
		import_ycsb_queries(workload_->GetConfig(), queries_.data(), gpu_handle_);
#endif
		// 锁
		{
			std::lock_guard lock(glb_ycsb_running_mtx);
#ifndef ENABLE_PREFETCH
			import_ycsb_queries(workload_->GetConfig(), queries_.data(), gpu_handle_);
#endif
			run_gpu(workload_->GetConfig(), gpu_handle_,
			        db_->get_gpu_db_handle());
		}

		get_gpu_results(workload_->GetConfig(), gpu_handle_,
		                commit_cnt_, abort_cnt_);
	}
};

#endif //YCSB_WORKER_H

#pragma once

#ifndef YCSB_WORKER_H
#define YCSB_WORKER_H

#include <array>
#include <memory>
#include <set>
#include <unordered_map>

#include "cc_factory.h"
#include "experiment_config.h"
#if H2DB_YCSB_ENABLE_BATCH_TIMELINE
#include "ycsb_batch_timeline.h"
#endif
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

struct YCSBContentionSweepPhaseConfig {
	const char *label;
	double txn_dist;
};

#if H2DB_YCSB_ENABLE_CONTENTION_SWEEP
inline constexpr std::array<YCSBContentionSweepPhaseConfig, 3> kYCSBContentionSweepPhases{{
	{"low", H2DB_YCSB_CONTENTION_SWEEP_TXN_DIST_LOW},
	{"mid", H2DB_YCSB_CONTENTION_SWEEP_TXN_DIST_MID},
	{"high", H2DB_YCSB_CONTENTION_SWEEP_TXN_DIST_HIGH},
}};
#endif

struct YCSBContentionSweepPhaseStats {
	uint64_t batch_count{0};
	uint64_t commits{0};
	uint64_t aborts{0};
	uint64_t wall_time_us{0};
	WorkerStats contention_stats{};
};

inline uint32_t YCSBWorkerSeed(const Workload *workload, uint32_t worker) {
	const uint32_t base = workload->GetConfig().ycsb_seed;
	if (!base) return 0;
	const uint32_t seed = base + worker;
	return seed ? seed : 1;
}

// Only committed reads contribute to the checksum. Validate every result slot
// in the measured path, including transactions rejected by a batch protocol.
struct YCSBOutcomeStats {
	uint64_t reads{0}, updates{0}, checksum{0};

	bool consume(const YCSB_query &q, const YCSBSlot *slots) {
		const bool aborted = slots[0].state == YCSBState::Aborted;
		for (unsigned j = 0; j < YCSB_REQ_PER_TXN; ++j) {
			const auto &slot = slots[j];
			if (aborted) {
				if (slot.state != YCSBState::Aborted || slot.value != 0)
					throw std::logic_error("YCSB partial abort");
			} else if (q.requests[j].op == YCSB_OP::READ) {
				if (slot.state != YCSBState::Read) throw std::logic_error("YCSB missing READ");
				++reads;
				checksum += slot.value;
			} else {
				if (slot.state != YCSBState::Updated || slot.value != q.write_value)
					throw std::logic_error("YCSB missing or incorrect UPDATE");
				++updates;
			}
		}
		return !aborted;
	}

	void print() const {
		std::cout << "    committed reads: " << reads << ", updates: " << updates
		          << ", read checksum: " << checksum << std::endl;
	}
};

template<typename HeaderPolicy>
class YCSBCpuWorker : public Worker {
public:
	YCSBCpuWorker(uint32_t id, Workload *workload, Database *db, ScrambledZipfianGenerator *zipf_gen)
		: Worker(id, workload, db),
		  rng_(YCSBWorkerSeed(workload, id)),
		  next_txn_id_(id + 1),
		  zipf_gen_(zipf_gen) {
	}

	void Init() override {
	}

	void clear() override {
	}

	void PrintStats() const override {
		auto total_txns = stats_.commits + stats_.aborts;
		std::cout << "  YCSBCPUWorker " << GetThreadId() << ":" << std::endl;
		outcomes_.print();
		std::cout << "    total txns: " << total_txns
				<< ", commits: " << stats_.commits
				<< ", aborts: " << stats_.aborts << std::endl;
		std::cout << "    avg gen time    : " << stats_.gen_time / total_txns << "ns" << std::endl;
		std::cout << "    avg exec time   : " << stats_.exec_time / total_txns << "μs" << std::endl;
#if H2DB_ENABLE_LATENCY_STATS
		stats_.print_latencies("Txn");
#endif
#if H2DB_YCSB_ENABLE_CONTENTION_STATS
		stats_.print_contention("Txn");
#endif
	}

protected:
	YCSBRandom rng_{};
	YCSB_query query_{};
	uint32_t next_txn_id_;
	YCSBOutcomeStats outcomes_;
	YCSBSlot slots_[YCSB_REQ_PER_TXN]{};
	ScrambledZipfianGenerator *zipf_gen_;

	void RunBenchmark() override {
		while (running_.load(std::memory_order_acquire)) {
			// 1. 事务开始前重置内存池
			// ResetMemoryPool();

			// 2. 生成随机事务类型
			bool commit = false;
#if H2DB_ENABLE_LATENCY_STATS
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
			} else {
				outcomes_.consume(query_, slots_);
			}

			if (cc_manager_->should_reset_memory()) {
				ResetMemoryPool();
			}
#if H2DB_ENABLE_LATENCY_STATS
			auto stop = std::chrono::high_resolution_clock::now();
			stats_.latencies.push_back(std::chrono::duration_cast<std::chrono::microseconds>(stop - start).count());
#endif
			RecordYCSBContentionStats(&query_, 1, stats_);
		}
#if H2DB_ENABLE_LATENCY_STATS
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
		// Interleave the workers' IDs without a shared counter. Zero is the initial value.
		query_.txn_id = next_txn_id_;
		query_.write_value = YCSBWriteValue(next_txn_id_);
		next_txn_id_ += static_cast<uint32_t>(config.num_threads);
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
			const YCSB_Request &req = query_.requests[i];
			auto ycsb_handle = ycsb_db->tbl_ycsb_->get_dense_row(MakeYCSBKey(req.key));
			// Row-level concurrency control, with only the 4-byte txn_id as payload.
			auto *field = &ycsb_handle.template body<YCSB_Table>()->txn_id;
			if (req.op == YCSB_OP::READ) {
				uint32_t value{};
				rc = cc_manager_->read_impl(ycsb_handle.header(), field, sizeof(*field), &value);
				slots_[i] = {value, YCSBState::Read};
			} else {
				rc = cc_manager_->update_impl(ycsb_handle.header(), field, sizeof(*field), &query_.write_value);
				slots_[i] = {query_.write_value, YCSBState::Updated};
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
#if H2DB_YCSB_ENABLE_BATCH_TIMELINE
	const std::vector<YCSBBatchTimelineRecord> &BatchTimeline() const { return batch_timeline_; }
#endif
	YCSBGpuWorker(uint32_t id, Workload *wl, Database *db, ScrambledZipfianGenerator *zipf_gen)
		: Worker(id, wl, db),
		  rng_(YCSBWorkerSeed(wl, id)),
		  zipf_gen_(zipf_gen), next_ordinal_(id + 1) {
		batch_size_ = wl->GetConfig().batch_size;
#if H2DB_YCSB_ENABLE_CONTENTION_SWEEP && !H2DB_YCSB_ENABLE_HOTSPOT
		const auto table_size = GetYCSBTableSize(wl);
		for (size_t phase_idx = 0; phase_idx < kYCSBContentionSweepPhases.size(); ++phase_idx) {
			sweep_zipf_gens_[phase_idx] = std::make_unique<ScrambledZipfianGenerator>(
				0, table_size - 1, kYCSBContentionSweepPhases[phase_idx].txn_dist);
		}
#endif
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
		outcomes_.print();
		std::cout << "    total txns: " << total_txns
				<< ", batch cnt: " << batch_cnt_
				<< ", commits: " << stats_.commits
				<< ", aborts: " << stats_.aborts << std::endl;
		std::cout << "    avg gen txn time    : " << stats_.gen_time / total_txns << "ns" << std::endl;
		std::cout << "    avg exec txn time   : " << stats_.exec_time / total_txns << "μs" << std::endl;
		std::cout << "    avg gen batch time  : " << stats_.gen_time / 1'000 / batch_cnt_ << "μs" << std::endl;
		std::cout << "    avg exec batch time : " << stats_.exec_time / batch_cnt_ << "μs" << std::endl;
#if H2DB_ENABLE_LATENCY_STATS
		stats_.print_latencies("Batch");
#endif
#if H2DB_YCSB_ENABLE_CONTENTION_STATS
		stats_.print_contention("Batch");
#endif
#if H2DB_YCSB_ENABLE_CONTENTION_SWEEP
		PrintContentionSweepStats();
#endif
	}

protected:
	YCSBRandom rng_; // 假设的随机数类
	std::vector<YCSB_query> queries_;
	ScrambledZipfianGenerator *zipf_gen_;
#if H2DB_YCSB_ENABLE_CONTENTION_SWEEP
	std::array<std::unique_ptr<ScrambledZipfianGenerator>, kYCSBContentionSweepPhases.size()> sweep_zipf_gens_{};
	std::array<YCSBContentionSweepPhaseStats, kYCSBContentionSweepPhases.size()> sweep_phase_stats_{};
#endif

#if H2DB_YCSB_ENABLE_BATCH_TIMELINE
	// Ordinary allocator: records must survive ResetMemoryPool().
	std::vector<YCSBBatchTimelineRecord> batch_timeline_;
	double timeline_lock_wait_us_{0};
#endif

	uint32_t batch_size_{0};
	uint32_t commit_cnt_{0};
	uint32_t abort_cnt_{0};
	uint32_t batch_cnt_{0};
	uint32_t txn_id_{0};
	uint32_t next_ordinal_;
	YCSBOutcomeStats outcomes_;

	void *gpu_handle_{nullptr};
	uint64_t run_time_{0};

#if H2DB_YCSB_ENABLE_CONTENTION_SWEEP
	bool EnableContentionSweep() const {
		return workload_->GetConfig().selected_cc == SUBSTREAM &&
		       !H2DB_YCSB_MIGRATION_SHIFT_WORKLOAD;
	}

	size_t GetContentionSweepPhaseIndex() const {
		if (!EnableContentionSweep()) return 0;
		return (batch_cnt_ / H2DB_YCSB_CONTENTION_SWEEP_BATCHES_PER_PHASE) %
		       kYCSBContentionSweepPhases.size();
	}

	ScrambledZipfianGenerator *GetActiveZipfGenerator() {
#if H2DB_YCSB_ENABLE_HOTSPOT
		return zipf_gen_;
#else
		if (!EnableContentionSweep()) return zipf_gen_;
		return sweep_zipf_gens_[GetContentionSweepPhaseIndex()].get();
#endif
	}

	void RecordContentionSweepStats(const YCSB_query *queries, size_t query_count) {
		if (!EnableContentionSweep()) return;
		auto &phase_stats = sweep_phase_stats_[GetContentionSweepPhaseIndex()];
		RecordYCSBContentionStats(queries, query_count, phase_stats.contention_stats);
	}

	void FinalizeContentionSweepPhase(size_t phase_idx, uint64_t batch_wall_us) {
		if (!EnableContentionSweep()) return;
		auto &phase_stats = sweep_phase_stats_[phase_idx];
		++phase_stats.batch_count;
		phase_stats.commits += commit_cnt_;
		phase_stats.aborts += abort_cnt_;
		phase_stats.wall_time_us += batch_wall_us;
	}

	void PrintContentionSweepStats() const {
		if (!EnableContentionSweep()) return;

		std::cout << "    SUBStream YCSB contention sweep:" << std::endl;
#if H2DB_YCSB_ENABLE_HOTSPOT
		std::cout << "      hotspot mode is enabled, so txn_dist sweep is bypassed by key generation." << std::endl;
#else
		for (size_t phase_idx = 0; phase_idx < kYCSBContentionSweepPhases.size(); ++phase_idx) {
			const auto &phase = kYCSBContentionSweepPhases[phase_idx];
			const auto &phase_stats = sweep_phase_stats_[phase_idx];
			const uint64_t total_txns = phase_stats.commits + phase_stats.aborts;
			const double tps = phase_stats.wall_time_us == 0
				                   ? 0.0
				                   : static_cast<double>(phase_stats.commits) * 1'000'000.0 /
				                     static_cast<double>(phase_stats.wall_time_us);

			std::cout << "      phase=" << phase.label
					<< ", txn_dist=" << phase.txn_dist
					<< ", batches=" << phase_stats.batch_count
					<< ", total_txns=" << total_txns
					<< ", commits=" << phase_stats.commits
					<< ", aborts=" << phase_stats.aborts
					<< ", tps=" << tps
					<< " txns/sec" << std::endl;
#if H2DB_YCSB_ENABLE_CONTENTION_STATS
			phase_stats.contention_stats.print_contention(phase.label);
#endif
		}
#endif
	}
#endif

	void RunBenchmark() override {
#if H2DB_YCSB_ENABLE_BATCH_TIMELINE
		const bool trace = workload_->GetConfig().selected_cc == SUBSTREAM;
#endif
		while (running_.load(std::memory_order_acquire)) {
#if H2DB_YCSB_ENABLE_BATCH_TIMELINE
			const auto timeline_start = trace ? YCSBTimelineClock::now() : YCSBTimelineClock::time_point{};
#endif
			// 1. 事务开始前重置内存池
			ResetMemoryPool();
			queries_.reserve(batch_size_);
			const auto phase_idx =
#if H2DB_YCSB_ENABLE_CONTENTION_SWEEP
					GetContentionSweepPhaseIndex();
#else
					0u;
#endif
			auto start = std::chrono::high_resolution_clock::now();
			for (auto i = 0; i < batch_size_; ++i) {
				GenerateQuery();
			}
			RecordYCSBContentionStats(queries_.data(), queries_.size(), stats_);
#if H2DB_YCSB_ENABLE_CONTENTION_SWEEP
			RecordContentionSweepStats(queries_.data(), queries_.size());
#endif
			auto flag = std::chrono::high_resolution_clock::now();
#if H2DB_YCSB_ENABLE_BATCH_TIMELINE
			const auto timeline_exec = trace ? YCSBTimelineClock::now() : YCSBTimelineClock::time_point{};
#endif
			RunTxnOnGPU();
			auto stop = std::chrono::high_resolution_clock::now();
#if H2DB_YCSB_ENABLE_BATCH_TIMELINE
			const auto timeline_end = trace ? YCSBTimelineClock::now() : YCSBTimelineClock::time_point{};
			if (trace) {
				uint64_t shift_phase = 0, key_offset = 0;
				bool hotspot_switch = false;
#if H2DB_YCSB_MIGRATION_SHIFT_WORKLOAD
				shift_phase = batch_cnt_ / H2DB_YCSB_MIGRATION_BATCHES_PER_PHASE;
				const auto table_size = GetYCSBTableSize(workload_);
				const auto step = H2DB_YCSB_MIGRATION_STEP_SHARDS * H2DB_YCSB_MIGRATION_SHARD_ROWS % table_size;
				key_offset = ((shift_phase % table_size) * step) % table_size;
				hotspot_switch = batch_cnt_ > 0 && step != 0 &&
					batch_cnt_ % H2DB_YCSB_MIGRATION_BATCHES_PER_PHASE == 0;
#endif
				int contention_phase = -1;
#if H2DB_YCSB_ENABLE_CONTENTION_SWEEP && !H2DB_YCSB_ENABLE_HOTSPOT
				if (EnableContentionSweep()) contention_phase = static_cast<int>(phase_idx);
#endif
				batch_timeline_.push_back({GetThreadId(), batch_cnt_, shift_phase, key_offset,
					hotspot_switch, contention_phase, commit_cnt_, abort_cnt_,
					timeline_start, timeline_exec, timeline_end, timeline_lock_wait_us_});
			}
#endif
			stats_.gen_time += std::chrono::duration_cast<std::chrono::nanoseconds>(flag - start).count();
			stats_.exec_time += std::chrono::duration_cast<std::chrono::microseconds>(stop - flag).count();
			const uint64_t batch_wall_us =
				std::chrono::duration_cast<std::chrono::microseconds>(stop - start).count();

#if H2DB_ENABLE_LATENCY_STATS
			stats_.batch_latencies.
					push_back(std::chrono::duration_cast<std::chrono::microseconds>(stop - start).count());
#endif
#if H2DB_YCSB_ENABLE_CONTENTION_SWEEP
			FinalizeContentionSweepPhase(phase_idx, batch_wall_us);
#endif
			stats_.commits += commit_cnt_;
			stats_.aborts += abort_cnt_;

			commit_cnt_ = 0;
			abort_cnt_ = 0;

			txn_id_ = 0;
			++batch_cnt_;
			queries_.clear();
		}
#if H2DB_ENABLE_LATENCY_STATS
		stats_.sort_latencies();
#elif H2DB_YCSB_ENABLE_CONTENTION_STATS
		stats_.sort_latencies();
#endif
#if H2DB_YCSB_ENABLE_CONTENTION_SWEEP
		for (auto &phase_stats: sweep_phase_stats_) {
			phase_stats.contention_stats.sort_latencies();
		}
#endif
	}

	void GenerateQuery() {
		std::pmr::set<uint64_t> unique_keys(GetMemoryResource());
		YCSB_query query = {};
		std::memset(&query, 0, sizeof(YCSB_query));
		const auto &config = workload_->GetConfig();
		const auto table_size = GetYCSBTableSize(workload_);
		auto *active_zipf_gen =
#if H2DB_YCSB_ENABLE_CONTENTION_SWEEP
				GetActiveZipfGenerator();
#else
				zipf_gen_;
#endif

		while (unique_keys.size() < YCSB_REQ_PER_TXN) {
			uint64_t key;
#if H2DB_YCSB_MIGRATION_SHIFT_WORKLOAD
			if (config.selected_cc == SUBSTREAM) {
				const uint64_t phase = batch_cnt_ / H2DB_YCSB_MIGRATION_BATCHES_PER_PHASE;
				const uint64_t offset = ((phase % table_size) *
					(H2DB_YCSB_MIGRATION_STEP_SHARDS * H2DB_YCSB_MIGRATION_SHARD_ROWS % table_size)) % table_size;
				key = zipf_gen_->NextShifted(rng_, offset, H2DB_YCSB_MIGRATION_SCRAMBLE_KEYS != 0);
			} else
#endif
			{
				key = NextYCSBRequestKey(rng_, active_zipf_gen, table_size);
			}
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
		query.write_value = YCSBWriteValue(next_ordinal_);
		next_ordinal_ += static_cast<uint32_t>(config.num_threads);

		unique_keys.clear();
		queries_.push_back(query);
	}

	void RunTxnOnGPU() {
#ifdef ENABLE_PREFETCH
		import_ycsb_queries(workload_->GetConfig(), queries_.data(), gpu_handle_);
#endif
		// Only run_gpu may reconcile ownership and migrate the shared database.
		// The prefetched batch target remains valid even if another worker runs first.
		{
#if H2DB_YCSB_ENABLE_BATCH_TIMELINE
			const bool trace = workload_->GetConfig().selected_cc == SUBSTREAM;
			const auto wait_start = trace ? YCSBTimelineClock::now() : YCSBTimelineClock::time_point{};
#endif
			std::lock_guard lock(glb_ycsb_running_mtx);
#if H2DB_YCSB_ENABLE_BATCH_TIMELINE
			if (trace) timeline_lock_wait_us_ = YCSBTimelineMicros(YCSBTimelineClock::now() - wait_start);
#endif
#ifndef ENABLE_PREFETCH
			import_ycsb_queries(workload_->GetConfig(), queries_.data(), gpu_handle_);
#endif
			run_gpu(workload_->GetConfig(), gpu_handle_,
			        db_->get_gpu_db_handle());
		}

		get_gpu_results(workload_->GetConfig(), gpu_handle_,
		                commit_cnt_, abort_cnt_);
		if (const auto *slots = get_gpu_ycsb_results(workload_->GetConfig(), gpu_handle_)) {
			uint32_t confirmed = 0;
			for (uint32_t t = 0; t < batch_size_; ++t)
				confirmed += outcomes_.consume(queries_[t], slots + t * YCSB_REQ_PER_TXN);
			if (commit_cnt_ != confirmed || abort_cnt_ != batch_size_ - confirmed)
				throw std::logic_error("YCSB incorrect commit/abort counters");
		}
	}
};

#endif //YCSB_WORKER_H

#pragma once

#include "experiment_config.h"

#if H2DB_YCSB_ENABLE_BATCH_TIMELINE
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <locale>
#include <stdexcept>
#include <vector>

#include "workload_config.h"

using YCSBTimelineClock = std::chrono::steady_clock;

inline double YCSBTimelineMicros(YCSBTimelineClock::duration elapsed) {
	return std::chrono::duration<double, std::micro>(elapsed).count();
}

struct YCSBBatchTimelineRecord {
	uint32_t worker_id;
	uint64_t batch_id; // Zero-based, local to the worker, same as workload shifting.
	uint64_t shift_phase;
	uint64_t key_offset;
	bool hotspot_switch;
	int contention_phase;
	uint32_t commits;
	uint32_t aborts;
	YCSBTimelineClock::time_point start, exec_start, end;
	double lock_wait_us;
};

// Called only after all workers have joined. No file I/O in the timed loop.
inline void ExportYCSBBatchTimeline(std::vector<const YCSBBatchTimelineRecord *> records,
                                    const WorkloadConfig &config) {
	std::sort(records.begin(), records.end(), [](const auto *a, const auto *b) {
		if (a->start != b->start) return a->start < b->start;
		if (a->worker_id != b->worker_id) return a->worker_id < b->worker_id;
		return a->batch_id < b->batch_id;
	});
	const auto origin = records.empty() ? YCSBTimelineClock::time_point{} : records.front()->start;
	const char *env_dir = std::getenv("H2DB_YCSB_TIMELINE_DIR");
	const std::filesystem::path root = env_dir && *env_dir ? env_dir : "results/ycsb-timeline";
	std::filesystem::create_directories(root);
	const auto stamp = std::chrono::duration_cast<std::chrono::nanoseconds>(
		std::chrono::system_clock::now().time_since_epoch()).count();
	std::filesystem::path run_dir;
	for (uint64_t suffix = 0;; ++suffix) {
		run_dir = root / (std::to_string(stamp) + "-" + std::to_string(suffix));
		if (std::filesystem::create_directory(run_dir)) break;
	}
	const auto path = run_dir / "batches.csv";
	std::ofstream out;
	out.exceptions(std::ios::failbit | std::ios::badbit);
	out.open(path);
	out.imbue(std::locale::classic());
	out << std::fixed << std::setprecision(3);
	out << "sequence,worker_id,batch_id,start_us,exec_start_us,end_us,prepare_us,exec_us,total_us,lock_wait_us,"
	       "shift_enabled,shift_phase,key_offset,hotspot_switch,contention_phase,commits,aborts,"
	       "batch_size,scale_factor,txn_dist,read_ratio,shard_migration_enabled,batches_per_phase,step_shards\n";
	uint64_t sequence = 0;
	for (const auto *r: records) {
		out << sequence++ << ',' << r->worker_id << ',' << r->batch_id << ','
		    << YCSBTimelineMicros(r->start - origin) << ','
		    << YCSBTimelineMicros(r->exec_start - origin) << ','
		    << YCSBTimelineMicros(r->end - origin) << ','
		    << YCSBTimelineMicros(r->exec_start - r->start) << ','
		    << YCSBTimelineMicros(r->end - r->exec_start) << ','
		    << YCSBTimelineMicros(r->end - r->start) << ',' << r->lock_wait_us << ','
		    << H2DB_YCSB_MIGRATION_SHIFT_WORKLOAD << ',' << r->shift_phase << ','
		    << r->key_offset << ',' << r->hotspot_switch << ',' << r->contention_phase << ','
		    << r->commits << ',' << r->aborts << ',' << config.batch_size << ','
		    << config.scale_factor << ',' << config.txn_dist << ',' << config.read_ratio << ','
		    << H2DB_YCSB_ENABLE_SHARD_MIGRATION_EXPERIMENT << ','
		    << H2DB_YCSB_MIGRATION_BATCHES_PER_PHASE << ',' << H2DB_YCSB_MIGRATION_STEP_SHARDS << '\n';
	}
	out.close();
	std::cout << "[YCSB-TIMELINE] batches=" << records.size() << " csv=" << path.string() << '\n';
}
#endif

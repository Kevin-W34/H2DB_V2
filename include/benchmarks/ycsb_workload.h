#pragma once

#ifndef YCSB_WORKLOAD_H
#define YCSB_WORKLOAD_H

#include <atomic>

#include "experiment_config.h"
#include "print.h"
#include "workload.h"
#include "ycsb_database.h"
#include "ycsb_worker.h"
#include "ycsb_random.h" // 假设有一个随机数生成器

inline void PrintYCSBExperimentSwitches() {
#if H2DB_YCSB_PRINT_EXPERIMENT_CONFIG
	static std::atomic<bool> printed{false};
	if (printed.exchange(true)) return;

	std::cout << "[YCSB-Experiment] latency_stats=" << H2DB_ENABLE_LATENCY_STATS
			<< ", contention_stats=" << H2DB_YCSB_ENABLE_CONTENTION_STATS
			<< ", hotspot_mode=" << H2DB_YCSB_ENABLE_HOTSPOT
			<< ", hotspot_hotset_percent=" << H2DB_YCSB_HOTSPOT_HOTSET_PERCENT
			<< ", hotspot_access_percent=" << H2DB_YCSB_HOTSPOT_ACCESS_PERCENT
			<< ", contention_sweep=" << H2DB_YCSB_ENABLE_CONTENTION_SWEEP
			<< ", contention_sweep_batches_per_phase=" << H2DB_YCSB_CONTENTION_SWEEP_BATCHES_PER_PHASE
			<< ", contention_sweep_txn_dist_low=" << H2DB_YCSB_CONTENTION_SWEEP_TXN_DIST_LOW
			<< ", contention_sweep_txn_dist_mid=" << H2DB_YCSB_CONTENTION_SWEEP_TXN_DIST_MID
			<< ", contention_sweep_txn_dist_high=" << H2DB_YCSB_CONTENTION_SWEEP_TXN_DIST_HIGH
			<< ", substream_popular_key_threshold=" << H2DB_SUBSTREAM_POPULAR_KEY_THRESHOLD
			<< std::endl;
#endif
}

template<class HeaderPolicy>
class YCSBCPUWorkload : public Workload {
public:
	YCSBCPUWorkload(const WorkloadConfig &config, Database *db)
		: Workload(config, db),
		  zipf_gen_(0, config.scale_factor * YCSB_SF_UNIT_SIZE - 1, config.txn_dist) {
	}

protected:
	YCSBRandom rng_;
	ScrambledZipfianGenerator zipf_gen_;

	std::unique_ptr<Worker> CreateWorker(uint32_t id) override {
		return std::make_unique<YCSBCpuWorker<HeaderPolicy> >(id, this, db_, &zipf_gen_);
	}

	void LoadData() override {
		PrintYCSBExperimentSwitches();
		auto ycsb_db = static_cast<YCSBDatabase<HeaderPolicy> *>(db_);
		if (!ycsb_db)throw std::runtime_error("Invalid Database Type");
		uint64_t table_size = this->config_.scale_factor * YCSB_SF_UNIT_SIZE;
		// 或者直接使用 items_ (zipf_gen 的范围)

		std::vector<YCSB_Table> data;
		data.reserve(table_size);

		YCSBRandom rng(0); // 确定性种子用于加载数据

		std::cout << "[YCSB] Generating " << table_size << " rows..." << std::endl;
		for (uint32_t k = 0; k < table_size; ++k) {
			data.push_back(GenerateRow(k, rng));
		}

		// 批量插入并构建索引
		std::cout << "[YCSB] Bulk loading..." << std::endl;
		ycsb_db->BulkLoad(ycsb_db->tbl_ycsb_, data, [](const YCSB_Table &t) { return t.Y_KEY; });
		ycsb_db->tbl_ycsb_->prepare_dense_lookup(MakeYCSBKey(0));
		std::cout << "[YCSB] Data loaded." << std::endl;
	}

	// 辅助函数：生成一行随机数据
	static YCSB_Table GenerateRow(uint32_t key, YCSBRandom &rng) {
		YCSB_Table row;
		row.Y_KEY = key;
		row.txn_id = 0;
		std::memset(row.Y_FIELD0, 0, YCSB_FIELD_SIZE);
		std::memset(row.Y_FIELD1, 1, YCSB_FIELD_SIZE);
		std::memset(row.Y_FIELD2, 2, YCSB_FIELD_SIZE);
		std::memset(row.Y_FIELD3, 3, YCSB_FIELD_SIZE);
		std::memset(row.Y_FIELD4, 4, YCSB_FIELD_SIZE);
		std::memset(row.Y_FIELD5, 5, YCSB_FIELD_SIZE);
		std::memset(row.Y_FIELD6, 6, YCSB_FIELD_SIZE);
		std::memset(row.Y_FIELD7, 7, YCSB_FIELD_SIZE);
		std::memset(row.Y_FIELD8, 8, YCSB_FIELD_SIZE);
		std::memset(row.Y_FIELD9, 9, YCSB_FIELD_SIZE);

		return row;
	}

	void CalculateAndReportStats() override {
		// 简单的统计输出
		std::cout << "--- YCSB Statistics ---" << std::endl;
		// 遍历 workers_ 收集 stats_
		uint64_t total_commits = 0;
		uint64_t total_aborts = 0;
		for (auto &w: workers_) {
			total_commits += w->GetStats().commits;
			total_aborts += w->GetStats().aborts;
		}
		std::cout << "Total Commits     : " << total_commits << std::endl;
		std::cout << "Total Aborts      : " << total_aborts << std::endl;
		// std::cout << "Total Throughput  : " << (double) total_commits / config_.duration_seconds << " txns/sec" <<
		// 		std::endl;
		std::cout << "Total Throughput  : "
				<< std::fixed << std::setprecision(2) // 强制使用定点记法，并保留2位小数
				<< (double) total_commits / config_.duration_seconds
				<< " txns/sec" << std::endl;
		std::cout.unsetf(std::ios_base::fixed);
		std::cout << std::setprecision(6); // 恢复默认精度

		std::cout << "Statistics for each worker:" << std::endl;
		for (auto &w: workers_) {
			w->PrintStats();
		}
		PrintSeparator();
	}
};

template<class HeaderPolicy>
class YCSBGPUWorkload : public Workload {
public:
	YCSBGPUWorkload(const WorkloadConfig &config, Database *db)
		: Workload(config, db),
		  zipf_gen_(0, config.scale_factor * YCSB_SF_UNIT_SIZE - 1, config.txn_dist) {
	}

protected:
	YCSBRandom rng_;
	ScrambledZipfianGenerator zipf_gen_;

	std::unique_ptr<Worker> CreateWorker(uint32_t id) override {
		return std::make_unique<YCSBGpuWorker<HeaderPolicy> >(id, this, db_, &zipf_gen_);
	}

	void LoadData() override {
		PrintYCSBExperimentSwitches();
		auto ycsb_db = static_cast<YCSBDatabase<HeaderPolicy> *>(db_);
		if (!ycsb_db)throw std::runtime_error("Invalid Database Type");
		uint64_t table_size = this->config_.scale_factor * YCSB_SF_UNIT_SIZE;
		// 或者直接使用 items_ (zipf_gen 的范围)

		std::vector<YCSB_Table> data;
		data.reserve(table_size);

		YCSBRandom rng(0); // 确定性种子用于加载数据

		std::cout << "[YCSB] Generating " << table_size << " rows..." << std::endl;
		for (uint64_t k = 0; k < table_size; ++k) {
			data.push_back(GenerateRow(k, rng));
		}

		// 批量插入并构建索引
		std::cout << "[YCSB] Bulk loading..." << std::endl;
		ycsb_db->BulkLoad(ycsb_db->tbl_ycsb_, data, [](const YCSB_Table &t) { return t.Y_KEY; });
		std::cout << "[YCSB] Data loaded." << std::endl;
	}

	// 辅助函数：生成一行随机数据
	static YCSB_Table GenerateRow(uint64_t key, YCSBRandom &rng) {
		YCSB_Table row;
		row.Y_KEY = key;
		std::memset(row.Y_FIELD0, 0, YCSB_FIELD_SIZE);
		std::memset(row.Y_FIELD1, 1, YCSB_FIELD_SIZE);
		std::memset(row.Y_FIELD2, 2, YCSB_FIELD_SIZE);
		std::memset(row.Y_FIELD3, 3, YCSB_FIELD_SIZE);
		std::memset(row.Y_FIELD4, 4, YCSB_FIELD_SIZE);
		std::memset(row.Y_FIELD5, 5, YCSB_FIELD_SIZE);
		std::memset(row.Y_FIELD6, 6, YCSB_FIELD_SIZE);
		std::memset(row.Y_FIELD7, 7, YCSB_FIELD_SIZE);
		std::memset(row.Y_FIELD8, 8, YCSB_FIELD_SIZE);
		std::memset(row.Y_FIELD9, 9, YCSB_FIELD_SIZE);

		return row;
	}

	void CalculateAndReportStats() override {
#if H2DB_YCSB_ENABLE_BATCH_TIMELINE
		if (config_.selected_cc == SUBSTREAM) {
			std::vector<const YCSBBatchTimelineRecord *> timeline;
			for (const auto &worker: workers_) {
				const auto &records = static_cast<const YCSBGpuWorker<HeaderPolicy> &>(*worker).BatchTimeline();
				for (const auto &record: records) timeline.push_back(&record);
			}
			ExportYCSBBatchTimeline(std::move(timeline), config_);
		}
#endif
		// 简单的统计输出
		std::cout << "--- YCSB Statistics ---" << std::endl;
		// 遍历 workers_ 收集 stats_
		uint64_t total_commits = 0;
		uint64_t total_aborts = 0;
		for (auto &w: workers_) {
			total_commits += w->GetStats().commits;
			total_aborts += w->GetStats().aborts;
		}
		std::cout << "Total Commits     : " << total_commits << std::endl;
		std::cout << "Total Aborts      : " << total_aborts << std::endl;
		std::cout << "Total Throughput  : " << (double) total_commits / config_.duration_seconds << " txns/sec" <<
				std::endl;
		std::cout << "Statistics for each worker:" << std::endl;
		for (auto &w: workers_) {
			w->PrintStats();
		}
		PrintSeparator();
	}
};
#endif //YCSB_WORKLOAD_H

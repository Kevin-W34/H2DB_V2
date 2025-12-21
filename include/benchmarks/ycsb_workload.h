#pragma once

#ifndef YCSB_WORKLOAD_H
#define YCSB_WORKLOAD_H

#include "print.h"
#include "workload.h"
#include "ycsb_database.h"
#include "ycsb_worker.h"
#include "ycsb_random.h" // 假设有一个随机数生成器

template<class HeaderPolicy>
class YCSBCPUWorkload : public Workload {
public:
	YCSBCPUWorkload(const WorkloadConfig &config, Database *db)
		: Workload(config, db),
		  zipf_gen_(0, config.scale_factor * YCSB_SF - 1, config.txn_dist) {
	}

protected:
	YCSBRandom rng_;
	ScrambledZipfianGenerator zipf_gen_;

	std::unique_ptr<Worker> CreateWorker(uint32_t id) override {
		return std::make_unique<YCSBCpuWorker<HeaderPolicy> >(id, this, db_, zipf_gen_);
	}

	void LoadData() override {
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
		std::cout << "Total Throughput  : " << (double) total_commits / config_.duration_seconds << " txns/sec" <<
				std::endl;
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
		  zipf_gen_(0, config.scale_factor * YCSB_SF - 1, config.txn_dist) {
	}

protected:
	YCSBRandom rng_;
	ScrambledZipfianGenerator zipf_gen_;

	std::unique_ptr<Worker> CreateWorker(uint32_t id) override {
		return std::make_unique<YCSBGpuWorker<HeaderPolicy> >(id, this, db_, zipf_gen_);
	}

	void LoadData() override {
		auto ycsb_db = static_cast<YCSBDatabase<HeaderPolicy> *>(db_);
		if (!ycsb_db)throw std::runtime_error("Invalid Database Type");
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

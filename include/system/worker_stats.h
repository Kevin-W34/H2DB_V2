#pragma once

#ifndef WORKER_STATS_H
#define WORKER_STATS_H

#include <algorithm>
#include <cstdint>
#include <chrono>
#include <iostream>
#include <vector>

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

	std::vector<double> latencies;
	std::vector<double> batch_latencies;
	std::vector<double> contention_rates;
	std::vector<double> hot_access_rates;
	std::vector<double> max_key_share_rates;

	uint64_t contention_samples{0};
	uint64_t total_requests_sampled{0};
	uint64_t total_unique_keys{0};
	uint64_t total_hot_keys{0};
	uint64_t total_hot_accesses{0};
	uint64_t max_observed_key_frequency{0};

	double accumulated_contention_rate{0.0};
	double accumulated_hot_access_rate{0.0};
	double accumulated_max_key_share_rate{0.0};

	static double percentile(const std::vector<double> &samples, double ratio) {
		if (samples.empty()) return 0.0;
		size_t idx = static_cast<size_t>(ratio * static_cast<double>(samples.size() - 1));
		return samples[idx];
	}

	void sort_latencies() {
		std::sort(latencies.begin(), latencies.end());
		std::sort(batch_latencies.begin(), batch_latencies.end());
		std::sort(contention_rates.begin(), contention_rates.end());
		std::sort(hot_access_rates.begin(), hot_access_rates.end());
		std::sort(max_key_share_rates.begin(), max_key_share_rates.end());
	}

	void print_latencies(const char *sample_label = nullptr) const {
		const auto &samples = !latencies.empty() ? latencies : batch_latencies;
		if (samples.empty()) {
			std::cout << "No latency data available." << std::endl;
			return;
		}

		const char *label = sample_label != nullptr
			                    ? sample_label
			                    : (!latencies.empty() ? "Txn" : "Batch");

		double p50 = percentile(samples, 0.50);
		double p90 = percentile(samples, 0.90);
		double p99 = percentile(samples, 0.99);

		std::cout << "    Latency (" << label << ", us) -> P50: " << p50
				<< ", P90: " << p90
				<< ", P99: " << p99
				<< ", Max: " << samples.back() << std::endl;
	}

	void record_contention_sample(uint64_t request_count,
	                              uint64_t unique_key_count,
	                              uint64_t hot_key_count,
	                              uint64_t hot_access_count,
	                              uint64_t max_key_frequency) {
		if (request_count == 0) return;

		++contention_samples;
		total_requests_sampled += request_count;
		total_unique_keys += unique_key_count;
		total_hot_keys += hot_key_count;
		total_hot_accesses += hot_access_count;
		max_observed_key_frequency = std::max(max_observed_key_frequency, max_key_frequency);

		const double contention_rate = 100.0 * static_cast<double>(request_count - unique_key_count) /
		                               static_cast<double>(request_count);
		const double hot_access_rate = 100.0 * static_cast<double>(hot_access_count) /
		                               static_cast<double>(request_count);
		const double max_key_share_rate = 100.0 * static_cast<double>(max_key_frequency) /
		                                  static_cast<double>(request_count);

		accumulated_contention_rate += contention_rate;
		accumulated_hot_access_rate += hot_access_rate;
		accumulated_max_key_share_rate += max_key_share_rate;

		contention_rates.push_back(contention_rate);
		hot_access_rates.push_back(hot_access_rate);
		max_key_share_rates.push_back(max_key_share_rate);
	}

	void print_contention(const char *sample_label = nullptr) const {
		if (contention_samples == 0 || contention_rates.empty()) {
			std::cout << "    No contention data available." << std::endl;
			return;
		}

		const char *label = sample_label != nullptr ? sample_label : "Sample";
		const double avg_unique_keys = static_cast<double>(total_unique_keys) /
		                               static_cast<double>(contention_samples);
		const double avg_hot_keys = static_cast<double>(total_hot_keys) /
		                            static_cast<double>(contention_samples);

		std::cout << "    Contention (" << label << ") -> AvgDupRate: "
				<< accumulated_contention_rate / static_cast<double>(contention_samples) << "%"
				<< ", AvgHotAccess: "
				<< accumulated_hot_access_rate / static_cast<double>(contention_samples) << "%"
				<< ", AvgUniqueKeys: " << avg_unique_keys
				<< ", AvgHotKeys: " << avg_hot_keys
				<< ", MaxKeyFreq: " << max_observed_key_frequency << std::endl;

		std::cout << "    Contention Tail (%) -> P50: " << percentile(contention_rates, 0.50)
				<< ", P90: " << percentile(contention_rates, 0.90)
				<< ", P99: " << percentile(contention_rates, 0.99) << std::endl;
		std::cout << "    Hot Access Tail (%) -> P50: " << percentile(hot_access_rates, 0.50)
				<< ", P90: " << percentile(hot_access_rates, 0.90)
				<< ", P99: " << percentile(hot_access_rates, 0.99) << std::endl;
		std::cout << "    Max Key Share (%) -> P50: " << percentile(max_key_share_rates, 0.50)
				<< ", P90: " << percentile(max_key_share_rates, 0.90)
				<< ", P99: " << percentile(max_key_share_rates, 0.99) << std::endl;
	}
};
#endif //WORKER_STATS_H

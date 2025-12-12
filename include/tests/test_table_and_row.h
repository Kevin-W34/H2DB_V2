#pragma once

#ifndef TEST_TABLE_AND_ROW_H
#define TEST_TABLE_AND_ROW_H

#include <iostream>
#include <vector>
#include <thread>
#include <chrono>
#include <random>
#include <atomic>
#include <iomanip>
#include "table.h"
#include "table_chm.h"
#include "row.h"
#include "cc_headers.h"
#include "memory_pool.h"
#include "bind_core.h"

// 模拟一个 64 字节的行数据
struct alignas(64) BenchRow {
	uint64_t id;
	uint64_t value1;
	uint64_t value2;
	char padding[40];
};

// 配置参数
const int NUM_THREADS = 4;
const int NUM_KEYS = 1000000; // 100万数据
const int DURATION_SECONDS = 5;

// =================================================================
// 通用测试模板
// =================================================================
template<typename SchemaType, typename HeaderPolicy>
void run_benchmark_for_table(const std::string &table_name) {
	std::cout << "\n=========================================================\n"
			<< "  Benchmarking Table Type: " << table_name
			<< "\n=========================================================\n";

	Table_CHM<SchemaType, HeaderPolicy> table;

	// 1. 插入性能测试
	std::cout << "[Bench] Pre-populating " << NUM_KEYS << " keys using " << NUM_THREADS << " threads..." << std::endl;
	auto start_insert = std::chrono::high_resolution_clock::now();
	std::vector<std::thread> threads_insert;
	for (int t = 0; t < NUM_THREADS; ++t) {
		threads_insert.emplace_back([&, t]() {
			int chunk_size = NUM_KEYS / NUM_THREADS;
			int start_key = t * chunk_size;
			int end_key = (t == NUM_THREADS - 1) ? NUM_KEYS : start_key + chunk_size;

			for (int k = start_key; k < end_key; ++k) {
				BenchRow row{};
				row.id = k;
				row.value1 = k * 2;
				table.insert(k, row);
			}
		});
	}
	for (auto &t: threads_insert) t.join();
	auto end_insert = std::chrono::high_resolution_clock::now();
	std::chrono::duration<double> diff_insert = end_insert - start_insert;
	std::cout << "  -> Time: " << diff_insert.count() << "s" << std::endl;
	std::cout << "  -> Throughput: " << (NUM_KEYS / diff_insert.count()) / 1000000.0 << " M ops/sec" << std::endl;

	// 2. 读密集型负载测试 (90% Get, 10% Update)
	std::cout << "[Bench] Read-Heavy Workload (90% Get, 10% Update) for " << DURATION_SECONDS << "s..." << std::endl;
	std::atomic<bool> running{true};
	std::atomic<uint64_t> total_ops{0};
	std::vector<std::thread> threads_read;
	auto start_read = std::chrono::high_resolution_clock::now();
	for (int t = 0; t < NUM_THREADS; ++t) {
		threads_read.emplace_back([&, t]() {
			bind_core(t);
			std::mt19937 rng(t + 12345);
			std::uniform_int_distribution<int> key_dist(0, NUM_KEYS - 1);
			std::uniform_int_distribution<int> op_dist(0, 99);
			uint64_t local_ops = 0;
			while (running.load(std::memory_order_relaxed)) {
				int key = key_dist(rng);
				int op = op_dist(rng);
				if (op < 90) {
					// 90% Select
					auto res = table.get_row(key); // 使用 get_row 避免数据拷贝
					if (res.raw() != nullptr) {
						volatile uint64_t val = res.template body<SchemaType>()->value1;
						(void) val;
					}
				} else {
					// 10% Update (注意: 这里的 update 并非原子的，仅为压力测试)
					BenchRow new_row{};
					new_row.id = key;
					new_row.value1 = key * 3;
					table.update(key, new_row); // 假设 update 存在且高效
				}
				local_ops++;
			}
			total_ops += local_ops;
		});
	}
	std::this_thread::sleep_for(std::chrono::seconds(DURATION_SECONDS));
	running = false;
	for (auto &t: threads_read) t.join();
	auto end_read = std::chrono::high_resolution_clock::now();
	std::chrono::duration<double> diff_read = end_read - start_read;
	std::cout << "  -> Total Ops: " << total_ops << std::endl;
	std::cout << "  -> Throughput: " << (total_ops / diff_read.count()) / 1000000.0 << " M ops/sec" << std::endl;

	// 3. 全表导出测试
	std::cout << "[Bench] Export All (Full Table Scan)..." << std::endl;
	auto start_export = std::chrono::high_resolution_clock::now();
	auto rows = table.export_all();
	auto end_export = std::chrono::high_resolution_clock::now();
	std::chrono::duration<double> diff_export = end_export - start_export;
	std::cout << "  -> Rows exported: " << rows.size() << std::endl;
	std::cout << "  -> Time: " << diff_export.count() << "s" << std::endl;
}

// =================================================================
// 可供 Main 调用的测试函数
// =================================================================

// 测试基于 std::unordered_map 的 Table
inline void run_std_map_table_tests() {
	run_benchmark_for_table<BenchRow, BasicHeader>("Table (std::unordered_map)");
}

// 测试基于 tbb::concurrent_hash_map 的 Table
inline void run_tbb_chm_table_tests() {
	run_benchmark_for_table<BenchRow, BasicHeader>("Table_CHM (tbb::concurrent_hash_map)");
}

void test_table_and_row();

#endif //TEST_TABLE_AND_ROW_H

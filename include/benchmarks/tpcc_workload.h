#pragma once
#ifndef TPCC_WORKLOAD_H
#define TPCC_WORKLOAD_H

#include "experiment_config.h"

#include "print.h"
#include "workload.h"
#include "tpcc_database.h"
#include "tpcc_worker.h"
#include "tpcc_random.h" // 假设有一个随机数生成器

template<class HeaderPolicy, bool FullTPCC = false>
class TPCCCPUWorkload : public Workload {
public:
	TPCCCPUWorkload(const WorkloadConfig &config, Database *db)
		: Workload(config, db) {
	}

protected:
	TPCCRandom rng_; // 假设的随机数类

	// 工厂方法实现
	std::unique_ptr<Worker> CreateWorker(uint32_t id) override {
		return std::make_unique<TPCCCpuWorker<HeaderPolicy, FullTPCC> >(id, this, db_);
	}

	void LoadData() override {
		auto tpcc_db = static_cast<TPCCDatabase<HeaderPolicy, FullTPCC> *>(db_);
		if (!tpcc_db) throw std::runtime_error("Invalid Database Type");

		// 1. Load Items (固定 100,000)
		{
			std::vector<ITEM_Table> items;
			items.reserve(MAX_ITEMS);
			for (int i = 1; i <= MAX_ITEMS; ++i) {
				ITEM_Table item{};
				item.I_ID = i;
				item.I_PRICE = 10;
				// ... 填充其他字段 ...
				items.push_back(item);
			}
			tpcc_db->BulkLoad(tpcc_db->tbl_item_, items, [](const ITEM_Table &i) { return MakeItemKey(i.I_ID); });
		}

		// 2. Load Warehouses
		int num_warehouses = config_.scale_factor; // 假设 scale_factor = num_warehouses
		std::vector<WAREHOUSE_Table> warehouses;
		for (int w = 1; w <= num_warehouses; ++w) {
			WAREHOUSE_Table wh{};
			wh.W_ID = w;
			wh.W_TAX = 0.2;
			wh.W_YTD = 300000.0;
			// ...
			warehouses.push_back(wh);

			// Load Stock for this warehouse
			LoadStock(tpcc_db, w);
			// Load Districts for this warehouse
			LoadDistricts(tpcc_db, w);
		}
		tpcc_db->BulkLoad(tpcc_db->tbl_warehouse_, warehouses,
		                  [](const WAREHOUSE_Table &w) { return MakeWarehouseKey(w.W_ID); });

		tpcc_db->tbl_warehouse_->prepare_dense_lookup(MakeWarehouseKey(1));
		tpcc_db->tbl_district_->prepare_dense_lookup(MakeDistrictKey(1, 1));
		tpcc_db->tbl_customer_->prepare_dense_lookup(MakeCustomerKey(1, 1, 1));
		tpcc_db->tbl_stock_->prepare_dense_lookup(MakeStockKey(1, 1));
		tpcc_db->tbl_item_->prepare_dense_lookup(MakeItemKey(1));

		ResetTempMemory(); // 清理临时内存
	}

	void LoadStock(Database *db, int w_id) {
		auto tpcc_db = static_cast<TPCCDatabase<HeaderPolicy, FullTPCC> *>(db_);
		if (!tpcc_db) throw std::runtime_error("Invalid Database Type");

		std::vector<STOCK_Table> stocks;
		stocks.reserve(MAX_ITEMS);
		for (int i = 1; i <= MAX_ITEMS; ++i) {
			STOCK_Table s{};
			s.S_I_ID = i;
			s.S_W_ID = w_id;
			s.S_QUANTITY = 100; // 随机
			stocks.push_back(s);
		}
		tpcc_db->BulkLoad(tpcc_db->tbl_stock_, stocks, [](const STOCK_Table &s) {
			return MakeStockKey(s.S_W_ID, s.S_I_ID);
		});
	}

	void LoadDistricts(Database *db, int w_id) {
		auto tpcc_db = static_cast<TPCCDatabase<HeaderPolicy, FullTPCC> *>(db_);
		if (!tpcc_db) throw std::runtime_error("Invalid Database Type");

		std::vector<DISTRICT_Table> districts;
		for (int d = 1; d <= DIST_PER_WH; ++d) {
			DISTRICT_Table dist{};
			dist.D_ID = d;
			dist.D_W_ID = w_id;
			dist.D_YTD = 30000.0f;
			dist.D_NEXT_O_ID = 3001;
			districts.push_back(dist);

			// Load Customers for this district
			LoadCustomers(db, w_id, d);
		}
		tpcc_db->BulkLoad(tpcc_db->tbl_district_, districts, [](const DISTRICT_Table &d) {
			return MakeDistrictKey(d.D_W_ID, d.D_ID);
		});
	}

	void LoadCustomers(Database *db, int w_id, int d_id) {
		auto tpcc_db = static_cast<TPCCDatabase<HeaderPolicy, FullTPCC> *>(db_);
		if (!tpcc_db) throw std::runtime_error("Invalid Database Type");

		std::vector<CUSTOMER_Table> customers;
		customers.reserve(CUST_PER_DIST);
		for (int c = 1; c <= CUST_PER_DIST; ++c) {
			CUSTOMER_Table cust{};
			cust.C_ID = c;
			cust.C_D_ID = d_id;
			cust.C_W_ID = w_id;
			int num = rng_.NURand(255, 0, 999);
			std::string last_name = rng_.GetLastName(num); // 假设 GetLastName 返回 string
			std::memcpy(cust.C_LAST, last_name.c_str(), 16);
			cust.C_LAST_int = num;
			// ...
			customers.push_back(cust);
			tpcc_db->InsertCustomerLastNameIndex(w_id, d_id, cust.C_LAST, c);
		}
		tpcc_db->BulkLoad(tpcc_db->tbl_customer_, customers, [](const CUSTOMER_Table &c) {
			return MakeCustomerKey(c.C_W_ID, c.C_D_ID, c.C_ID);
		});
	}

	void CalculateAndReportStats() override {
		// 简单的统计输出
		std::cout << "--- TPC-C Statistics ---" << std::endl;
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

template<class HeaderPolicy, bool FullTPCC = false>
class TPCCGPUWorkload : public Workload {
public:
	TPCCGPUWorkload(const WorkloadConfig &config, Database *db)
		: Workload(config, db) {
	}

protected:
	TPCCRandom rng_; // 假设的随机数类

	// 工厂方法实现
	std::unique_ptr<Worker> CreateWorker(uint32_t id) override {
		return std::make_unique<TPCCGpuWorker<HeaderPolicy, FullTPCC> >(id, this, db_);
	}

	void LoadData() override {
		auto tpcc_db = static_cast<TPCCDatabase<HeaderPolicy, FullTPCC> *>(db_);
		if (!tpcc_db) throw std::runtime_error("Invalid Database Type");

		// 1. Load Items (固定 100,000)
		{
			std::vector<ITEM_Table> items;
			items.reserve(MAX_ITEMS);
			for (int i = 1; i <= MAX_ITEMS; ++i) {
				ITEM_Table item{};
				item.I_ID = i;
				item.I_PRICE = 10;
				// ... 填充其他字段 ...
				items.push_back(item);
			}
			tpcc_db->BulkLoad(tpcc_db->tbl_item_, items, [](const ITEM_Table &i) { return MakeItemKey(i.I_ID); });
		}

		// 2. Load Warehouses
		int num_warehouses = config_.scale_factor; // 假设 scale_factor = num_warehouses
		std::vector<WAREHOUSE_Table> warehouses;
		for (int w = 1; w <= num_warehouses; ++w) {
			WAREHOUSE_Table wh{};
			wh.W_ID = w;
			wh.W_TAX = 0.2;
			wh.W_YTD = 300000.0;
			// ...
			warehouses.push_back(wh);

			// Load Stock for this warehouse
			LoadStock(tpcc_db, w);
			// Load Districts for this warehouse
			LoadDistricts(tpcc_db, w);
		}
		tpcc_db->BulkLoad(tpcc_db->tbl_warehouse_, warehouses,
		                  [](const WAREHOUSE_Table &w) { return MakeWarehouseKey(w.W_ID); });

		ResetTempMemory(); // 清理临时内存
	}

	void LoadStock(Database *db, int w_id) {
		auto tpcc_db = static_cast<TPCCDatabase<HeaderPolicy, FullTPCC> *>(db_);
		if (!tpcc_db) throw std::runtime_error("Invalid Database Type");

		std::vector<STOCK_Table> stocks;
		stocks.reserve(MAX_ITEMS);
		for (int i = 1; i <= MAX_ITEMS; ++i) {
			STOCK_Table s{};
			s.S_I_ID = i;
			s.S_W_ID = w_id;
			s.S_QUANTITY = 100; // 随机
			stocks.push_back(s);
		}
		tpcc_db->BulkLoad(tpcc_db->tbl_stock_, stocks, [](const STOCK_Table &s) {
			return MakeStockKey(s.S_W_ID, s.S_I_ID);
		});
	}

	void LoadDistricts(Database *db, int w_id) {
		auto tpcc_db = static_cast<TPCCDatabase<HeaderPolicy, FullTPCC> *>(db_);
		if (!tpcc_db) throw std::runtime_error("Invalid Database Type");

		std::vector<DISTRICT_Table> districts;
		for (int d = 1; d <= DIST_PER_WH; ++d) {
			DISTRICT_Table dist{};
			dist.D_ID = d;
			dist.D_W_ID = w_id;
			dist.D_YTD = 30000.0f;
			dist.D_NEXT_O_ID = 3001;
			districts.push_back(dist);

			// Load Customers for this district
			LoadCustomers(db, w_id, d);
		}
		tpcc_db->BulkLoad(tpcc_db->tbl_district_, districts, [](const DISTRICT_Table &d) {
			return MakeDistrictKey(d.D_W_ID, d.D_ID);
		});
	}

	void LoadCustomers(Database *db, int w_id, int d_id) {
		auto tpcc_db = static_cast<TPCCDatabase<HeaderPolicy, FullTPCC> *>(db_);
		if (!tpcc_db) throw std::runtime_error("Invalid Database Type");

		std::vector<CUSTOMER_Table> customers;
		customers.reserve(CUST_PER_DIST);
		for (int c = 1; c <= CUST_PER_DIST; ++c) {
			CUSTOMER_Table cust{};
			cust.C_ID = c;
			cust.C_D_ID = d_id;
			cust.C_W_ID = w_id;
			int num = rng_.NURand(255, 0, 999);
			std::string last_name = rng_.GetLastName(num); // 假设 GetLastName 返回 string
			std::strncpy(cust.C_LAST, last_name.c_str(), 16);
			cust.C_LAST_int = num;
			// ...
			customers.push_back(cust);
			tpcc_db->InsertCustomerLastNameIndex(w_id, d_id, cust.C_LAST, c);
		}
		tpcc_db->BulkLoad(tpcc_db->tbl_customer_, customers, [](const CUSTOMER_Table &c) {
			return MakeCustomerKey(c.C_W_ID, c.C_D_ID, c.C_ID);
		});
	}

	void CalculateAndReportStats() override {
		// 简单的统计输出
		std::cout << "--- TPC-C Statistics ---" << std::endl;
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
#if H2DB_ENABLE_LATENCY_STATS
		// Pool actual batch samples so multi-worker percentiles are not averages
		// of per-worker percentiles. Samples include generation and lock waiting.
		WorkerStats combined;
		double batch_latency_sum = 0.0;
		for (const auto &w : workers_) {
			const auto &samples = w->GetStats().batch_latencies;
			combined.batch_latencies.insert(combined.batch_latencies.end(), samples.begin(), samples.end());
			for (double sample : samples) batch_latency_sum += sample;
		}
		combined.sort_latencies();
		combined.print_latencies("All workers Batch");
		std::cout << "Batch Latency Samples: " << combined.batch_latencies.size() << std::endl;
		if (!combined.batch_latencies.empty())
			std::cout << "Batch Latency Mean (us): " << batch_latency_sum / combined.batch_latencies.size() << std::endl;
#endif
		std::cout << "Statistics for each worker:" << std::endl;
		for (auto &w: workers_) {
			w->PrintStats();
		}
		PrintSeparator();
	}
};

#endif // TPCC_WORKLOAD_H

#pragma once
#ifndef TPCC_WORKER_H
#define TPCC_WORKER_H

#include "experiment_config.h"

#include "cc_factory.h"
#include "worker.h"
#include "tpcc_database.h"
#include "tpcc_query.h"
#include "tpcc_random.h"
#include "gpu_interface.h"

template<typename HeaderPolicy>
class TPCCCpuWorker : public Worker {
public:
	TPCCCpuWorker(uint32_t id, Workload *wl, Database *db)
		: Worker(id, wl, db), rng_(id) {
	}

	void Init() override {
	}

	void clear() override {
	}

	void PrintStats() const override {
		auto total_txns = stats_.commits + stats_.aborts;
		std::cout << "  TPCCCPUWorker " << GetThreadId() << ":" << std::endl;
		std::cout << "    total txns: " << total_txns
				<< ", commits: " << stats_.commits
				<< ", aborts: " << stats_.aborts << std::endl;
		std::cout << "    avg gen time    : " << stats_.gen_time / total_txns << "ns" << std::endl;
		std::cout << "    avg exec time   : " << stats_.exec_time / total_txns << "μs" << std::endl;
#if H2DB_ENABLE_LATENCY_STATS
		stats_.print_latencies();
#endif
	}

protected:
	TPCCRandom rng_; // 假设的随机数类
	TPCC_Neworder_query neworder_query_{};
	TPCC_Payment_query payment_query_{};

	void RunBenchmark() override {
		while (running_.load(std::memory_order_acquire)) {
			// 1. 事务开始前重置内存池
			// ResetMemoryPool();

			// 2. 生成随机事务类型
			const auto txn_type = rng_.Uniform(1, 100);
			bool commit = false;
#if H2DB_ENABLE_LATENCY_STATS
			auto start = std::chrono::high_resolution_clock::now();
#endif
			cc_manager_->begin();
			if (txn_type <= 50) {
				GenNeworder();
				commit = RunNeworder();
			} else {
				GenPayment();
				commit = RunPayment();
			}

			if (commit) {
				commit = cc_manager_->commit();
			}

			if (!commit) {
				cc_manager_->abort();
			}

			if (cc_manager_->should_reset_memory()) {
				ResetMemoryPool();
			}
#if H2DB_ENABLE_LATENCY_STATS
			auto stop = std::chrono::high_resolution_clock::now();
			stats_.latencies.push_back(std::chrono::duration_cast<std::chrono::microseconds>(stop - start).count());
#endif
		}
#if H2DB_ENABLE_LATENCY_STATS
		stats_.sort_latencies();
#endif
		stats_.commits = cc_manager_->get_commit();
		stats_.aborts = cc_manager_->get_abort();
	}

	void GenNeworder() {
		auto start = std::chrono::high_resolution_clock::now();
		std::memset(&neworder_query_, 0, sizeof(TPCC_Neworder_query));
		// 2. 获取配置
		const auto &config = workload_->GetConfig();
		uint32_t scale_factor = config.scale_factor;
		// 3. 生成基础 ID
		neworder_query_.no_w_id = rng_.Uniform(1, scale_factor);
		neworder_query_.no_d_id = rng_.Uniform(1, DIST_PER_WH);
		neworder_query_.no_c_id = rng_.NURand(1023, 1, CUST_PER_DIST);
		neworder_query_.no_ol_cnt = rng_.Uniform(MIN_OL_CNT, MAX_OL_CNT);

		// 4. 决定是否回滚 (1% 概率)
		neworder_query_.no_all_local = true;
		// 5. 生成 Order Lines
		// 这里我们直接填充 neworder_query_ 中的固定大小数组，完全不需要 vector
		for (uint32_t i = 0; i < neworder_query_.no_ol_cnt; ++i) {
			neworder_query_.no_i_id[i] = rng_.NURand(8191, 1, MAX_ITEMS);
			// Supply Warehouse ID 生成
			if (rng_.Uniform(1, 100) == 1 && scale_factor > 1) {
				uint32_t remote_w_id;
				do {
					remote_w_id = rng_.Uniform(1, scale_factor);
				} while (remote_w_id == neworder_query_.no_w_id);

				neworder_query_.no_s_w_id[i] = remote_w_id;
				neworder_query_.no_all_local = false;
			} else {
				neworder_query_.no_s_w_id[i] = neworder_query_.no_w_id;
			}
			// Quantity
			neworder_query_.no_qty[i] = rng_.Uniform(1, 10);
		}
		auto stop = std::chrono::high_resolution_clock::now();
		stats_.gen_time += std::chrono::duration_cast<std::chrono::nanoseconds>(stop - start).count();
	}

	// ==========================================
	// NewOrder Transaction Implementation
	// ==========================================
	bool RunNeworder() {
		auto tpcc_db = static_cast<TPCCDatabase<HeaderPolicy> *>(db_);
		if (!tpcc_db) {
			throw std::runtime_error("Invalid Database Type");
		}

		auto start = std::chrono::high_resolution_clock::now();

		// Shorthands for query data
		const auto w_id = neworder_query_.no_w_id;
		const auto d_id = neworder_query_.no_d_id;
		const auto c_id = neworder_query_.no_c_id;
		const auto ol_cnt = neworder_query_.no_ol_cnt;

		// 1. Get Warehouse, District, and Customer
		// CONCURRENCY-CONTROL: Read on Warehouse table
		auto warehouse_handle = tpcc_db->template get_table<WAREHOUSE_Table, HeaderPolicy, Table_CHM>("warehouse")
				->get_row(MakeWarehouseKey(w_id));
		WAREHOUSE_Table warehouse{};
		auto rc = cc_manager_->read(warehouse_handle, warehouse);
		if (rc == RC::ABORT) {
			return false;
		}
		// CONCURRENCY-CONTROL: Read and then write on District table
		auto district_handle = tpcc_db->template get_table<DISTRICT_Table, HeaderPolicy, Table_CHM>("district")->
				get_row(MakeDistrictKey(w_id, d_id));
		DISTRICT_Table district{};
		rc = cc_manager_->read(district_handle, district);
		if (rc == RC::ABORT) {
			return false;
		}

		// auto o_id = district.D_NEXT_O_ID++;
		// // CONCURRENCY-CONTROL: Update District table
		// rc = cc_manager_->update(district_handle, district);
		// if (rc == RC::ABORT) {
		// 	return false;
		// }

		// CONCURRENCY-CONTROL: Read on Customer table
		auto customer_handle = tpcc_db->template get_table<CUSTOMER_Table, HeaderPolicy, Table_CHM>("customer")
				->get_row(MakeCustomerKey(w_id, d_id, c_id));
		CUSTOMER_Table customer{};
		rc = cc_manager_->read(customer_handle, customer);
		if (rc == RC::ABORT) {
			return false;
		}

		// // 2. Create NewOrder and Order
		// auto neworder = NEWORDER_Table{
		// 	.NO_O_ID = o_id,
		// 	.NO_D_ID = d_id,
		// 	.NO_W_ID = w_id,
		// };
		// // CONCURRENCY-CONTROL: Insert into NewOrder table
		// // 1. 获取 Table 指针
		// auto neworder_handle = tpcc_db->template get_table<NEWORDER_Table, HeaderPolicy, Table_CHM>("neworder")
		// 		->insert_handle(MakeNeworderKey(w_id, d_id, o_id));
		// rc = cc_manager_->insert(neworder_handle, neworder);
		// if (rc == RC::ABORT) {
		// 	return false;
		// }
		//
		// auto order = ORDER_Table{
		// 	.O_ID = o_id,
		// 	.O_C_ID = c_id,
		// 	.O_D_ID = d_id,
		// 	.O_W_ID = w_id,
		// 	.O_ENTRY_D = static_cast<uint64_t>(time(nullptr)),
		// 	.O_CARRIER_ID = 0,
		// 	.O_OL_CNT = static_cast<uint8_t>(ol_cnt),
		// 	.O_ALL_LOCAL = static_cast<uint8_t>(neworder_query_.no_all_local),
		// };
		// // CONCURRENCY-CONTROL: Insert into Order table
		// auto order_handle = tpcc_db->template get_table<ORDER_Table, HeaderPolicy, Table_CHM>("order")->
		// 		insert_handle(MakeOrderKey(w_id, d_id, o_id));
		// rc = cc_manager_->insert(order_handle, order);
		// if (rc == RC::ABORT) {
		// 	return false;
		// }

		// 3. Process each Order-Line
		// double total_amount = 0;
		for (uint32_t i = 0; i < ol_cnt; ++i) {
			const auto ol_i_id = neworder_query_.no_i_id[i];
			const auto ol_s_w_id = neworder_query_.no_s_w_id[i];
			const auto ol_qty = neworder_query_.no_qty[i];

			// CONCURRENCY-CONTROL: Read on Item table
			auto item_handle = tpcc_db->template get_table<ITEM_Table, HeaderPolicy, Table_CHM>("item")->
					get_row(MakeItemKey(ol_i_id));
			ITEM_Table item{};
			rc = cc_manager_->read(item_handle, item);
			if (rc == RC::ABORT) {
				return false;
			}
			auto i_price = item.I_PRICE;

			// CONCURRENCY-CONTROL: Read and then write on Stock table
			auto stock_handle = tpcc_db->template get_table<STOCK_Table, HeaderPolicy, Table_CHM>("stock")->
					get_row(MakeStockKey(ol_s_w_id, ol_i_id));
			STOCK_Table stock{};
			rc = cc_manager_->read(stock_handle, stock);
			if (rc == RC::ABORT) {
				return false;
			}

			stock.S_QUANTITY -= ol_qty;
			stock.S_YTD += ol_qty * i_price;
			++stock.S_ORDER_CNT;
			if (ol_s_w_id != w_id) {
				++stock.S_REMOTE_CNT;
			}
			// CONCURRENCY-CONTROL: Update Stock table
			rc = cc_manager_->update(stock_handle, stock);
			if (rc == RC::ABORT) {
				return false;
			}

			// double ol_amount = ol_qty * item.I_PRICE;
			// total_amount += ol_amount;

			// auto orderline = ORDERLINE_Table{
			// 	.OL_O_ID = o_id,
			// 	.OL_D_ID = d_id,
			// 	.OL_W_ID = w_id,
			// 	.OL_NUMBER = static_cast<uint8_t>(i + 1),
			// 	.OL_I_ID = ol_i_id,
			// 	.OL_SUPPLY_W_ID = ol_s_w_id,
			// 	.OL_DELIVERY_D = 0,
			// 	.OL_QUANTITY = static_cast<uint8_t>(ol_qty),
			// 	.OL_AMOUNT = static_cast<float>(ol_amount),
			// };
			// // CONCURRENCY-CONTROL: Insert into OrderLine table
			// // tpcc_db->template get_table<ORDERLINE_Table, HeaderPolicy, Table_CHM>("orderline")->
			// // 		insert(MakeOrderlineKey(w_id, d_id, o_id, i + 1), orderline);
			// auto orderline_handle = tpcc_db->template get_table<ORDERLINE_Table, HeaderPolicy, Table_CHM>("orderline")
			// 		->insert_handle(MakeOrderlineKey(w_id, d_id, o_id, i + 1));
			// rc = cc_manager_->insert(orderline_handle, orderline);
			// if (rc == RC::ABORT) {
			// 	return false;
			// }
		}

		auto stop = std::chrono::high_resolution_clock::now();
		stats_.exec_time += std::chrono::duration_cast<std::chrono::microseconds>(stop - start).count();
		return true; // Commit
	}

	void GenPayment() {
		auto start = std::chrono::high_resolution_clock::now();

		// 1. 重置结构体
		std::memset(&payment_query_, 0, sizeof(TPCC_Payment_query));
		// 2. 获取配置
		const auto &config = workload_->GetConfig();
		uint32_t scale_factor = config.scale_factor;
		// 3. 生成基础 ID (Warehouse & District)
		// W_ID: [1, ScaleFactor]
		payment_query_.p_w_id = rng_.Uniform(1, scale_factor);
		// D_ID: [1, 10]
		payment_query_.p_d_id = rng_.Uniform(1, DIST_PER_WH);
		// 4. 决定客户所属的 Warehouse 和 District
		// TPC-C 4.3.1.2:
		// x% 的事务是远程支付 (x = 15 for Payment)
		// 85% 是本地仓库，15% 是远程仓库
		if (rng_.Uniform(1, 100) <= 85 || scale_factor == 1) {
			// 本地支付
			payment_query_.p_c_w_id = payment_query_.p_w_id;
			payment_query_.p_c_d_id = payment_query_.p_d_id;
		} else {
			// 远程支付：随机选择一个不同的 Warehouse
			uint32_t remote_w_id;
			do {
				remote_w_id = rng_.Uniform(1, scale_factor);
			} while (remote_w_id == payment_query_.p_w_id);

			payment_query_.p_c_w_id = remote_w_id;
			payment_query_.p_c_d_id = rng_.Uniform(1, DIST_PER_WH);
		}
		// 5. 决定通过 ID 还是 Last Name 查找客户
		// TPC-C 4.3.1.2:
		// y% 的事务通过 Last Name 查找 (y = 60 for Payment)
		if (rng_.Uniform(1, 100) <= 60) {
			// By Last Name
			payment_query_.p_by_last_name = true;

			const auto num = rng_.NURand(255, 0, 999);
			const auto last_name = rng_.GetLastName(num); // 假设 GetLastName 返回 string
			std::memcpy(payment_query_.p_c_last, last_name.c_str(), 16);

			// 也可以保存 num 以备不时之需 (调试或快速路径)
			payment_query_.p_c_last_int = num;
		} else {
			// By ID
			payment_query_.p_by_last_name = false;
			// C_ID: NURand(1023, 1, 3000)
			payment_query_.p_c_id = rng_.NURand(1023, 1, CUST_PER_DIST);
		}
		// 6. 生成支付金额 H_AMOUNT
		// [1.00, 5000.00]
		payment_query_.p_h_amount = static_cast<double>(rng_.Uniform(100, 500)) / 100.0;
		auto stop = std::chrono::high_resolution_clock::now();
		stats_.gen_time += std::chrono::duration_cast<std::chrono::nanoseconds>(stop - start).count();
	}

	// ==========================================
	// Payment Transaction Implementation
	// ==========================================
	bool RunPayment() {
		auto tpcc_db = static_cast<TPCCDatabase<HeaderPolicy> *>(db_);
		if (!tpcc_db) throw std::runtime_error("Invalid Database Type");
		auto start = std::chrono::high_resolution_clock::now();
		// Shorthands for query data
		const auto w_id = payment_query_.p_w_id;
		const auto d_id = payment_query_.p_d_id;
		const auto c_w_id = payment_query_.p_c_w_id;
		const auto c_d_id = payment_query_.p_c_d_id;
		const auto h_amount = payment_query_.p_h_amount;
		// 1. Update Warehouse
		// CONCURRENCY-CONTROL: Read and write on Warehouse table
		auto warehouse_handle = tpcc_db->template get_table<WAREHOUSE_Table, HeaderPolicy, Table_CHM>("warehouse")
				->get_row(MakeWarehouseKey(w_id));
		WAREHOUSE_Table warehouse{};
		auto rc = cc_manager_->read(warehouse_handle, warehouse);
		if (rc == RC::ABORT) {
			return false;
		}
		warehouse.W_YTD += h_amount;

		rc = cc_manager_->update(warehouse_handle, warehouse);
		if (rc == RC::ABORT) {
			return false;
		}
		// 2. Update District
		// CONCURRENCY-CONTROL: Read and write on District table
		auto district_handle = tpcc_db->template get_table<DISTRICT_Table, HeaderPolicy, Table_CHM>("district")
				->get_row(MakeDistrictKey(w_id, d_id));
		DISTRICT_Table district{};
		rc = cc_manager_->read(district_handle, district);
		if (rc == RC::ABORT) {
			return false;
		}
		district.D_YTD += h_amount;

		rc = cc_manager_->update(district_handle, district);
		if (rc == RC::ABORT) {
			return false;
		}

		// 3. Get Customer
		uint32_t c_id{0};
		if (payment_query_.p_by_last_name) {
			c_id = tpcc_db->GetCustomerIdByLastName(c_w_id, c_d_id, payment_query_.p_c_last);
		} else {
			c_id = payment_query_.p_c_id;
		}

		// CONCURRENCY-CONTROL: Read Customer
		auto customer_handle = tpcc_db->template get_table<CUSTOMER_Table, HeaderPolicy, Table_CHM>("customer")
				->get_row(MakeCustomerKey(c_w_id, c_d_id, c_id));
		CUSTOMER_Table customer{};
		rc = cc_manager_->read(customer_handle, customer);
		if (rc == RC::ABORT) {
			return false;
		}
		// 4. Update Customer
		customer.C_BALANCE -= h_amount;
		customer.C_YTD_PAYMENT += h_amount;
		customer.C_PAYMENT_CNT += 1;

		rc = cc_manager_->update(customer_handle, customer);
		if (rc == RC::ABORT) {
			return false;
		}


		// 5. Insert History
		// HISTORY_Table history = {
		// 	.H_C_ID = c_id,
		// 	.H_C_D_ID = c_d_id,
		// 	.H_C_W_ID = c_w_id,
		// 	.H_D_ID = d_id,
		// 	.H_W_ID = w_id,
		// 	.H_DATE = static_cast<uint64_t>(time(nullptr)),
		// 	.H_AMOUNT = static_cast<double>(h_amount),
		// 	.H_DATA = 0
		// };
		//
		// auto history_handle = tpcc_db->template get_table<HISTORY_Table, HeaderPolicy, Table_CHM>("history")
		// 		->insert_handle(MakeHistoryKey(w_id, d_id, c_id, c_d_id, c_w_id)); // Hypothetical key
		//
		// rc = cc_manager_->insert(history_handle, history);
		// if (rc == RC::ABORT) {
		// 	return false;
		// }

		auto stop = std::chrono::high_resolution_clock::now();
		stats_.exec_time += std::chrono::duration_cast<std::chrono::microseconds>(stop - start).count();
		return true;
	}
};

inline static std::atomic<bool> glb_running_flag{false};
inline static std::mutex glb_tpcc_running_mtx;

template<typename HeaderPolicy>
class TPCCGpuWorker : public Worker {
public:
	TPCCGpuWorker(uint32_t id, Workload *wl, Database *db)
		: Worker(id, wl, db),
		  neworder_queries_(GetMemoryResource()),
		  payment_queries_(GetMemoryResource()) {
		batch_size_ = wl->GetConfig().batch_size;
		neworder_size_ = batch_size_ * wl->GetConfig().txn_rate;
		payment_size_ = batch_size_ - neworder_size_;
		neworder_queries_.reserve(neworder_size_);
		payment_queries_.reserve(payment_size_);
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
		std::cout << "  TPCCGPUWorker " << GetThreadId() << ":" << std::endl;
		std::cout << "    total txns: " << total_txns
				<< ", batch cnt: " << batch_cnt_
				<< ", commits: " << stats_.commits
				<< ", aborts: " << stats_.aborts << std::endl;
		std::cout << "    avg gen txn time    : " << stats_.gen_time / total_txns << "ns" << std::endl;
		std::cout << "    avg exec txn time   : " << stats_.exec_time / total_txns << "μs" << std::endl;
		std::cout << "    avg gen batch time  : " << stats_.gen_time / 1'000 / batch_cnt_ << "μs" << std::endl;
		std::cout << "    avg exec batch time : " << stats_.exec_time / batch_cnt_ << "μs" << std::endl;
#if H2DB_ENABLE_LATENCY_STATS
		stats_.print_latencies();
#endif
	}

protected:
	TPCCRandom rng_; // 假设的随机数类
	std::pmr::vector<TPCC_Neworder_query> neworder_queries_;
	std::pmr::vector<TPCC_Payment_query> payment_queries_;
	uint32_t batch_size_{0};
	uint32_t neworder_size_{0};
	uint32_t payment_size_{0};
	uint32_t commit_cnt_{0};
	uint32_t abort_cnt_{0};
	uint32_t neworder_cnt_{0};
	uint32_t payment_cnt_{0};
	uint32_t batch_cnt_{0};
	uint32_t txn_id_{0};

	void *gpu_handle_{nullptr};
	uint64_t run_time_{0};

	void RunBenchmark() override {
		while (running_.load(std::memory_order_acquire)) {
			// 1. 事务开始前重置内存池
			ResetMemoryPool();

			// 2. 生成随机事务类型
			auto start = std::chrono::high_resolution_clock::now();
			for (auto i = 0; i < batch_size_;) {
				const auto txn_type = rng_.Uniform(1, 100);

				if (txn_type <= 50 && neworder_cnt_ < neworder_size_) {
					GenNeworder();
					++neworder_cnt_;
					++i;
				} else if (txn_type > 50 && payment_cnt_ < payment_size_) {
					GenPayment();
					++payment_cnt_;
					++i;
				}
			}
			auto flag = std::chrono::high_resolution_clock::now();
			RunTxnOnGPU();
			auto stop = std::chrono::high_resolution_clock::now();
			stats_.gen_time += std::chrono::duration_cast<std::chrono::nanoseconds>(flag - start).count();
			stats_.exec_time += std::chrono::duration_cast<std::chrono::microseconds>(stop - flag).count();

#if H2DB_ENABLE_LATENCY_STATS
			stats_.batch_latencies.
					push_back(std::chrono::duration_cast<std::chrono::microseconds>(stop - start).count());
#endif
			stats_.commits += commit_cnt_;
			stats_.aborts += abort_cnt_;

			commit_cnt_ = 0;
			abort_cnt_ = 0;

			neworder_cnt_ = 0;
			payment_cnt_ = 0;
			txn_id_ = 0;

			++batch_cnt_;
			neworder_queries_.clear();
			payment_queries_.clear();
		}
#if H2DB_ENABLE_LATENCY_STATS
		stats_.sort_latencies();
#endif
	}

	void GenNeworder() {
		TPCC_Neworder_query neworder_query = {};
		// 2. 获取配置
		const auto &config = workload_->GetConfig();
		uint32_t scale_factor = config.scale_factor;
		// 3. 生成基础 ID
		neworder_query.no_w_id = rng_.Uniform(1, scale_factor);
		neworder_query.no_d_id = rng_.Uniform(1, DIST_PER_WH);
		neworder_query.no_c_id = rng_.NURand(1023, 1, CUST_PER_DIST);
		neworder_query.no_ol_cnt = rng_.Uniform(MIN_OL_CNT, MAX_OL_CNT);

		neworder_query.no_all_local = true;
		// 5. 生成 Order Lines
		// 这里我们直接填充 neworder_query_ 中的固定大小数组，完全不需要 vector
		for (uint32_t i = 0; i < neworder_query.no_ol_cnt; ++i) {
			neworder_query.no_i_id[i] = rng_.NURand(8191, 1, MAX_ITEMS);
			// Supply Warehouse ID 生成
			if (rng_.Uniform(1, 100) == 1 && scale_factor > 1) {
				uint32_t remote_w_id;
				do {
					remote_w_id = rng_.Uniform(1, scale_factor);
				} while (remote_w_id == neworder_query.no_w_id);

				neworder_query.no_s_w_id[i] = remote_w_id;
				neworder_query.no_all_local = false;
			} else {
				neworder_query.no_s_w_id[i] = neworder_query.no_w_id;
			}
			// Quantity
			neworder_query.no_qty[i] = rng_.Uniform(1, 10);
		}
		neworder_query.txn_id = txn_id_++;
		neworder_queries_.push_back(neworder_query);
	}

	void GenPayment() {
		TPCC_Payment_query payment_query_;

		// 1. 重置结构体
		std::memset(&payment_query_, 0, sizeof(TPCC_Payment_query));
		// 2. 获取配置
		const auto &config = workload_->GetConfig();
		uint32_t scale_factor = config.scale_factor;
		// 3. 生成基础 ID (Warehouse & District)
		// W_ID: [1, ScaleFactor]
		payment_query_.p_w_id = rng_.Uniform(1, scale_factor);
		// D_ID: [1, 10]
		payment_query_.p_d_id = rng_.Uniform(1, DIST_PER_WH);
		// 4. 决定客户所属的 Warehouse 和 District
		// TPC-C 4.3.1.2:
		// x% 的事务是远程支付 (x = 15 for Payment)
		// 85% 是本地仓库，15% 是远程仓库
		if (rng_.Uniform(1, 100) <= 85 || scale_factor == 1) {
			// 本地支付
			payment_query_.p_c_w_id = payment_query_.p_w_id;
			payment_query_.p_c_d_id = payment_query_.p_d_id;
		} else {
			// 远程支付：随机选择一个不同的 Warehouse
			uint32_t remote_w_id;
			do {
				remote_w_id = rng_.Uniform(1, scale_factor);
			} while (remote_w_id == payment_query_.p_w_id);

			payment_query_.p_c_w_id = remote_w_id;
			payment_query_.p_c_d_id = rng_.Uniform(1, 10);
		}
		// 5. 决定通过 ID 还是 Last Name 查找客户
		// TPC-C 4.3.1.2:
		// y% 的事务通过 Last Name 查找 (y = 60 for Payment)
		if (rng_.Uniform(1, 100) <= 60) {
			// By Last Name
			payment_query_.p_by_last_name = true;

			const auto num = rng_.NURand(255, 0, 999);
			const auto last_name = rng_.GetLastName(num); // 假设 GetLastName 返回 string
			std::memcpy(payment_query_.p_c_last, last_name.c_str(), 16);

			// 也可以保存 num 以备不时之需 (调试或快速路径)
			payment_query_.p_c_last_int = num;
		} else {
			// By ID
			payment_query_.p_by_last_name = false;
			// C_ID: NURand(1023, 1, 3000)
			payment_query_.p_c_id = rng_.NURand(1023, 1, CUST_PER_DIST);
		}
		// 6. 生成支付金额 H_AMOUNT
		// [1.00, 5000.00]
		payment_query_.p_h_amount = static_cast<double>(rng_.Uniform(100, 500)) / 100.0;

		payment_query_.txn_id = txn_id_++;
		payment_queries_.push_back(payment_query_);
	}

	void RunTxnOnGPU() {
#ifdef ENABLE_PREFETCH
		import_tpcc_queries(workload_->GetConfig(), neworder_queries_.data(),
		                    TPCC_OP::NEWORDER, gpu_handle_);
		import_tpcc_queries(workload_->GetConfig(), payment_queries_.data(),
		                    TPCC_OP::PAYMENT, gpu_handle_);
#endif
		// 锁
		{
			std::lock_guard lock(glb_tpcc_running_mtx);
#ifndef ENABLE_PREFETCH
			import_tpcc_queries(workload_->GetConfig(), neworder_queries_.data(),
								TPCC_OP::NEWORDER, gpu_handle_);
			import_tpcc_queries(workload_->GetConfig(), payment_queries_.data(),
								TPCC_OP::PAYMENT, gpu_handle_);
#endif
			run_gpu(workload_->GetConfig(), gpu_handle_,
			        db_->get_gpu_db_handle());
		}

		get_gpu_results(workload_->GetConfig(), gpu_handle_,
		                commit_cnt_, abort_cnt_);
	}
};
#endif // TPCC_WORKER_H

#include "LTPGHandle.cuh"

#include <chrono>

#include "common_gpu.cuh"

#include "GPUDatabase.cuh"

LTPGHandle::LTPGHandle(const WorkloadConfig &config)
	: config_(config), batch_size_(config.batch_size),
	  neworder_size_(batch_size_ * config.txn_rate),
	  payment_size_(batch_size_ - batch_size_ * config.txn_rate),
	  tbl_warehouse_size_(config.scale_factor),
	  tbl_district_size_(config.scale_factor * DIST_PER_WH),
	  tbl_customer_size_(config.scale_factor * DIST_PER_WH * CUST_PER_DIST),
	  tbl_history_size_(config.scale_factor * DIST_PER_WH * CUST_PER_DIST),
	  tbl_neworder_size_(config.scale_factor * DIST_PER_WH * CUST_PER_DIST),
	  tbl_order_size_(config.scale_factor * DIST_PER_WH * CUST_PER_DIST),
	  tbl_orderline_size_(config.scale_factor * DIST_PER_WH * OL_PER_DIST),
	  tbl_stock_size_(config.scale_factor * MAX_ITEMS),
	  tbl_item_size_(MAX_ITEMS),
	  tbl_ycsb_size_(config.scale_factor * YCSB_SF_UNIT_SIZE) {
	CUDA_CHECK(cudaStreamCreate(&copy_stream_));
	CUDA_CHECK(cudaStreamCreate(&exec_stream_));
	if (config_.benchmark == TPCC) {
		CUDA_CHECK(cudaMalloc(&neworder_query_d_, neworder_size_ * sizeof(TPCC_Neworder_query)));
		CUDA_CHECK(cudaMalloc(&payment_query_d_, payment_size_ * sizeof(TPCC_Payment_query)));
		CUDA_CHECK(cudaMalloc(&neworder_results_d_, neworder_size_ * sizeof(LTPG_neworder_result)));
		CUDA_CHECK(cudaMalloc(&payment_results_d_, payment_size_ * sizeof(LTPG_payment_result)));

		CUDA_CHECK(cudaStreamCreate(&n_stream_));
		CUDA_CHECK(cudaStreamCreate(&p_stream_));

		CUDA_CHECK(cudaStreamCreate(&w_n_stream_));
		CUDA_CHECK(cudaStreamCreate(&d_n_stream_));
		CUDA_CHECK(cudaStreamCreate(&c_n_stream_));
		CUDA_CHECK(cudaStreamCreate(&s_n_stream_));
		CUDA_CHECK(cudaStreamCreate(&w_p_stream_));
		CUDA_CHECK(cudaStreamCreate(&d_p_stream_));
		CUDA_CHECK(cudaStreamCreate(&c_p_stream_));

		CUDA_CHECK(cudaMalloc(&tbl_warehouse_marker_d_, tbl_warehouse_size_ * sizeof(LTPG_Conflict_Marker)));
		CUDA_CHECK(cudaMalloc(&tbl_district_marker_d_, tbl_district_size_ * sizeof(LTPG_Conflict_Marker)));
		CUDA_CHECK(cudaMalloc(&tbl_customer_marker_d_, tbl_customer_size_ * sizeof(LTPG_Conflict_Marker)));
		// CUDA_CHECK(cudaMalloc(&tbl_history_marker_d_, tbl_history_size_ * sizeof(LTPG_Conflict_Marker)));
		// CUDA_CHECK(cudaMalloc(&tbl_neworder_marker_d_, tbl_neworder_size_ * sizeof(LTPG_Conflict_Marker)));
		// CUDA_CHECK(cudaMalloc(&tbl_order_marker_d_, tbl_order_size_ * sizeof(LTPG_Conflict_Marker)));
		// CUDA_CHECK(cudaMalloc(&tbl_orderline_marker_d_, tbl_orderline_size_ * sizeof(LTPG_Conflict_Marker)));
		CUDA_CHECK(cudaMalloc(&tbl_stock_marker_d_, tbl_stock_size_ * sizeof(LTPG_Conflict_Marker)));
		CUDA_CHECK(cudaMalloc(&tbl_item_marker_d_, tbl_item_size_ * sizeof(LTPG_Conflict_Marker)));
	} else if (config_.benchmark == YCSB) {
		output_.allocate(batch_size_);
		CUDA_CHECK(cudaMalloc(&ycsb_query_d_, batch_size_ * sizeof(YCSB_query)));
		CUDA_CHECK(cudaMalloc(&tbl_ycsb_marker_d_, tbl_ycsb_size_ * sizeof(LTPG_Conflict_Marker)));
		CUDA_CHECK(cudaMalloc(&ycsb_results_d_, batch_size_ * sizeof(LTPG_ycsb_result)));
	} else {
	}

	CUDA_CHECK(cudaMallocHost(&txn_aux_h_,sizeof(LTPG_Txn_Aux)));
	txn_aux_h_->commit_cnt = 0;
	txn_aux_h_->abort_cnt = 0;
	CUDA_CHECK(cudaMalloc(&txn_aux_h_->order_id, tbl_district_size_ * sizeof(uint32_t)));
	CUDA_CHECK(cudaMalloc(&txn_aux_h_->neworder_id, tbl_district_size_ * sizeof(uint32_t)));
	CUDA_CHECK(cudaMalloc(&txn_aux_h_->history_id, tbl_district_size_ * sizeof(uint32_t)));
	CUDA_CHECK(cudaMalloc(&txn_aux_h_->orderline_id, tbl_district_size_ * sizeof(uint32_t)));
	CUDA_CHECK(cudaMalloc(&txn_aux_d_,sizeof(LTPG_Txn_Aux)));
	CUDA_CHECK(cudaMemcpy(txn_aux_d_,txn_aux_h_,
		sizeof(LTPG_Txn_Aux),cudaMemcpyHostToDevice));

	clear_auxiliary_struct();
	PrintGpuMemoryUsage();
}

LTPGHandle::~LTPGHandle() {
	CUDA_CHECK(cudaStreamDestroy(copy_stream_));
	CUDA_CHECK(cudaStreamDestroy(exec_stream_));

	if (config_.benchmark == TPCC) {
		CUDA_CHECK(cudaFree(neworder_query_d_));
		CUDA_CHECK(cudaFree(payment_query_d_));
		CUDA_CHECK(cudaFree(neworder_results_d_));
		CUDA_CHECK(cudaFree(payment_results_d_));

		CUDA_CHECK(cudaStreamDestroy(n_stream_));
		CUDA_CHECK(cudaStreamDestroy(p_stream_));

		CUDA_CHECK(cudaStreamDestroy(w_n_stream_));
		CUDA_CHECK(cudaStreamDestroy(d_n_stream_));
		CUDA_CHECK(cudaStreamDestroy(c_n_stream_));
		CUDA_CHECK(cudaStreamDestroy(s_n_stream_));
		CUDA_CHECK(cudaStreamDestroy(w_p_stream_));
		CUDA_CHECK(cudaStreamDestroy(d_p_stream_));
		CUDA_CHECK(cudaStreamDestroy(c_p_stream_));

		CUDA_CHECK(cudaFree(tbl_warehouse_marker_d_));
		CUDA_CHECK(cudaFree(tbl_district_marker_d_));
		CUDA_CHECK(cudaFree(tbl_customer_marker_d_));
		// CUDA_CHECK(cudaFree(tbl_history_marker_d_));
		// CUDA_CHECK(cudaFree(tbl_neworder_marker_d_));
		// CUDA_CHECK(cudaFree(tbl_order_marker_d_));
		// CUDA_CHECK(cudaFree(tbl_orderline_marker_d_));
		CUDA_CHECK(cudaFree(tbl_stock_marker_d_));
		CUDA_CHECK(cudaFree(tbl_item_marker_d_));
	} else if (config_.benchmark == YCSB) {
		CUDA_CHECK(cudaFree(ycsb_query_d_));
		CUDA_CHECK(cudaFree(tbl_ycsb_marker_d_));
		CUDA_CHECK(cudaFree(ycsb_results_d_));
	} else {
	}

	CUDA_CHECK(cudaFree(txn_aux_h_->order_id));
	CUDA_CHECK(cudaFree(txn_aux_h_->neworder_id));
	CUDA_CHECK(cudaFree(txn_aux_h_->history_id));
	CUDA_CHECK(cudaFree(txn_aux_h_->orderline_id));
	CUDA_CHECK(cudaFreeHost(txn_aux_h_));
	CUDA_CHECK(cudaFree(txn_aux_d_));

	PrintGpuMemoryUsage();
}

void LTPGHandle::import_tpcc(void *export_queries, TPCC_OP type) {
	auto start = std::chrono::high_resolution_clock::now();
	if (type == TPCC_OP::NEWORDER) {
		CUDA_CHECK(cudaMemcpyAsync(neworder_query_d_, export_queries,
			neworder_size_ * sizeof(TPCC_Neworder_query), cudaMemcpyHostToDevice,copy_stream_));
	} else if (type == TPCC_OP::PAYMENT) {
		CUDA_CHECK(cudaMemcpyAsync(payment_query_d_, export_queries,
			payment_size_*sizeof(TPCC_Payment_query), cudaMemcpyHostToDevice,copy_stream_));
	} else {
		std::cout << "Unsupported type" << std::endl;
	}
	auto stop = std::chrono::high_resolution_clock::now();
	copy_time_ += std::chrono::duration_cast<std::chrono::microseconds>(stop - start).count();
}

void LTPGHandle::import_ycsb(void *export_queries) {
	auto start = std::chrono::high_resolution_clock::now();

	CUDA_CHECK(cudaMemcpyAsync(ycsb_query_d_,export_queries,
		batch_size_*sizeof(YCSB_query),cudaMemcpyHostToDevice,copy_stream_));

	auto stop = std::chrono::high_resolution_clock::now();
	copy_time_ += std::chrono::duration_cast<std::chrono::microseconds>(stop - start).count();
}

void LTPGHandle::print_stats() {
	std::cout << "  [LTPGHandle] copy time cost: " << copy_time_ / batch_cnt_ << " μs" << std::endl;
	std::cout << "  [LTPGHandle] exec time cost: " << exec_time_ / batch_cnt_ << " μs" << std::endl;
	std::cout << "  [LTPGHandle] avg commit cnt: " << total_commit_cnt_ / batch_cnt_ << std::endl;
	std::cout << "  [LTPGHandle] avg abort cnt : " << total_abort_cnt_ / batch_cnt_ << std::endl;
}


template<bool FullTPCC>
void LTPGHandle::run(void *gpu_db_handle) {
	auto start = std::chrono::high_resolution_clock::now();
	CUDA_CHECK(cudaStreamSynchronize(copy_stream_));
	if (config_.benchmark == TPCC) {
		auto tpcc_db = static_cast<TPCCGPUDatabase *>(gpu_db_handle);
		if (neworder_size_ > 0) {
			LTPG_execute_neworder_warehouse_kernel<FullTPCC><<<(neworder_size_ + 255) / 256,256,0,w_n_stream_>>>(
				tpcc_db->get_warehouse(), tpcc_db->get_district(), tpcc_db->get_customer(),
				tpcc_db->get_history(), tpcc_db->get_neworder(), tpcc_db->get_order(),
				tpcc_db->get_orderline(), tpcc_db->get_stock(), tpcc_db->get_item(),
				tpcc_db->get_customer_clast_index(), neworder_size_, payment_size_,
				neworder_query_d_, payment_query_d_, neworder_results_d_, payment_results_d_,
				txn_aux_d_, tbl_warehouse_marker_d_, tbl_district_marker_d_, tbl_customer_marker_d_,
				tbl_history_marker_d_, tbl_neworder_marker_d_, tbl_order_marker_d_, tbl_orderline_marker_d_,
				tbl_stock_marker_d_, tbl_item_marker_d_);
			LTPG_execute_neworder_district_kernel<FullTPCC><<<(neworder_size_ + 255) / 256,256,0,d_n_stream_>>>(
				tpcc_db->get_warehouse(), tpcc_db->get_district(), tpcc_db->get_customer(),
				tpcc_db->get_history(), tpcc_db->get_neworder(), tpcc_db->get_order(),
				tpcc_db->get_orderline(), tpcc_db->get_stock(), tpcc_db->get_item(),
				tpcc_db->get_customer_clast_index(), neworder_size_, payment_size_,
				neworder_query_d_, payment_query_d_, neworder_results_d_, payment_results_d_,
				txn_aux_d_, tbl_warehouse_marker_d_, tbl_district_marker_d_, tbl_customer_marker_d_,
				tbl_history_marker_d_, tbl_neworder_marker_d_, tbl_order_marker_d_, tbl_orderline_marker_d_,
				tbl_stock_marker_d_, tbl_item_marker_d_);
			LTPG_execute_neworder_customer_kernel<FullTPCC><<<(neworder_size_ + 255) / 256,256,0,c_n_stream_>>>(
				tpcc_db->get_warehouse(), tpcc_db->get_district(), tpcc_db->get_customer(),
				tpcc_db->get_history(), tpcc_db->get_neworder(), tpcc_db->get_order(),
				tpcc_db->get_orderline(), tpcc_db->get_stock(), tpcc_db->get_item(),
				tpcc_db->get_customer_clast_index(), neworder_size_, payment_size_,
				neworder_query_d_, payment_query_d_, neworder_results_d_, payment_results_d_,
				txn_aux_d_, tbl_warehouse_marker_d_, tbl_district_marker_d_, tbl_customer_marker_d_,
				tbl_history_marker_d_, tbl_neworder_marker_d_, tbl_order_marker_d_, tbl_orderline_marker_d_,
				tbl_stock_marker_d_, tbl_item_marker_d_);
			LTPG_execute_neworder_stock_kernel<FullTPCC><<<(neworder_size_ * 16 + 255) / 256,256,0,s_n_stream_>>>(
				tpcc_db->get_warehouse(), tpcc_db->get_district(), tpcc_db->get_customer(),
				tpcc_db->get_history(), tpcc_db->get_neworder(), tpcc_db->get_order(),
				tpcc_db->get_orderline(), tpcc_db->get_stock(), tpcc_db->get_item(),
				tpcc_db->get_customer_clast_index(), neworder_size_, payment_size_,
				neworder_query_d_, payment_query_d_, neworder_results_d_, payment_results_d_,
				txn_aux_d_, tbl_warehouse_marker_d_, tbl_district_marker_d_, tbl_customer_marker_d_,
				tbl_history_marker_d_, tbl_neworder_marker_d_, tbl_order_marker_d_, tbl_orderline_marker_d_,
				tbl_stock_marker_d_, tbl_item_marker_d_);
		}
		if (payment_size_ > 0) {
			LTPG_execute_payment_warehouse_kernel<FullTPCC><<<(payment_size_ + 255) / 256,256,0,w_p_stream_>>>(
				tpcc_db->get_warehouse(), tpcc_db->get_district(), tpcc_db->get_customer(),
				tpcc_db->get_history(), tpcc_db->get_neworder(), tpcc_db->get_order(),
				tpcc_db->get_orderline(), tpcc_db->get_stock(), tpcc_db->get_item(),
				tpcc_db->get_customer_clast_index(), neworder_size_, payment_size_,
				neworder_query_d_, payment_query_d_, neworder_results_d_, payment_results_d_,
				txn_aux_d_, tbl_warehouse_marker_d_, tbl_district_marker_d_, tbl_customer_marker_d_,
				tbl_history_marker_d_, tbl_neworder_marker_d_, tbl_order_marker_d_, tbl_orderline_marker_d_,
				tbl_stock_marker_d_, tbl_item_marker_d_);
			LTPG_execute_payment_district_kernel<FullTPCC><<<(payment_size_ + 255) / 256,256,0,d_p_stream_>>>(
				tpcc_db->get_warehouse(), tpcc_db->get_district(), tpcc_db->get_customer(),
				tpcc_db->get_history(), tpcc_db->get_neworder(), tpcc_db->get_order(),
				tpcc_db->get_orderline(), tpcc_db->get_stock(), tpcc_db->get_item(),
				tpcc_db->get_customer_clast_index(), neworder_size_, payment_size_,
				neworder_query_d_, payment_query_d_, neworder_results_d_, payment_results_d_,
				txn_aux_d_, tbl_warehouse_marker_d_, tbl_district_marker_d_, tbl_customer_marker_d_,
				tbl_history_marker_d_, tbl_neworder_marker_d_, tbl_order_marker_d_, tbl_orderline_marker_d_,
				tbl_stock_marker_d_, tbl_item_marker_d_);
			LTPG_execute_payment_customer_kernel<FullTPCC><<<(payment_size_ + 255) / 256,256,0,c_p_stream_>>>(
				tpcc_db->get_warehouse(), tpcc_db->get_district(), tpcc_db->get_customer(),
				tpcc_db->get_history(), tpcc_db->get_neworder(), tpcc_db->get_order(),
				tpcc_db->get_orderline(), tpcc_db->get_stock(), tpcc_db->get_item(),
				tpcc_db->get_customer_clast_index(), neworder_size_, payment_size_,
				neworder_query_d_, payment_query_d_, neworder_results_d_, payment_results_d_,
				txn_aux_d_, tbl_warehouse_marker_d_, tbl_district_marker_d_, tbl_customer_marker_d_,
				tbl_history_marker_d_, tbl_neworder_marker_d_, tbl_order_marker_d_, tbl_orderline_marker_d_,
				tbl_stock_marker_d_, tbl_item_marker_d_);
		}

		if (neworder_size_ > 0) {
			CUDA_CHECK(cudaStreamSynchronize(w_n_stream_));
			CUDA_CHECK(cudaStreamSynchronize(d_n_stream_));
			CUDA_CHECK(cudaStreamSynchronize(c_n_stream_));
			CUDA_CHECK(cudaStreamSynchronize(s_n_stream_));
		}
		if (payment_size_ > 0) {
			CUDA_CHECK(cudaStreamSynchronize(w_p_stream_));
			CUDA_CHECK(cudaStreamSynchronize(d_p_stream_));
			CUDA_CHECK(cudaStreamSynchronize(c_p_stream_));
		}

		if (neworder_size_ > 0) {
			ltpg_validate_neworder_warehouse_kernel<FullTPCC><<<(neworder_size_ + 255) / 256,256,0,w_n_stream_>>>(
				tpcc_db->get_warehouse(), tpcc_db->get_district(), tpcc_db->get_customer(),
				tpcc_db->get_history(), tpcc_db->get_neworder(), tpcc_db->get_order(),
				tpcc_db->get_orderline(), tpcc_db->get_stock(), tpcc_db->get_item(),
				tpcc_db->get_customer_clast_index(), neworder_size_, payment_size_,
				neworder_query_d_, payment_query_d_, neworder_results_d_, payment_results_d_,
				txn_aux_d_, tbl_warehouse_marker_d_, tbl_district_marker_d_, tbl_customer_marker_d_,
				tbl_history_marker_d_, tbl_neworder_marker_d_, tbl_order_marker_d_, tbl_orderline_marker_d_,
				tbl_stock_marker_d_, tbl_item_marker_d_);
			ltpg_validate_neworder_district_kernel<FullTPCC><<<(neworder_size_ + 255) / 256,256,0,d_n_stream_>>>(
				tpcc_db->get_warehouse(), tpcc_db->get_district(), tpcc_db->get_customer(),
				tpcc_db->get_history(), tpcc_db->get_neworder(), tpcc_db->get_order(),
				tpcc_db->get_orderline(), tpcc_db->get_stock(), tpcc_db->get_item(),
				tpcc_db->get_customer_clast_index(), neworder_size_, payment_size_,
				neworder_query_d_, payment_query_d_, neworder_results_d_, payment_results_d_,
				txn_aux_d_, tbl_warehouse_marker_d_, tbl_district_marker_d_, tbl_customer_marker_d_,
				tbl_history_marker_d_, tbl_neworder_marker_d_, tbl_order_marker_d_, tbl_orderline_marker_d_,
				tbl_stock_marker_d_, tbl_item_marker_d_);
			ltpg_validate_neworder_customer_kernel<FullTPCC><<<(neworder_size_ + 255) / 256,256,0,c_n_stream_>>>(
				tpcc_db->get_warehouse(), tpcc_db->get_district(), tpcc_db->get_customer(),
				tpcc_db->get_history(), tpcc_db->get_neworder(), tpcc_db->get_order(),
				tpcc_db->get_orderline(), tpcc_db->get_stock(), tpcc_db->get_item(),
				tpcc_db->get_customer_clast_index(), neworder_size_, payment_size_,
				neworder_query_d_, payment_query_d_, neworder_results_d_, payment_results_d_,
				txn_aux_d_, tbl_warehouse_marker_d_, tbl_district_marker_d_, tbl_customer_marker_d_,
				tbl_history_marker_d_, tbl_neworder_marker_d_, tbl_order_marker_d_, tbl_orderline_marker_d_,
				tbl_stock_marker_d_, tbl_item_marker_d_);
			ltpg_validate_neworder_stock_kernel<FullTPCC><<<(neworder_size_ * 16 + 255) / 256,256,0,s_n_stream_>>>(
				tpcc_db->get_warehouse(), tpcc_db->get_district(), tpcc_db->get_customer(),
				tpcc_db->get_history(), tpcc_db->get_neworder(), tpcc_db->get_order(),
				tpcc_db->get_orderline(), tpcc_db->get_stock(), tpcc_db->get_item(),
				tpcc_db->get_customer_clast_index(), neworder_size_, payment_size_,
				neworder_query_d_, payment_query_d_, neworder_results_d_, payment_results_d_,
				txn_aux_d_, tbl_warehouse_marker_d_, tbl_district_marker_d_, tbl_customer_marker_d_,
				tbl_history_marker_d_, tbl_neworder_marker_d_, tbl_order_marker_d_, tbl_orderline_marker_d_,
				tbl_stock_marker_d_, tbl_item_marker_d_);
		}
		if (payment_size_ > 0) {
			ltpg_validate_payment_customer_kernel<FullTPCC><<<(payment_size_ + 255) / 256,256,0,c_p_stream_>>>(
				tpcc_db->get_warehouse(), tpcc_db->get_district(), tpcc_db->get_customer(),
				tpcc_db->get_history(), tpcc_db->get_neworder(), tpcc_db->get_order(),
				tpcc_db->get_orderline(), tpcc_db->get_stock(), tpcc_db->get_item(),
				tpcc_db->get_customer_clast_index(), neworder_size_, payment_size_,
				neworder_query_d_, payment_query_d_, neworder_results_d_, payment_results_d_,
				txn_aux_d_, tbl_warehouse_marker_d_, tbl_district_marker_d_, tbl_customer_marker_d_,
				tbl_history_marker_d_, tbl_neworder_marker_d_, tbl_order_marker_d_, tbl_orderline_marker_d_,
				tbl_stock_marker_d_, tbl_item_marker_d_);
		}

		if (neworder_size_ > 0) {
			CUDA_CHECK(cudaStreamSynchronize(w_n_stream_));
			CUDA_CHECK(cudaStreamSynchronize(d_n_stream_));
			CUDA_CHECK(cudaStreamSynchronize(c_n_stream_));
			CUDA_CHECK(cudaStreamSynchronize(s_n_stream_));
		}
		if (payment_size_ > 0) {
			CUDA_CHECK(cudaStreamSynchronize(c_p_stream_));
		}

		if (neworder_size_ > 0) {
			ltpg_commit_neworder_kernel<FullTPCC><<<(neworder_size_ + 255) / 256,256,0,n_stream_>>>(
				tpcc_db->get_warehouse(), tpcc_db->get_district(), tpcc_db->get_customer(),
				tpcc_db->get_history(), tpcc_db->get_neworder(), tpcc_db->get_order(),
				tpcc_db->get_orderline(), tpcc_db->get_stock(), tpcc_db->get_item(),
				tpcc_db->get_customer_clast_index(), neworder_size_, payment_size_,
				neworder_query_d_, payment_query_d_, neworder_results_d_, payment_results_d_,
				txn_aux_d_, tbl_warehouse_marker_d_, tbl_district_marker_d_, tbl_customer_marker_d_,
				tbl_history_marker_d_, tbl_neworder_marker_d_, tbl_order_marker_d_, tbl_orderline_marker_d_,
				tbl_stock_marker_d_, tbl_item_marker_d_);
		}
		if (payment_size_ > 0) {
			ltpg_commit_payment_kernel<FullTPCC><<<(payment_size_ + 255) / 256,256,0,p_stream_>>>(
				tpcc_db->get_warehouse(), tpcc_db->get_district(), tpcc_db->get_customer(),
				tpcc_db->get_history(), tpcc_db->get_neworder(), tpcc_db->get_order(),
				tpcc_db->get_orderline(), tpcc_db->get_stock(), tpcc_db->get_item(),
				tpcc_db->get_customer_clast_index(), neworder_size_, payment_size_,
				neworder_query_d_, payment_query_d_, neworder_results_d_, payment_results_d_,
				txn_aux_d_, tbl_warehouse_marker_d_, tbl_district_marker_d_, tbl_customer_marker_d_,
				tbl_history_marker_d_, tbl_neworder_marker_d_, tbl_order_marker_d_, tbl_orderline_marker_d_,
				tbl_stock_marker_d_, tbl_item_marker_d_);
		}

		CUDA_CHECK(cudaStreamSynchronize(n_stream_));
		CUDA_CHECK(cudaStreamSynchronize(p_stream_));
	} else if (config_.benchmark == YCSB) {
		auto ycsb_db = static_cast<YCSBGPUDatabase *>(gpu_db_handle);

		output_.begin(exec_stream_);
		ltpg_execute_ycsb_kernel<<<(batch_size_ + 255) / 256,256,0,exec_stream_>>>(
			ycsb_db->get_ycsb(), batch_size_,
			ycsb_query_d_, ycsb_results_d_,
			txn_aux_d_, tbl_ycsb_marker_d_, output_.device());
		ltpg_validate_ycsb_kernel<<<(batch_size_ + 255) / 256,256,0,exec_stream_>>>(
			ycsb_db->get_ycsb(), batch_size_,
			ycsb_query_d_, ycsb_results_d_,
			txn_aux_d_, tbl_ycsb_marker_d_);
		ltpg_commit_ycsb_kernel<<<(batch_size_ + 255) / 256,256,0,exec_stream_>>>(
			ycsb_db->get_ycsb(), batch_size_,
			ycsb_query_d_, ycsb_results_d_,
			txn_aux_d_, tbl_ycsb_marker_d_, output_.device());
		CUDA_CHECK(cudaGetLastError());
		output_.download(exec_stream_);
		CUDA_CHECK(cudaStreamSynchronize(exec_stream_));
	} else {
	}

	CUDA_CHECK(cudaMemcpyAsync(&res,txn_aux_d_,
		sizeof(LTPG_Txn_Aux),cudaMemcpyDeviceToHost,exec_stream_));
	++batch_cnt_;
	auto stop = std::chrono::high_resolution_clock::now();
	exec_time_ += std::chrono::duration_cast<std::chrono::microseconds>(stop - start).count();
	clear_auxiliary_struct();
}

template void LTPGHandle::run<false>(void *);

void LTPGHandle::get_results(uint32_t &commit_cnt, uint32_t &abort_cnt) {
	CUDA_CHECK(cudaStreamSynchronize(exec_stream_));
	if (config_.benchmark == TPCC) {
		commit_cnt = res.commit_cnt;
		abort_cnt = res.abort_cnt;
		total_commit_cnt_ += res.commit_cnt;
		total_abort_cnt_ += res.abort_cnt;
		commit_cnt_ = 0;
		abort_cnt_ = 0;
	} else if (config_.benchmark == YCSB) {
		commit_cnt = res.commit_cnt;
		abort_cnt = res.abort_cnt;
		total_commit_cnt_ += res.commit_cnt;
		total_abort_cnt_ += res.abort_cnt;
		commit_cnt_ = 0;
		abort_cnt_ = 0;
	} else {
	}
}

void LTPGHandle::clear_auxiliary_struct() {
	CUDA_CHECK(cudaStreamSynchronize(exec_stream_));
	CUDA_CHECK(cudaMemsetAsync(txn_aux_h_->order_id,0,
		tbl_district_size_*sizeof(uint32_t),copy_stream_));
	CUDA_CHECK(cudaMemsetAsync(txn_aux_h_->neworder_id,0,
		tbl_district_size_*sizeof(uint32_t),copy_stream_));
	CUDA_CHECK(cudaMemsetAsync(txn_aux_h_->history_id,0,
		tbl_district_size_*sizeof(uint32_t),copy_stream_));
	CUDA_CHECK(cudaMemsetAsync(txn_aux_h_->orderline_id,0,
		tbl_district_size_*sizeof(uint32_t),copy_stream_));
	CUDA_CHECK(cudaMemcpyAsync(txn_aux_d_,txn_aux_h_,
		sizeof(LTPG_Txn_Aux),cudaMemcpyHostToDevice,copy_stream_));
	if (config_.benchmark == TPCC) {
		CUDA_CHECK(cudaMemsetAsync(neworder_results_d_,0,
			neworder_size_*sizeof(LTPG_neworder_result),copy_stream_));
		CUDA_CHECK(cudaMemsetAsync(payment_results_d_,0,
			payment_size_*sizeof(LTPG_payment_result),copy_stream_));

		CUDA_CHECK(cudaMemsetAsync(tbl_warehouse_marker_d_,0xff,
			tbl_warehouse_size_*sizeof(LTPG_Conflict_Marker),copy_stream_));
		CUDA_CHECK(cudaMemsetAsync(tbl_district_marker_d_,0xff,
			tbl_district_size_*sizeof(LTPG_Conflict_Marker),copy_stream_));
		CUDA_CHECK(cudaMemsetAsync(tbl_customer_marker_d_,0xff,
			tbl_customer_size_*sizeof(LTPG_Conflict_Marker),copy_stream_));
		// CUDA_CHECK(cudaMemsetAsync(tbl_history_marker_d_,0xff,
		// 	tbl_history_size_*sizeof(LTPG_Conflict_Marker),copy_stream_));
		// CUDA_CHECK(cudaMemsetAsync(tbl_neworder_marker_d_,0xff,
		// 	tbl_neworder_size_*sizeof(LTPG_Conflict_Marker),copy_stream_));
		// CUDA_CHECK(cudaMemsetAsync(tbl_order_marker_d_,0xff,
		// 	tbl_order_size_*sizeof(LTPG_Conflict_Marker),copy_stream_));
		// CUDA_CHECK(cudaMemsetAsync(tbl_orderline_marker_d_,0xff,
		// 	tbl_orderline_size_*sizeof(LTPG_Conflict_Marker),copy_stream_));
		CUDA_CHECK(cudaMemsetAsync(tbl_item_marker_d_,0xff,
			tbl_item_size_*sizeof(LTPG_Conflict_Marker),copy_stream_));
		CUDA_CHECK(cudaMemsetAsync(tbl_stock_marker_d_,0xff,
			tbl_stock_size_*sizeof(LTPG_Conflict_Marker),copy_stream_));
	} else if (config_.benchmark == YCSB) {
		CUDA_CHECK(cudaMemsetAsync(ycsb_results_d_,0,
			batch_size_*sizeof(LTPG_ycsb_result),copy_stream_));
		CUDA_CHECK(cudaMemsetAsync(tbl_ycsb_marker_d_,0xff,
			tbl_ycsb_size_*sizeof(LTPG_Conflict_Marker),copy_stream_));
	} else {
	}
}

template<bool FullTPCC>
__global__ void LTPG_execute_kernel(
	WAREHOUSE_Table *warehouse_table, DISTRICT_Table *district_table,
	CUSTOMER_Table *customer_table, HISTORY_Table *history_table,
	NEWORDER_Table *neworder_table, ORDER_Table *order_table,
	ORDERLINE_Table *orderline_table, STOCK_Table *stock_table,
	ITEM_Table *item_table, const CUSTOMER_clast_index *customer_clast_index,
	uint32_t neworder_cnt, uint32_t payment_cnt,
	TPCC_Neworder_query *neworder_queries,
	TPCC_Payment_query *payment_queries,
	LTPG_neworder_result *neworder_results,
	LTPG_payment_result *payment_results,
	LTPG_Txn_Aux *result,
	LTPG_Conflict_Marker *warehouse_cm, LTPG_Conflict_Marker *district_cm,
	LTPG_Conflict_Marker *customer_cm, LTPG_Conflict_Marker *history_cm,
	LTPG_Conflict_Marker *neworder_cm, LTPG_Conflict_Marker *order_cm,
	LTPG_Conflict_Marker *orderline_cm, LTPG_Conflict_Marker *stock_cm,
	LTPG_Conflict_Marker *item_cm) {
	auto warpID = threadIdx.x >> 5;
	auto laneID = threadIdx.x & 31;

	__shared__ TPCC_Neworder_query SHM_neworder_queries[32];
	for (auto i = blockIdx.x << 5; i < neworder_cnt; i += gridDim.x << 5) {
		if (warpID == 0 && i + laneID < neworder_cnt) {
			SHM_neworder_queries[laneID] = neworder_queries[i + laneID];
		}
		__syncthreads();

		if (i + laneID < neworder_cnt) {
			if (warpID == 0) {
				// 0. get warehouse
				uint32_t idx = SHM_neworder_queries[laneID].no_w_id - 1;
				neworder_results[i + laneID].w_tax = warehouse_table[idx].W_TAX;
			} else if (warpID == 1) {
				// 1. mark warehouse
				uint32_t idx = SHM_neworder_queries[laneID].no_w_id - 1;
				ltpg_read_conflict_marker(idx, warehouse_cm,
				                          SHM_neworder_queries[laneID].txn_id);
			} else if (warpID == 2) {
				// 2. get district
				auto idx = (SHM_neworder_queries[laneID].no_w_id - 1) * DIST_PER_WH +
				           (SHM_neworder_queries[laneID].no_d_id - 1);
				neworder_results[i + laneID].d_tax = district_table[idx].D_TAX;
			} else if (warpID == 3) {
				// 3. mark district
				auto idx = (SHM_neworder_queries[laneID].no_w_id - 1) * DIST_PER_WH +
				           (SHM_neworder_queries[laneID].no_d_id - 1);
				ltpg_read_conflict_marker(idx, district_cm,
				                          SHM_neworder_queries[laneID].txn_id);
			} else if (warpID == 4) {
				// 4. get customer
				uint32_t idx = ((SHM_neworder_queries[laneID].no_w_id - 1) * DIST_PER_WH +
				                (SHM_neworder_queries[laneID].no_d_id - 1)) * CUST_PER_DIST +
				               (SHM_neworder_queries[laneID].no_c_id - 1);
				neworder_results[i + laneID].c_discount = customer_table[idx].C_DISCOUNT;
			} else if (warpID == 5) {
				// 5. mark customer
				uint32_t idx = ((SHM_neworder_queries[laneID].no_w_id - 1) * DIST_PER_WH +
				                (SHM_neworder_queries[laneID].no_d_id - 1)) * CUST_PER_DIST +
				               (SHM_neworder_queries[laneID].no_c_id - 1);
				ltpg_read_conflict_marker(idx, customer_cm,
				                          SHM_neworder_queries[laneID].txn_id);
			}
			// else if (warpID == 6) {
			// 	// 6. insert order
			// 	auto idx = (SHM_neworder_queries[laneID].no_w_id - 1) * DIST_PER_WH +
			// 	           (SHM_neworder_queries[laneID].no_d_id - 1);
			// 	auto order_id = atomicAdd(&result[0].order_id[idx], 1);
			// 	order_id = order_id % CUST_PER_DIST;
			// 	ORDER_Table order{};
			// 	neworder_results[i + laneID].order = order;
			// 	neworder_results[i + laneID].order_id = order_id;
			// 	idx = idx * CUST_PER_DIST + order_id;
			// 	ltpg_write_conflict_marker(idx, order_cm, SHM_neworder_queries[laneID].txn_id);
			// } else if (warpID == 7) {
			// 	// 7. insert neworder
			// 	auto idx = (SHM_neworder_queries[laneID].no_w_id - 1) * DIST_PER_WH +
			// 	           (SHM_neworder_queries[laneID].no_d_id - 1);
			// 	auto neworder_id = atomicAdd(&result[0].neworder_id[idx], 1);
			// 	neworder_id = neworder_id % CUST_PER_DIST;
			// 	NEWORDER_Table neworder{};
			// 	neworder_results[i + laneID].neworder = neworder;
			// 	neworder_results[neworder_id].neworder_id = neworder_id;
			// 	idx = idx * CUST_PER_DIST + neworder_id;
			// 	ltpg_write_conflict_marker(idx, neworder_cm, SHM_neworder_queries[laneID].txn_id);
			// }
			else if (warpID == 8) {
				// 8. get item
				for (uint32_t j = 0; j < SHM_neworder_queries[laneID].no_ol_cnt; ++j) {
					auto idx = SHM_neworder_queries[laneID].no_i_id[j] - 1;
					auto i_price = item_table[idx].I_PRICE;
					neworder_results[i + laneID].s_ytd[j] = SHM_neworder_queries[laneID].no_qty[j] * i_price;
				}
			}
			// else if (warpID == 9) {
			// 	// 9. mark item
			// 	for (uint32_t j = 0; j < SHM_neworder_queries[laneID].no_ol_cnt; ++j) {
			// 		auto idx = SHM_neworder_queries[laneID].no_i_id[j];
			// 		ltpg_read_conflict_marker(idx, item_cm,
			// 		                          SHM_neworder_queries[laneID].txn_id);
			// 	}
			// }
			else if (warpID == 10) {
				// 10. get stock
				for (uint32_t j = 0; j < SHM_neworder_queries[laneID].no_ol_cnt; ++j) {
					neworder_results[i + laneID].s_quantity[j] = SHM_neworder_queries[laneID].no_qty[j];
					neworder_results[i + laneID].s_remote_cnt[j] =
							SHM_neworder_queries[laneID].no_s_w_id[j] == SHM_neworder_queries[laneID].no_w_id;
				}
			} else if (warpID == 11) {
				// 11. mark stock
				for (uint32_t j = 0; j < SHM_neworder_queries[laneID].no_ol_cnt; ++j) {
					auto idx = (SHM_neworder_queries[laneID].no_s_w_id[j] - 1) * MAX_ITEMS +
					           (SHM_neworder_queries[laneID].no_i_id[j] - 1);
					ltpg_write_conflict_marker(idx, stock_cm,
					                           SHM_neworder_queries[laneID].txn_id);
				}
			}
			// else if (warpID == 12) {
			// 	// 12. insert orderline
			// 	for (uint32_t j = 0; j < SHM_neworder_queries[laneID].no_ol_cnt; ++j) {
			// 		ORDERLINE_Table orderline{};
			// 		neworder_results[i + laneID].orderline[j] = orderline;
			// 	}
			// } else if (warpID == 13) {
			// 	// // 13. mark orderline
			// 	// auto idx = (SHM_neworder_queries[laneID].no_w_id - 1) * DIST_PER_WH +
			// 	//            (SHM_neworder_queries[laneID].no_d_id - 1);
			// 	// auto orderline_id = atomicAdd(&result[0].orderline_id[idx], 15);
			// 	// for (uint32_t j = 0; j < SHM_neworder_queries[laneID].no_ol_cnt; ++j) {
			// 	// 	neworder_results[i + laneID].orderline_id[j] = orderline_id + j;
			// 	// 	idx = idx * OL_PER_DIST + orderline_id + j;
			// 	// 	ltpg_write_conflict_marker(idx, orderline_cm,
			// 	// 	                           SHM_neworder_queries[laneID].txn_id);
			// 	// }
			// }
		}
		__syncthreads();
	}

	__syncthreads();
	__shared__ TPCC_Payment_query SHM_payment_queries[32];
	for (auto i = blockIdx.x << 5; i < payment_cnt; i += gridDim.x << 5) {
		if (warpID == 0 && i + laneID < payment_cnt) {
			SHM_payment_queries[laneID] = payment_queries[i + laneID];
		}
		__syncthreads();
		if (i + laneID < payment_cnt) {
			if (warpID == 0) {
				auto idx = SHM_payment_queries[laneID].p_w_id - 1;
				payment_results[i + laneID].w_ytd = warehouse_table[idx].W_YTD;
			} else if (warpID == 1) {
				auto idx = SHM_payment_queries[laneID].p_w_id - 1;
				ltpg_write_conflict_marker(idx, warehouse_cm, SHM_payment_queries[laneID].txn_id);
			} else if (warpID == 2) {
				auto idx = (SHM_payment_queries[laneID].p_w_id - 1) * DIST_PER_WH +
				           (SHM_payment_queries[laneID].p_d_id - 1);
				payment_results[i + laneID].d_ytd = district_table[idx].D_YTD;
			} else if (warpID == 3) {
				auto idx = (SHM_payment_queries[laneID].p_w_id - 1) * DIST_PER_WH +
				           (SHM_payment_queries[laneID].p_d_id - 1);
				ltpg_write_conflict_marker(idx, district_cm, SHM_payment_queries[laneID].txn_id);
			} else if (warpID == 4) {
				// 4. update customer by name
				if (SHM_payment_queries[laneID].p_by_last_name) {
					auto c_id = tpcc_payment_customer_find_id(laneID, SHM_payment_queries,
					                                          customer_clast_index);
					payment_results[i + laneID].c_id = c_id;
					payment_results[i + laneID].c_balance = payment_queries[i + laneID].p_h_amount;
					payment_results[i + laneID].c_ytd_payment = payment_queries[i + laneID].p_h_amount;
				}
			} else if (warpID == 5) {
				// 5. update customer by id
				if (!SHM_payment_queries[laneID].p_by_last_name) {
					payment_results[i + laneID].c_id = SHM_payment_queries[laneID].p_c_id;
					payment_results[i + laneID].c_balance = payment_queries[i + laneID].p_h_amount;
					payment_results[i + laneID].c_ytd_payment = payment_queries[i + laneID].p_h_amount;
				}
			} else if (warpID == 6) {
				// 6. mark customer by name
				if (SHM_payment_queries[laneID].p_by_last_name) {
					auto c_id = tpcc_payment_customer_find_id(laneID, SHM_payment_queries,
					                                          customer_clast_index);
					auto idx = ((SHM_payment_queries[laneID].p_w_id - 1) * DIST_PER_WH +
					            (SHM_payment_queries[laneID].p_d_id - 1)) * CUST_PER_DIST + (c_id - 1);
					ltpg_write_conflict_marker(idx, customer_cm, SHM_payment_queries[laneID].txn_id);
				}
			} else if (warpID == 7) {
				// 7. mark customer by id
				if (!SHM_payment_queries[laneID].p_by_last_name) {
					auto idx = ((SHM_payment_queries[laneID].p_w_id - 1) * DIST_PER_WH +
					            (SHM_payment_queries[laneID].p_d_id - 1)) * CUST_PER_DIST +
					           (SHM_payment_queries[laneID].p_c_id - 1);
					ltpg_write_conflict_marker(idx, customer_cm, SHM_payment_queries[laneID].txn_id);
				}
			} else if (warpID == 8) {
				// 8. insert history
			} else if (warpID == 9) {
				// 9. mark history
				// auto w_id = SHM_payment_queries[laneID].p_w_id - 1;
				// auto d_id = SHM_payment_queries[laneID].p_d_id - 1;
				// auto idx = w_id * DIST_PER_WH + d_id;
				// auto history_id = atomicAdd(&result[0].history_id[idx], 1);
				// payment_results[i + laneID].history_id = history_id;
				// idx = (w_id * DIST_PER_WH + d_id) * CUST_PER_DIST + history_id;
				// ltpg_write_conflict_marker(idx, history_cm, SHM_payment_queries[laneID].txn_id);
			}
		}
		__syncthreads();
	}
}

template<bool FullTPCC>
__global__ void LTPG_execute_neworder_warehouse_kernel(
	WAREHOUSE_Table *warehouse_table, DISTRICT_Table *district_table,
	CUSTOMER_Table *customer_table, HISTORY_Table *history_table,
	NEWORDER_Table *neworder_table, ORDER_Table *order_table,
	ORDERLINE_Table *orderline_table, STOCK_Table *stock_table,
	ITEM_Table *item_table, const CUSTOMER_clast_index *customer_clast_index,
	uint32_t neworder_cnt, uint32_t payment_cnt,
	TPCC_Neworder_query *neworder_queries,
	TPCC_Payment_query *payment_queries,
	LTPG_neworder_result *neworder_results,
	LTPG_payment_result *payment_results,
	LTPG_Txn_Aux *result,
	LTPG_Conflict_Marker *warehouse_cm, LTPG_Conflict_Marker *district_cm,
	LTPG_Conflict_Marker *customer_cm, LTPG_Conflict_Marker *history_cm,
	LTPG_Conflict_Marker *neworder_cm, LTPG_Conflict_Marker *order_cm,
	LTPG_Conflict_Marker *orderline_cm, LTPG_Conflict_Marker *stock_cm,
	LTPG_Conflict_Marker *item_cm) {
	auto thID = threadIdx.x + blockIdx.x * blockDim.x;
	if (thID >= neworder_cnt)return;

	// 0. get warehouse
	uint32_t idx = neworder_queries[thID].no_w_id - 1;
	neworder_results[thID].w_tax = warehouse_table[idx].W_TAX;
	// 1. mark warehouse
	idx = neworder_queries[thID].no_w_id - 1;
	ltpg_read_conflict_marker(idx, warehouse_cm,
	                          neworder_queries[thID].txn_id);
}

template<bool FullTPCC>
__global__ void LTPG_execute_neworder_district_kernel(
	WAREHOUSE_Table *warehouse_table, DISTRICT_Table *district_table,
	CUSTOMER_Table *customer_table, HISTORY_Table *history_table,
	NEWORDER_Table *neworder_table, ORDER_Table *order_table,
	ORDERLINE_Table *orderline_table, STOCK_Table *stock_table,
	ITEM_Table *item_table, const CUSTOMER_clast_index *customer_clast_index,
	uint32_t neworder_cnt, uint32_t payment_cnt,
	TPCC_Neworder_query *neworder_queries,
	TPCC_Payment_query *payment_queries,
	LTPG_neworder_result *neworder_results,
	LTPG_payment_result *payment_results,
	LTPG_Txn_Aux *result,
	LTPG_Conflict_Marker *warehouse_cm, LTPG_Conflict_Marker *district_cm,
	LTPG_Conflict_Marker *customer_cm, LTPG_Conflict_Marker *history_cm,
	LTPG_Conflict_Marker *neworder_cm, LTPG_Conflict_Marker *order_cm,
	LTPG_Conflict_Marker *orderline_cm, LTPG_Conflict_Marker *stock_cm,
	LTPG_Conflict_Marker *item_cm) {
	auto thID = threadIdx.x + blockIdx.x * blockDim.x;
	if (thID >= neworder_cnt)return;

	// 0. get warehouse
	uint32_t idx = (neworder_queries[thID].no_w_id - 1) * DIST_PER_WH +
	               (neworder_queries[thID].no_d_id - 1);
	ltpg_read_conflict_marker(idx, district_cm,
	                          neworder_queries[thID].txn_id);
}

template<bool FullTPCC>
__global__ void LTPG_execute_neworder_customer_kernel(
	WAREHOUSE_Table *warehouse_table, DISTRICT_Table *district_table,
	CUSTOMER_Table *customer_table, HISTORY_Table *history_table,
	NEWORDER_Table *neworder_table, ORDER_Table *order_table,
	ORDERLINE_Table *orderline_table, STOCK_Table *stock_table,
	ITEM_Table *item_table, const CUSTOMER_clast_index *customer_clast_index,
	uint32_t neworder_cnt, uint32_t payment_cnt,
	TPCC_Neworder_query *neworder_queries,
	TPCC_Payment_query *payment_queries,
	LTPG_neworder_result *neworder_results,
	LTPG_payment_result *payment_results,
	LTPG_Txn_Aux *result,
	LTPG_Conflict_Marker *warehouse_cm, LTPG_Conflict_Marker *district_cm,
	LTPG_Conflict_Marker *customer_cm, LTPG_Conflict_Marker *history_cm,
	LTPG_Conflict_Marker *neworder_cm, LTPG_Conflict_Marker *order_cm,
	LTPG_Conflict_Marker *orderline_cm, LTPG_Conflict_Marker *stock_cm,
	LTPG_Conflict_Marker *item_cm) {
	auto thID = threadIdx.x + blockIdx.x * blockDim.x;
	if (thID >= neworder_cnt)return;
	// 0. get warehouse
	uint32_t idx = ((neworder_queries[thID].no_w_id - 1) * DIST_PER_WH +
	                (neworder_queries[thID].no_d_id - 1)) * CUST_PER_DIST +
	               (neworder_queries[thID].no_c_id - 1);
	neworder_results[thID].c_discount = customer_table[idx].C_DISCOUNT;
	idx = ((neworder_queries[thID].no_w_id - 1) * DIST_PER_WH +
	       (neworder_queries[thID].no_d_id - 1)) * CUST_PER_DIST +
	      (neworder_queries[thID].no_c_id - 1);
	ltpg_read_conflict_marker(idx, customer_cm,
	                          neworder_queries[thID].txn_id);
}

template<bool FullTPCC>
__global__ void LTPG_execute_neworder_stock_kernel(
	WAREHOUSE_Table *warehouse_table, DISTRICT_Table *district_table,
	CUSTOMER_Table *customer_table, HISTORY_Table *history_table,
	NEWORDER_Table *neworder_table, ORDER_Table *order_table,
	ORDERLINE_Table *orderline_table, STOCK_Table *stock_table,
	ITEM_Table *item_table, const CUSTOMER_clast_index *customer_clast_index,
	uint32_t neworder_cnt, uint32_t payment_cnt,
	TPCC_Neworder_query *neworder_queries,
	TPCC_Payment_query *payment_queries,
	LTPG_neworder_result *neworder_results,
	LTPG_payment_result *payment_results,
	LTPG_Txn_Aux *result,
	LTPG_Conflict_Marker *warehouse_cm, LTPG_Conflict_Marker *district_cm,
	LTPG_Conflict_Marker *customer_cm, LTPG_Conflict_Marker *history_cm,
	LTPG_Conflict_Marker *neworder_cm, LTPG_Conflict_Marker *order_cm,
	LTPG_Conflict_Marker *orderline_cm, LTPG_Conflict_Marker *stock_cm,
	LTPG_Conflict_Marker *item_cm) {
	auto thID = threadIdx.x + blockIdx.x * blockDim.x;
	if (thID >= neworder_cnt * 16)return;
	auto q_offset = thID >> 4;
	auto q_id = thID & 0xF;
	if (q_id >= neworder_queries[q_offset].no_ol_cnt) return;
	// 0. update stock
	uint32_t idx = neworder_queries[q_offset].no_i_id[q_id] - 1;
	auto i_price = item_table[idx].I_PRICE;
	neworder_results[q_offset].s_ytd[q_id] = neworder_queries[q_offset].no_qty[q_id] * i_price;
	neworder_results[q_offset].s_quantity[q_id] = neworder_queries[q_offset].no_qty[q_id];
	neworder_results[q_offset].s_remote_cnt[q_id] =
			neworder_queries[q_offset].no_s_w_id[q_id] == neworder_queries[q_offset].no_w_id;
	idx = (neworder_queries[q_offset].no_s_w_id[q_id] - 1) * MAX_ITEMS +
	      (neworder_queries[q_offset].no_i_id[q_id] - 1);
	ltpg_write_conflict_marker(idx, stock_cm,
	                           neworder_queries[q_offset].txn_id);
}

template<bool FullTPCC>
__global__ void LTPG_execute_payment_warehouse_kernel(
	WAREHOUSE_Table *warehouse_table, DISTRICT_Table *district_table,
	CUSTOMER_Table *customer_table, HISTORY_Table *history_table,
	NEWORDER_Table *neworder_table, ORDER_Table *order_table,
	ORDERLINE_Table *orderline_table, STOCK_Table *stock_table,
	ITEM_Table *item_table, const CUSTOMER_clast_index *customer_clast_index,
	uint32_t neworder_cnt, uint32_t payment_cnt,
	TPCC_Neworder_query *neworder_queries,
	TPCC_Payment_query *payment_queries,
	LTPG_neworder_result *neworder_results,
	LTPG_payment_result *payment_results,
	LTPG_Txn_Aux *result,
	LTPG_Conflict_Marker *warehouse_cm, LTPG_Conflict_Marker *district_cm,
	LTPG_Conflict_Marker *customer_cm, LTPG_Conflict_Marker *history_cm,
	LTPG_Conflict_Marker *neworder_cm, LTPG_Conflict_Marker *order_cm,
	LTPG_Conflict_Marker *orderline_cm, LTPG_Conflict_Marker *stock_cm,
	LTPG_Conflict_Marker *item_cm) {
	auto thID = threadIdx.x + blockIdx.x * blockDim.x;
	if (thID >= payment_cnt)return;
	auto idx = payment_queries[thID].p_w_id - 1;
	payment_results[thID].w_ytd = warehouse_table[idx].W_YTD;
	idx = payment_queries[thID].p_w_id - 1;
	ltpg_write_conflict_marker(idx, warehouse_cm, payment_queries[thID].txn_id);
}

template<bool FullTPCC>
__global__ void LTPG_execute_payment_district_kernel(
	WAREHOUSE_Table *warehouse_table, DISTRICT_Table *district_table,
	CUSTOMER_Table *customer_table, HISTORY_Table *history_table,
	NEWORDER_Table *neworder_table, ORDER_Table *order_table,
	ORDERLINE_Table *orderline_table, STOCK_Table *stock_table,
	ITEM_Table *item_table, const CUSTOMER_clast_index *customer_clast_index,
	uint32_t neworder_cnt, uint32_t payment_cnt,
	TPCC_Neworder_query *neworder_queries,
	TPCC_Payment_query *payment_queries,
	LTPG_neworder_result *neworder_results,
	LTPG_payment_result *payment_results,
	LTPG_Txn_Aux *result,
	LTPG_Conflict_Marker *warehouse_cm, LTPG_Conflict_Marker *district_cm,
	LTPG_Conflict_Marker *customer_cm, LTPG_Conflict_Marker *history_cm,
	LTPG_Conflict_Marker *neworder_cm, LTPG_Conflict_Marker *order_cm,
	LTPG_Conflict_Marker *orderline_cm, LTPG_Conflict_Marker *stock_cm,
	LTPG_Conflict_Marker *item_cm) {
	auto thID = threadIdx.x + blockIdx.x * blockDim.x;
	if (thID >= payment_cnt)return;
	auto idx = (payment_queries[thID].p_w_id - 1) * DIST_PER_WH +
	           (payment_queries[thID].p_d_id - 1);
	payment_results[thID].d_ytd = district_table[idx].D_YTD;
	idx = (payment_queries[thID].p_w_id - 1) * DIST_PER_WH +
	      (payment_queries[thID].p_d_id - 1);
	ltpg_write_conflict_marker(idx, district_cm, payment_queries[thID].txn_id);
}

template<bool FullTPCC>
__global__ void LTPG_execute_payment_customer_kernel(
	WAREHOUSE_Table *warehouse_table, DISTRICT_Table *district_table,
	CUSTOMER_Table *customer_table, HISTORY_Table *history_table,
	NEWORDER_Table *neworder_table, ORDER_Table *order_table,
	ORDERLINE_Table *orderline_table, STOCK_Table *stock_table,
	ITEM_Table *item_table, const CUSTOMER_clast_index *customer_clast_index,
	uint32_t neworder_cnt, uint32_t payment_cnt,
	TPCC_Neworder_query *neworder_queries,
	TPCC_Payment_query *payment_queries,
	LTPG_neworder_result *neworder_results,
	LTPG_payment_result *payment_results,
	LTPG_Txn_Aux *result,
	LTPG_Conflict_Marker *warehouse_cm, LTPG_Conflict_Marker *district_cm,
	LTPG_Conflict_Marker *customer_cm, LTPG_Conflict_Marker *history_cm,
	LTPG_Conflict_Marker *neworder_cm, LTPG_Conflict_Marker *order_cm,
	LTPG_Conflict_Marker *orderline_cm, LTPG_Conflict_Marker *stock_cm,
	LTPG_Conflict_Marker *item_cm) {
	auto thID = threadIdx.x + blockIdx.x * blockDim.x;
	if (thID >= payment_cnt)return;
	uint32_t c_id{0};

	if (payment_queries[thID].p_by_last_name) {
		c_id = tpcc_payment_customer_find_id(thID, payment_queries,
		                                     customer_clast_index);
	} else {
		c_id = payment_queries[thID].p_c_id;
	}
	payment_results[thID].c_id = c_id;
	auto idx = ((payment_queries[thID].p_w_id - 1) * DIST_PER_WH +
	            (payment_queries[thID].p_d_id - 1)) * CUST_PER_DIST + (c_id - 1);

	payment_results[thID].c_balance = payment_queries[thID].p_h_amount;
	payment_results[thID].c_ytd_payment = payment_queries[thID].p_h_amount;
	ltpg_write_conflict_marker(idx, customer_cm, payment_queries[thID].txn_id);
}

template<bool FullTPCC>
__global__ void ltpg_validate_kernel(
	WAREHOUSE_Table *warehouse_table, DISTRICT_Table *district_table,
	CUSTOMER_Table *customer_table, HISTORY_Table *history_table,
	NEWORDER_Table *neworder_table, ORDER_Table *order_table,
	ORDERLINE_Table *orderline_table, STOCK_Table *stock_table,
	ITEM_Table *item_table, const CUSTOMER_clast_index *customer_clast_index,
	uint32_t neworder_cnt, uint32_t payment_cnt,
	TPCC_Neworder_query *neworder_queries,
	TPCC_Payment_query *payment_queries,
	LTPG_neworder_result *neworder_results,
	LTPG_payment_result *payment_results,
	LTPG_Txn_Aux *result,
	LTPG_Conflict_Marker *warehouse_cm, LTPG_Conflict_Marker *district_cm,
	LTPG_Conflict_Marker *customer_cm, LTPG_Conflict_Marker *history_cm,
	LTPG_Conflict_Marker *neworder_cm, LTPG_Conflict_Marker *order_cm,
	LTPG_Conflict_Marker *orderline_cm, LTPG_Conflict_Marker *stock_cm,
	LTPG_Conflict_Marker *item_cm) {
	auto warpID = threadIdx.x >> 5;
	auto laneID = threadIdx.x & 31;

	__shared__ TPCC_Neworder_query SHM_neworder_queries[32];
	for (auto i = blockIdx.x << 5; i < neworder_cnt; i += gridDim.x << 5) {
		if (warpID == 0 && i + laneID < neworder_cnt) {
			SHM_neworder_queries[laneID] = neworder_queries[i + laneID];
		}
		__syncthreads();
		if (i + laneID < neworder_cnt) {
			auto txn_id = SHM_neworder_queries[laneID].txn_id;
			if (warpID == 0) {
				// check warehouse raw
				auto idx = SHM_neworder_queries[laneID].no_w_id - 1;
				auto w_marked_id = warehouse_cm[idx].w_txn_id_;
				if (txn_id > w_marked_id) {
					atomicOr(&neworder_results[i + laneID].raw, 1);
				}
			} else if (warpID == 1) {
				// check district raw
				auto w_id = SHM_neworder_queries[laneID].no_w_id - 1;
				auto d_id = SHM_neworder_queries[laneID].no_d_id - 1;
				auto idx = w_id * DIST_PER_WH + d_id;
				auto w_marked_id = district_cm[idx].w_txn_id_;
				if (txn_id > w_marked_id) {
					atomicOr(&neworder_results[i + laneID].raw, 1);
				}
			} else if (warpID == 2) {
				// check customer raw
				uint32_t idx = (SHM_neworder_queries[laneID].no_w_id - 1) * DIST_PER_WH * CUST_PER_DIST +
				               (SHM_neworder_queries[laneID].no_d_id - 1) * CUST_PER_DIST +
				               (SHM_neworder_queries[laneID].no_c_id - 1);
				auto w_marked_id = customer_cm[idx].w_txn_id_;
				if (txn_id > w_marked_id) {
					atomicOr(&neworder_results[i + laneID].raw, 1);
				}
			}
			// else if (warpID == 3) {
			// 	// check neworder war waw
			// 	auto w_id = SHM_neworder_queries[laneID].no_w_id - 1;
			// 	auto d_id = SHM_neworder_queries[laneID].no_d_id - 1;
			// 	auto neworder_id = neworder_results[i + laneID].neworder_id;
			// 	auto idx = (w_id * DIST_PER_WH + d_id) * CUST_PER_DIST + neworder_id;
			// 	auto r_marked_id = neworder_cm[idx].r_txn_id_;
			// 	if (txn_id > r_marked_id) {
			// 		atomicOr(&neworder_results[i + laneID].war, 1);
			// 	}
			// 	auto w_marked_id = neworder_cm[idx].w_txn_id_;
			// 	if (txn_id > w_marked_id) {
			// 		atomicOr(&neworder_results[i + laneID].waw, 1);
			// 	}
			// } else if (warpID == 4) {
			// 	// check order war waw
			// 	auto w_id = SHM_neworder_queries[laneID].no_w_id - 1;
			// 	auto d_id = SHM_neworder_queries[laneID].no_d_id - 1;
			// 	auto order_id = neworder_results[i + laneID].order_id;
			// 	auto idx = (w_id * DIST_PER_WH + d_id) * CUST_PER_DIST + order_id;
			// 	auto r_marked_id = order_cm[idx].r_txn_id_;
			// 	if (txn_id > r_marked_id) {
			// 		atomicOr(&neworder_results[i + laneID].war, 1);
			// 	}
			// 	auto w_marked_id = order_cm[idx].w_txn_id_;
			// 	if (txn_id > w_marked_id) {
			// 		atomicOr(&neworder_results[i + laneID].waw, 1);
			// 	}
			// }
			// else if (warpID == 5) {
			// 	// check item raw
			// 	for (auto j = 0; j < SHM_neworder_queries[laneID].no_ol_cnt; ++j) {
			// 		auto idx = SHM_neworder_queries[laneID].no_i_id[j] - 1;
			// 		auto w_marked_id = item_cm[idx].w_txn_id_;
			// 		if (txn_id > w_marked_id) {
			// 			atomicOr(&neworder_results[i + laneID].raw, 1);
			// 		}
			// 	}
			// }
			else if (warpID == 6) {
				// check stock war waw
				for (auto j = 0; j < SHM_neworder_queries[laneID].no_ol_cnt; ++j) {
					auto s_w_id = SHM_neworder_queries[laneID].no_s_w_id[j] - 1;
					auto i_id = SHM_neworder_queries[laneID].no_i_id[j] - 1;
					auto idx = s_w_id * MAX_ITEMS + i_id;
					auto r_marked_id = stock_cm[idx].r_txn_id_;
					if (txn_id > r_marked_id) {
						atomicOr(&neworder_results[i + laneID].war, 1);
					}
					auto w_marked_id = stock_cm[idx].w_txn_id_;
					if (txn_id > w_marked_id) {
						atomicOr(&neworder_results[i + laneID].waw, 1);
					}
				}
			}
			// else if (warpID == 7) {
			// 	// check orderline war waw
			// 	for (auto j = 0; j < SHM_neworder_queries[laneID].no_ol_cnt; ++j) {
			// 		auto w_id = SHM_neworder_queries[laneID].no_w_id - 1;
			// 		auto d_id = SHM_neworder_queries[laneID].no_d_id - 1;
			// 		auto orderline_id = neworder_results[i + laneID].orderline_id[j];
			// 		auto idx = (w_id * DIST_PER_WH + d_id) * OL_PER_DIST + orderline_id;
			// 		auto r_marked_id = orderline_cm[idx].r_txn_id_;
			// 		if (txn_id > r_marked_id) {
			// 			atomicOr(&neworder_results[i + laneID].war, 1);
			// 		}
			// 		auto w_marked_id = orderline_cm[idx].w_txn_id_;
			// 		if (txn_id > w_marked_id) {
			// 			atomicOr(&neworder_results[i + laneID].waw, 1);
			// 		}
			// 	}
			// }
		}
		__syncthreads();
	}

	__shared__ TPCC_Payment_query SHM_payment_queries[32];
	for (auto i = blockIdx.x << 5; i < payment_cnt; i += gridDim.x << 5) {
		if (warpID == 0 && i + laneID < payment_cnt) {
			SHM_payment_queries[laneID] = payment_queries[i + laneID];
		}
		__syncthreads();
		if (i + laneID < payment_cnt) {
			auto txn_id = SHM_payment_queries[laneID].txn_id;
			if (warpID == 0) {
				// check warehouse war waw
				// auto idx = SHM_payment_queries[laneID].p_w_id;
				// auto r_marked_id = warehouse_cm[idx].r_txn_id_;
				// if (txn_id > r_marked_id) {
				// 	atomicOr(&payment_results[i + laneID].war, 1);
				// }
				// auto w_marked_id = warehouse_cm[idx].w_txn_id_;
				// if (txn_id > w_marked_id) {
				// 	atomicOr(&payment_results[i + laneID].waw, 1);
				// }
			} else if (warpID == 1) {
				// check district war waw
				// auto idx = SHM_payment_queries[laneID].p_w_id * DIST_PER_WH +
				//            SHM_payment_queries[laneID].p_d_id;
				// auto r_marked_id = district_cm[idx].r_txn_id_;
				// if (txn_id > r_marked_id) {
				// 	atomicOr(&payment_results[i + laneID].war, 1);
				// }
				// auto w_marked_id = district_cm[idx].w_txn_id_;
				// if (txn_id > w_marked_id) {
				// 	atomicOr(&payment_results[i + laneID].waw, 1);
				// }
			} else if (warpID == 2) {
				// check customer war waw
				auto idx = ((SHM_payment_queries[laneID].p_w_id - 1) * DIST_PER_WH +
				            (SHM_payment_queries[laneID].p_d_id - 1)) * CUST_PER_DIST +
				           (payment_results[i + laneID].c_id - 1);
				auto r_marked_id = customer_cm[idx].r_txn_id_;
				if (txn_id > r_marked_id) {
					atomicOr(&payment_results[i + laneID].war, 1);
				}
				auto w_marked_id = customer_cm[idx].w_txn_id_;
				if (txn_id > w_marked_id) {
					atomicOr(&payment_results[i + laneID].waw, 1);
				}
			} else if (warpID == 3) {
				// // check history war waw
				// auto history_id = payment_results[i + laneID].history_id;
				// auto idx = history_id;
				// auto r_marked_id = history_cm[idx].r_txn_id_;
				// if (txn_id > r_marked_id) {
				// 	atomicOr(&payment_results[i + laneID].war, 1);
				// }
				// auto w_marked_id = history_cm[idx].w_txn_id_;
				// if (txn_id > w_marked_id) {
				// 	atomicOr(&payment_results[i + laneID].waw, 1);
				// }
			}
		}
		__syncthreads();
	}
}

template<bool FullTPCC>
__global__ void ltpg_validate_neworder_warehouse_kernel(
	WAREHOUSE_Table *warehouse_table, DISTRICT_Table *district_table,
	CUSTOMER_Table *customer_table, HISTORY_Table *history_table,
	NEWORDER_Table *neworder_table, ORDER_Table *order_table,
	ORDERLINE_Table *orderline_table, STOCK_Table *stock_table,
	ITEM_Table *item_table, const CUSTOMER_clast_index *customer_clast_index,
	uint32_t neworder_cnt, uint32_t payment_cnt,
	TPCC_Neworder_query *neworder_queries,
	TPCC_Payment_query *payment_queries,
	LTPG_neworder_result *neworder_results,
	LTPG_payment_result *payment_results,
	LTPG_Txn_Aux *result,
	LTPG_Conflict_Marker *warehouse_cm, LTPG_Conflict_Marker *district_cm,
	LTPG_Conflict_Marker *customer_cm, LTPG_Conflict_Marker *history_cm,
	LTPG_Conflict_Marker *neworder_cm, LTPG_Conflict_Marker *order_cm,
	LTPG_Conflict_Marker *orderline_cm, LTPG_Conflict_Marker *stock_cm,
	LTPG_Conflict_Marker *item_cm) {
	auto thID = threadIdx.x + blockIdx.x * blockDim.x;
	if (thID >= neworder_cnt)return;
	auto txn_id = neworder_queries[thID].txn_id;
	// check warehouse raw
	auto idx = neworder_queries[thID].no_w_id - 1;
	auto w_marked_id = warehouse_cm[idx].w_txn_id_;
	if (txn_id > w_marked_id) {
		atomicOr(&neworder_results[thID].raw, 1);
	}
}

template<bool FullTPCC>
__global__ void ltpg_validate_neworder_district_kernel(
	WAREHOUSE_Table *warehouse_table, DISTRICT_Table *district_table,
	CUSTOMER_Table *customer_table, HISTORY_Table *history_table,
	NEWORDER_Table *neworder_table, ORDER_Table *order_table,
	ORDERLINE_Table *orderline_table, STOCK_Table *stock_table,
	ITEM_Table *item_table, const CUSTOMER_clast_index *customer_clast_index,
	uint32_t neworder_cnt, uint32_t payment_cnt,
	TPCC_Neworder_query *neworder_queries,
	TPCC_Payment_query *payment_queries,
	LTPG_neworder_result *neworder_results,
	LTPG_payment_result *payment_results,
	LTPG_Txn_Aux *result,
	LTPG_Conflict_Marker *warehouse_cm, LTPG_Conflict_Marker *district_cm,
	LTPG_Conflict_Marker *customer_cm, LTPG_Conflict_Marker *history_cm,
	LTPG_Conflict_Marker *neworder_cm, LTPG_Conflict_Marker *order_cm,
	LTPG_Conflict_Marker *orderline_cm, LTPG_Conflict_Marker *stock_cm,
	LTPG_Conflict_Marker *item_cm) {
	auto thID = threadIdx.x + blockIdx.x * blockDim.x;
	if (thID >= neworder_cnt)return;
	auto txn_id = neworder_queries[thID].txn_id;
	// check district raw
	auto w_id = neworder_queries[thID].no_w_id - 1;
	auto d_id = neworder_queries[thID].no_d_id - 1;
	auto idx = w_id * DIST_PER_WH + d_id;
	auto w_marked_id = district_cm[idx].w_txn_id_;
	if (txn_id > w_marked_id) {
		atomicOr(&neworder_results[thID].raw, 1);
	}
}

template<bool FullTPCC>
__global__ void ltpg_validate_neworder_customer_kernel(
	WAREHOUSE_Table *warehouse_table, DISTRICT_Table *district_table,
	CUSTOMER_Table *customer_table, HISTORY_Table *history_table,
	NEWORDER_Table *neworder_table, ORDER_Table *order_table,
	ORDERLINE_Table *orderline_table, STOCK_Table *stock_table,
	ITEM_Table *item_table, const CUSTOMER_clast_index *customer_clast_index,
	uint32_t neworder_cnt, uint32_t payment_cnt,
	TPCC_Neworder_query *neworder_queries,
	TPCC_Payment_query *payment_queries,
	LTPG_neworder_result *neworder_results,
	LTPG_payment_result *payment_results,
	LTPG_Txn_Aux *result,
	LTPG_Conflict_Marker *warehouse_cm, LTPG_Conflict_Marker *district_cm,
	LTPG_Conflict_Marker *customer_cm, LTPG_Conflict_Marker *history_cm,
	LTPG_Conflict_Marker *neworder_cm, LTPG_Conflict_Marker *order_cm,
	LTPG_Conflict_Marker *orderline_cm, LTPG_Conflict_Marker *stock_cm,
	LTPG_Conflict_Marker *item_cm) {
	auto thID = threadIdx.x + blockIdx.x * blockDim.x;
	if (thID >= neworder_cnt)return;
	auto txn_id = neworder_queries[thID].txn_id;
	// check customer raw
	auto idx = (neworder_queries[thID].no_w_id - 1) * DIST_PER_WH * CUST_PER_DIST +
	           (neworder_queries[thID].no_d_id - 1) * CUST_PER_DIST +
	           (neworder_queries[thID].no_c_id - 1);
	auto w_marked_id = customer_cm[idx].w_txn_id_;
	if (txn_id > w_marked_id) {
		atomicOr(&neworder_results[thID].raw, 1);
	}
}

template<bool FullTPCC>
__global__ void ltpg_validate_neworder_stock_kernel(
	WAREHOUSE_Table *warehouse_table, DISTRICT_Table *district_table,
	CUSTOMER_Table *customer_table, HISTORY_Table *history_table,
	NEWORDER_Table *neworder_table, ORDER_Table *order_table,
	ORDERLINE_Table *orderline_table, STOCK_Table *stock_table,
	ITEM_Table *item_table, const CUSTOMER_clast_index *customer_clast_index,
	uint32_t neworder_cnt, uint32_t payment_cnt,
	TPCC_Neworder_query *neworder_queries,
	TPCC_Payment_query *payment_queries,
	LTPG_neworder_result *neworder_results,
	LTPG_payment_result *payment_results,
	LTPG_Txn_Aux *result,
	LTPG_Conflict_Marker *warehouse_cm, LTPG_Conflict_Marker *district_cm,
	LTPG_Conflict_Marker *customer_cm, LTPG_Conflict_Marker *history_cm,
	LTPG_Conflict_Marker *neworder_cm, LTPG_Conflict_Marker *order_cm,
	LTPG_Conflict_Marker *orderline_cm, LTPG_Conflict_Marker *stock_cm,
	LTPG_Conflict_Marker *item_cm) {
	auto thID = threadIdx.x + blockIdx.x * blockDim.x;
	if (thID >= neworder_cnt * 16)return;
	auto q_offset = thID >> 4;
	auto q_id = thID & 0xF;
	auto txn_id = neworder_queries[q_offset].txn_id;
	// check stock war waw
	if (q_id >= neworder_queries[q_offset].no_ol_cnt) return;

	auto s_w_id = neworder_queries[q_offset].no_s_w_id[q_id] - 1;
	auto i_id = neworder_queries[q_offset].no_i_id[q_id] - 1;
	auto idx = s_w_id * MAX_ITEMS + i_id;
	auto r_marked_id = stock_cm[idx].r_txn_id_;
	if (txn_id > r_marked_id) {
		atomicOr(&neworder_results[q_offset].war, 1);
	}
	auto w_marked_id = stock_cm[idx].w_txn_id_;
	if (txn_id > w_marked_id) {
		atomicOr(&neworder_results[q_offset].waw, 1);
	}
}

template<bool FullTPCC>
__global__ void ltpg_validate_payment_customer_kernel(
	WAREHOUSE_Table *warehouse_table, DISTRICT_Table *district_table,
	CUSTOMER_Table *customer_table, HISTORY_Table *history_table,
	NEWORDER_Table *neworder_table, ORDER_Table *order_table,
	ORDERLINE_Table *orderline_table, STOCK_Table *stock_table,
	ITEM_Table *item_table, const CUSTOMER_clast_index *customer_clast_index,
	uint32_t neworder_cnt, uint32_t payment_cnt,
	TPCC_Neworder_query *neworder_queries,
	TPCC_Payment_query *payment_queries,
	LTPG_neworder_result *neworder_results,
	LTPG_payment_result *payment_results,
	LTPG_Txn_Aux *result,
	LTPG_Conflict_Marker *warehouse_cm, LTPG_Conflict_Marker *district_cm,
	LTPG_Conflict_Marker *customer_cm, LTPG_Conflict_Marker *history_cm,
	LTPG_Conflict_Marker *neworder_cm, LTPG_Conflict_Marker *order_cm,
	LTPG_Conflict_Marker *orderline_cm, LTPG_Conflict_Marker *stock_cm,
	LTPG_Conflict_Marker *item_cm) {
	auto thID = threadIdx.x + blockIdx.x * blockDim.x;
	if (thID >= payment_cnt) return;
	auto txn_id = payment_queries[thID].txn_id;
	// check customer war waw
	auto idx = ((payment_queries[thID].p_w_id - 1) * DIST_PER_WH +
	            (payment_queries[thID].p_d_id - 1)) * CUST_PER_DIST +
	           (payment_results[thID].c_id - 1);
	auto r_marked_id = customer_cm[idx].r_txn_id_;
	if (txn_id > r_marked_id) {
		atomicOr(&payment_results[thID].war, 1);
	}
	auto w_marked_id = customer_cm[idx].w_txn_id_;
	if (txn_id > w_marked_id) {
		atomicOr(&payment_results[thID].waw, 1);
	}
}

template<bool FullTPCC>
__global__ void ltpg_commit_kernel(
	WAREHOUSE_Table *warehouse_table, DISTRICT_Table *district_table,
	CUSTOMER_Table *customer_table, HISTORY_Table *history_table,
	NEWORDER_Table *neworder_table, ORDER_Table *order_table,
	ORDERLINE_Table *orderline_table, STOCK_Table *stock_table,
	ITEM_Table *item_table, const CUSTOMER_clast_index *customer_clast_index,
	uint32_t neworder_cnt, uint32_t payment_cnt,
	TPCC_Neworder_query *neworder_queries,
	TPCC_Payment_query *payment_queries,
	LTPG_neworder_result *neworder_results,
	LTPG_payment_result *payment_results,
	LTPG_Txn_Aux *result,
	LTPG_Conflict_Marker *warehouse_cm, LTPG_Conflict_Marker *district_cm,
	LTPG_Conflict_Marker *customer_cm, LTPG_Conflict_Marker *history_cm,
	LTPG_Conflict_Marker *neworder_cm, LTPG_Conflict_Marker *order_cm,
	LTPG_Conflict_Marker *orderline_cm, LTPG_Conflict_Marker *stock_cm,
	LTPG_Conflict_Marker *item_cm) {
	auto thID = threadIdx.x + blockIdx.x * blockDim.x;

	for (auto i = thID; i < neworder_cnt; i += gridDim.x * blockDim.x) {
		auto raw = neworder_results[i].raw;
		auto war = neworder_results[i].war;
		auto waw = neworder_results[i].waw;

		auto res = waw == 0 && (raw == 0 || war == 0);
		auto commit = res ? 1 : 0;
		auto abort = res ? 0 : 1;
		atomicAdd(&result[0].commit_cnt, commit);
		atomicAdd(&result[0].abort_cnt, abort);
		// if (waw == 0 && (raw == 0 || war == 0)) {
		// 	atomicAdd(&result[0].commit_cnt, 1);
		// } else {
		// 	atomicAdd(&result[0].abort_cnt, 1);
		// }
		if (waw == 0 && (raw == 0 || war == 0)) {
			for (auto j = 0; j < neworder_queries[i].no_ol_cnt; ++j) {
				auto w_id = neworder_queries[i].no_s_w_id[j] - 1;
				auto i_id = neworder_queries[i].no_i_id[j] - 1;
				auto stock_idx = w_id * MAX_ITEMS + i_id;
				stock_table[stock_idx].S_QUANTITY -= neworder_results[i].s_quantity[j];
				stock_table[stock_idx].S_YTD += neworder_results[i].s_ytd[j];
				stock_table[stock_idx].S_ORDER_CNT += 1;
				stock_table[stock_idx].S_REMOTE_CNT += neworder_results[i].s_remote_cnt[j];
			}
		}
	}
	__syncthreads();

	for (auto i = thID; i < payment_cnt; i += gridDim.x * blockDim.x) {
		auto raw = payment_results[i].raw;
		auto war = payment_results[i].war;
		auto waw = payment_results[i].waw;

		auto res = waw == 0 && (raw == 0 || war == 0);
		auto commit = res ? 1 : 0;
		auto abort = res ? 0 : 1;
		atomicAdd(&result[0].commit_cnt, commit);
		atomicAdd(&result[0].abort_cnt, abort);
		// if (waw == 0 && (raw == 0 || war == 0)) {
		// 	atomicAdd(&result[0].commit_cnt, 1);
		// } else {
		// 	atomicAdd(&result[0].abort_cnt, 1);
		// }

		// delay update warehouse and district
		if (waw == 0 && (raw == 0 || war == 0)) {
			auto h_amount = payment_queries[i].p_h_amount;
			auto w_id = payment_queries[i].p_w_id - 1;
			atomicAdd(&warehouse_table[w_id].W_YTD, h_amount);
			auto d_id = payment_queries[i].p_d_id - 1;
			atomicAdd(&district_table[w_id * DIST_PER_WH + d_id].D_YTD, h_amount);
			auto c_id = payment_results[i].c_id - 1;
			customer_table[(w_id * DIST_PER_WH + d_id) * CUST_PER_DIST + c_id].C_BALANCE -= h_amount;
			customer_table[(w_id * DIST_PER_WH + d_id) * CUST_PER_DIST + c_id].C_YTD_PAYMENT += h_amount;
			customer_table[(w_id * DIST_PER_WH + d_id) * CUST_PER_DIST + c_id].C_PAYMENT_CNT += 1;
		}
	}
	__syncthreads();
}

template<bool FullTPCC>
__global__ void ltpg_commit_neworder_kernel(
	WAREHOUSE_Table *warehouse_table, DISTRICT_Table *district_table,
	CUSTOMER_Table *customer_table, HISTORY_Table *history_table,
	NEWORDER_Table *neworder_table, ORDER_Table *order_table,
	ORDERLINE_Table *orderline_table, STOCK_Table *stock_table,
	ITEM_Table *item_table, const CUSTOMER_clast_index *customer_clast_index,
	uint32_t neworder_cnt, uint32_t payment_cnt,
	TPCC_Neworder_query *neworder_queries,
	TPCC_Payment_query *payment_queries,
	LTPG_neworder_result *neworder_results,
	LTPG_payment_result *payment_results,
	LTPG_Txn_Aux *result,
	LTPG_Conflict_Marker *warehouse_cm, LTPG_Conflict_Marker *district_cm,
	LTPG_Conflict_Marker *customer_cm, LTPG_Conflict_Marker *history_cm,
	LTPG_Conflict_Marker *neworder_cm, LTPG_Conflict_Marker *order_cm,
	LTPG_Conflict_Marker *orderline_cm, LTPG_Conflict_Marker *stock_cm,
	LTPG_Conflict_Marker *item_cm) {
	auto thID = threadIdx.x + blockIdx.x * blockDim.x;

	if (thID >= neworder_cnt) return;
	auto raw = neworder_results[thID].raw;
	auto war = neworder_results[thID].war;
	auto waw = neworder_results[thID].waw;

	auto res = waw == 0 && (raw == 0 || war == 0);
	auto commit = res ? 1 : 0;
	auto abort = res ? 0 : 1;
	atomicAdd(&result[0].commit_cnt, commit);
	atomicAdd(&result[0].abort_cnt, abort);
	if (waw == 0 && (raw == 0 || war == 0)) {
		for (auto j = 0; j < neworder_queries[thID].no_ol_cnt; ++j) {
			auto w_id = neworder_queries[thID].no_s_w_id[j] - 1;
			auto i_id = neworder_queries[thID].no_i_id[j] - 1;
			auto stock_idx = w_id * MAX_ITEMS + i_id;
			stock_table[stock_idx].S_QUANTITY -= neworder_results[thID].s_quantity[j];
			stock_table[stock_idx].S_YTD += neworder_results[thID].s_ytd[j];
			stock_table[stock_idx].S_ORDER_CNT += 1;
			stock_table[stock_idx].S_REMOTE_CNT += neworder_results[thID].s_remote_cnt[j];
		}
	}
}

template<bool FullTPCC>
__global__ void ltpg_commit_payment_kernel(
	WAREHOUSE_Table *warehouse_table, DISTRICT_Table *district_table,
	CUSTOMER_Table *customer_table, HISTORY_Table *history_table,
	NEWORDER_Table *neworder_table, ORDER_Table *order_table,
	ORDERLINE_Table *orderline_table, STOCK_Table *stock_table,
	ITEM_Table *item_table, const CUSTOMER_clast_index *customer_clast_index,
	uint32_t neworder_cnt, uint32_t payment_cnt,
	TPCC_Neworder_query *neworder_queries,
	TPCC_Payment_query *payment_queries,
	LTPG_neworder_result *neworder_results,
	LTPG_payment_result *payment_results,
	LTPG_Txn_Aux *result,
	LTPG_Conflict_Marker *warehouse_cm, LTPG_Conflict_Marker *district_cm,
	LTPG_Conflict_Marker *customer_cm, LTPG_Conflict_Marker *history_cm,
	LTPG_Conflict_Marker *neworder_cm, LTPG_Conflict_Marker *order_cm,
	LTPG_Conflict_Marker *orderline_cm, LTPG_Conflict_Marker *stock_cm,
	LTPG_Conflict_Marker *item_cm) {
	auto thID = threadIdx.x + blockIdx.x * blockDim.x;
	if (thID >= payment_cnt)return;
	auto raw = payment_results[thID].raw;
	auto war = payment_results[thID].war;
	auto waw = payment_results[thID].waw;

	auto res = waw == 0 && (raw == 0 || war == 0);
	auto commit = res ? 1 : 0;
	auto abort = res ? 0 : 1;
	atomicAdd(&result[0].commit_cnt, commit);
	atomicAdd(&result[0].abort_cnt, abort);

	// delay update warehouse and district
	if (waw == 0 && (raw == 0 || war == 0)) {
		auto h_amount = payment_queries[thID].p_h_amount;
		auto w_id = payment_queries[thID].p_w_id - 1;
		atomicAdd(&warehouse_table[w_id].W_YTD, h_amount);
		auto d_id = payment_queries[thID].p_d_id - 1;
		atomicAdd(&district_table[w_id * DIST_PER_WH + d_id].D_YTD, h_amount);
		auto c_id = payment_results[thID].c_id - 1;
		customer_table[(w_id * DIST_PER_WH + d_id) * CUST_PER_DIST + c_id].C_BALANCE -= h_amount;
		customer_table[(w_id * DIST_PER_WH + d_id) * CUST_PER_DIST + c_id].C_YTD_PAYMENT += h_amount;
		customer_table[(w_id * DIST_PER_WH + d_id) * CUST_PER_DIST + c_id].C_PAYMENT_CNT += 1;
	}
}

__global__ void ltpg_execute_ycsb_kernel(
	YCSB_Table *ycsb_table,
	uint32_t batch_size,
	YCSB_query *ycsb_queries,
	LTPG_ycsb_result *ycsb_results,
	LTPG_Txn_Aux *result,
	LTPG_Conflict_Marker *ycsb_cm, YCSBSlot *out) {
	auto thID = threadIdx.x + blockIdx.x * blockDim.x;
	if (thID >= batch_size) return;

	const uint32_t txn_id = thID;

	for (int i = 0; i < YCSB_REQ_PER_TXN; ++i) {
		auto key = ycsb_queries[thID].requests[i].key;
		auto type = ycsb_queries[thID].requests[i].op;

		int idx = key;

		if (type == YCSB_OP::READ) {
			out[thID * YCSB_REQ_PER_TXN + i] = {ycsb_table[idx].txn_id, YCSBState::Read};
			ltpg_read_conflict_marker(idx, ycsb_cm, txn_id);
		} else if (type == YCSB_OP::UPDATE) {
			ltpg_write_conflict_marker(idx, ycsb_cm, txn_id);
		}
	}
}

__global__ void ltpg_validate_ycsb_kernel(
	YCSB_Table *ycsb_table,
	uint32_t batch_size,
	YCSB_query *ycsb_queries,
	LTPG_ycsb_result *ycsb_results,
	LTPG_Txn_Aux *result,
	LTPG_Conflict_Marker *ycsb_cm) {
	auto thID = threadIdx.x + blockIdx.x * blockDim.x;
	if (thID >= batch_size) return;

	const uint32_t txn_id = thID;

	for (int i = 0; i < YCSB_REQ_PER_TXN; ++i) {
		auto key = ycsb_queries[thID].requests[i].key;
		auto type = ycsb_queries[thID].requests[i].op;
		// Blind overwrites require validation for every key, including hot rows.
		int idx = key;

		auto w_marked_id = ycsb_cm[idx].w_txn_id_;
		auto r_marked_id = ycsb_cm[idx].r_txn_id_;

		if (type == YCSB_OP::READ) {
			if (txn_id > w_marked_id) {
				atomicOr(&ycsb_results[thID].raw, 1);
			}
		} else if (type == YCSB_OP::UPDATE) {
			if (txn_id > r_marked_id) {
				atomicOr(&ycsb_results[thID].war, 1);
			}
			if (txn_id > w_marked_id) {
				atomicOr(&ycsb_results[thID].waw, 1);
			}
		}
	}
}

__global__ void ltpg_commit_ycsb_kernel(
	YCSB_Table *ycsb_table,
	uint32_t batch_size,
	YCSB_query *ycsb_queries,
	LTPG_ycsb_result *ycsb_results,
	LTPG_Txn_Aux *result,
	LTPG_Conflict_Marker *ycsb_cm, YCSBSlot *out) {
	auto thID = threadIdx.x + blockIdx.x * blockDim.x;
	if (thID >= batch_size) return;

	auto raw = ycsb_results[thID].raw;
	auto war = ycsb_results[thID].war;
	auto waw = ycsb_results[thID].waw;

	// 只有当没有冲突时才提交
	auto res = waw == 0 && (raw == 0 || war == 0);
	auto commit = res ? 1 : 0;
	auto abort = res ? 0 : 1;
	atomicAdd(&result[0].commit_cnt, commit);
	atomicAdd(&result[0].abort_cnt, abort);

	const auto &q = ycsb_queries[thID];
	for (int i = 0; i < YCSB_REQ_PER_TXN; ++i) {
		auto &slot = out[thID * YCSB_REQ_PER_TXN + i];
		if (!res) {
			slot = {0, YCSBState::Aborted};
		} else if (q.requests[i].op == YCSB_OP::UPDATE) {
			// WAW validation leaves at most one committed writer per key.
			ycsb_table[q.requests[i].key].txn_id = q.write_value;
			slot = {q.write_value, YCSBState::Updated};
		}
	}
}

#include "THEOHandle.cuh"

#include <chrono>

#include "common_gpu.cuh"

THEOHandle::THEOHandle(const WorkloadConfig &config)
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
	  tbl_item_size_(MAX_ITEMS) {
	if (config_.benchmark == TPCC) {
		CUDA_CHECK(cudaMalloc(&neworder_query_d_, neworder_size_ * sizeof(TPCC_Neworder_query)));
		CUDA_CHECK(cudaMalloc(&payment_query_d_, payment_size_ * sizeof(TPCC_Payment_query)));
		CUDA_CHECK(cudaMalloc(&neworder_results_d_, neworder_size_ * sizeof(THEO_neworder_result)));
		CUDA_CHECK(cudaMalloc(&payment_results_d_, payment_size_ * sizeof(THEO_payment_result)));

		CUDA_CHECK(cudaMallocHost(&txn_aux_h_,sizeof(THEO_Txn_Aux)));
		CUDA_CHECK(cudaMalloc(&txn_aux_h_->order_id, tbl_district_size_ * sizeof(uint32_t)));
		CUDA_CHECK(cudaMalloc(&txn_aux_h_->neworder_id, tbl_district_size_ * sizeof(uint32_t)));
		CUDA_CHECK(cudaMalloc(&txn_aux_h_->history_id, tbl_district_size_ * sizeof(uint32_t)));
		CUDA_CHECK(cudaMalloc(&txn_aux_h_->orderline_id, tbl_district_size_ * sizeof(uint32_t)));
		CUDA_CHECK(cudaMalloc(&txn_aux_d_,sizeof(THEO_Txn_Aux)));
		CUDA_CHECK(cudaMemcpy(txn_aux_d_,txn_aux_h_,
			sizeof(THEO_Txn_Aux),cudaMemcpyHostToDevice));
	} else if (config_.benchmark == YCSB) {
		CUDA_CHECK(cudaMalloc(&ycsb_query_d_,batch_size_ * sizeof(YCSB_Table)));
	}
	CUDA_CHECK(cudaStreamCreate(&copy_stream_));
	CUDA_CHECK(cudaStreamCreate(&exec_stream_));


	clear_auxiliary_struct();

	PrintGpuMemoryUsage();
}

THEOHandle::~THEOHandle() {
	if (config_.benchmark == TPCC) {
		CUDA_CHECK(cudaFree(neworder_query_d_));
		CUDA_CHECK(cudaFree(payment_query_d_));
		CUDA_CHECK(cudaFree(neworder_results_d_));
		CUDA_CHECK(cudaFree(payment_results_d_));

		CUDA_CHECK(cudaFree(txn_aux_h_->order_id));
		CUDA_CHECK(cudaFree(txn_aux_h_->neworder_id));
		CUDA_CHECK(cudaFree(txn_aux_h_->history_id));
		CUDA_CHECK(cudaFree(txn_aux_h_->orderline_id));
		CUDA_CHECK(cudaFreeHost(txn_aux_h_));
		CUDA_CHECK(cudaFree(txn_aux_d_));
	} else if (config_.benchmark == YCSB) {
		CUDA_CHECK(cudaFree(ycsb_query_d_));
	}

	CUDA_CHECK(cudaStreamDestroy(copy_stream_));
	CUDA_CHECK(cudaStreamDestroy(exec_stream_));


	PrintGpuMemoryUsage();
}

void THEOHandle::import_tpcc(void *export_queries, TPCC_OP type) {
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

void THEOHandle::import_ycsb(void *export_queries) {
	auto start = std::chrono::high_resolution_clock::now();

	CUDA_CHECK(cudaMemcpyAsync(ycsb_query_d_, export_queries,
		batch_size_ * sizeof(YCSB_Table), cudaMemcpyHostToDevice,copy_stream_));

	auto stop = std::chrono::high_resolution_clock::now();
	copy_time_ += std::chrono::duration_cast<std::chrono::microseconds>(stop - start).count();
}

void THEOHandle::print_stats() {
	std::cout << "  [THEOHandle] copy time cost: " << copy_time_ / batch_cnt_ << " μs" << std::endl;
	std::cout << "  [THEOHandle] exec time cost: " << exec_time_ / batch_cnt_ << " μs" << std::endl;
	std::cout << "  [THEOHandle] avg commit cnt: " << total_commit_cnt_ / batch_cnt_ << std::endl;
	std::cout << "  [THEOHandle] avg abort cnt : " << total_abort_cnt_ / batch_cnt_ << std::endl;
}


void THEOHandle::run(void *gpu_db_handle) {
	auto start = std::chrono::high_resolution_clock::now();
	CUDA_CHECK(cudaStreamSynchronize(copy_stream_));
	if (config_.benchmark == TPCC) {
	} else if (config_.benchmark == YCSB) {
	} else {
	}
	++batch_cnt_;
	auto stop = std::chrono::high_resolution_clock::now();
	exec_time_ += std::chrono::duration_cast<std::chrono::microseconds>(stop - start).count();
	clear_auxiliary_struct();
}

void THEOHandle::get_results(uint32_t &commit_cnt, uint32_t &abort_cnt) {
	if (config_.benchmark == TPCC) {
		commit_cnt = neworder_size_ + payment_size_;
		abort_cnt = 0;
	} else if (config_.benchmark == YCSB) {
		commit_cnt = batch_size_;
		abort_cnt = 0;
	} else {
	}
	total_commit_cnt_ += commit_cnt;
	total_abort_cnt_ += abort_cnt;
}

void THEOHandle::clear_auxiliary_struct() {
	if (config_.benchmark == TPCC) {
		CUDA_CHECK(cudaMemsetAsync(neworder_results_d_,0,
			neworder_size_*sizeof(THEO_neworder_result),copy_stream_));
		CUDA_CHECK(cudaMemsetAsync(payment_results_d_,0,
			payment_size_*sizeof(THEO_payment_result),copy_stream_));

		CUDA_CHECK(cudaMemsetAsync(txn_aux_h_->order_id,0,
			tbl_district_size_*sizeof(uint32_t),copy_stream_));
		CUDA_CHECK(cudaMemsetAsync(txn_aux_h_->neworder_id,0,
			tbl_district_size_*sizeof(uint32_t),copy_stream_));
		CUDA_CHECK(cudaMemsetAsync(txn_aux_h_->history_id,0,
			tbl_district_size_*sizeof(uint32_t),copy_stream_));
		CUDA_CHECK(cudaMemsetAsync(txn_aux_h_->orderline_id,0,
			tbl_district_size_*sizeof(uint32_t),copy_stream_));
		// txn_aux_h_->commit_cnt = 0;
		// txn_aux_h_->abort_cnt = 0;
		CUDA_CHECK(cudaMemcpyAsync(txn_aux_d_,txn_aux_h_,
			sizeof(THEO_Txn_Aux),cudaMemcpyHostToDevice,copy_stream_));
	} else if (config_.benchmark == YCSB) {
	} else {
	}
}

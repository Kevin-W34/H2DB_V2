#include "EPICHandle.cuh"



#include <chrono>
#include <cub/cub.cuh>

#include "common_gpu.cuh"
#include "cooperative_groups.h"
#include "cooperative_groups/scan.h"

EPICHandle::EPICHandle(const WorkloadConfig &config)
	: config_(config), batch_size_(config.batch_size),
	  neworder_size_(config.batch_size * config.txn_rate),
	  payment_size_(config.batch_size - config.batch_size * config.txn_rate),
	  tbl_warehouse_size_(config.scale_factor),
	  tbl_district_size_(config.scale_factor * DIST_PER_WH),
	  tbl_customer_size_(config.scale_factor * DIST_PER_WH * CUST_PER_DIST),
	  tbl_history_size_(config.scale_factor * DIST_PER_WH * CUST_PER_DIST),
	  tbl_neworder_size_(config.scale_factor * DIST_PER_WH * CUST_PER_DIST),
	  tbl_order_size_(config.scale_factor * DIST_PER_WH * CUST_PER_DIST),
	  tbl_orderline_size_(config.scale_factor * DIST_PER_WH * OL_PER_DIST),
	  tbl_stock_size_(config.scale_factor * MAX_ITEMS),
	  tbl_item_size_(MAX_ITEMS) {
	CUDA_CHECK(cudaMalloc(&neworder_query_d_, neworder_size_ * sizeof(TPCC_Neworder_query)));
	CUDA_CHECK(cudaMalloc(&payment_query_d_, payment_size_ * sizeof(TPCC_Payment_query)));
	CUDA_CHECK(cudaMalloc(&neworder_results_d_, neworder_size_ * sizeof(EPIC_neworder_result)));
	CUDA_CHECK(cudaMalloc(&payment_results_d_, payment_size_ * sizeof(EPIC_payment_result)));

	neworder_results_h_ = new EPIC_neworder_result[neworder_size_];
	payment_results_h_ = new EPIC_payment_result[payment_size_];

	CUDA_CHECK(cudaStreamCreate(&copy_stream_));
	CUDA_CHECK(cudaStreamCreate(&exec_stream_));
	CUDA_CHECK(cudaStreamCreate(&customer_stream_));
	CUDA_CHECK(cudaStreamCreate(&stock_stream_));

	CUDA_CHECK(cudaMallocHost(&txn_aux_h_,sizeof(EPIC_Txn_Aux)));
	txn_aux_h_->commit_cnt = 0;
	txn_aux_h_->abort_cnt = 0;
	CUDA_CHECK(cudaMalloc(&txn_aux_h_->order_id, tbl_district_size_ * sizeof(uint32_t)));
	CUDA_CHECK(cudaMalloc(&txn_aux_h_->neworder_id, tbl_district_size_ * sizeof(uint32_t)));
	CUDA_CHECK(cudaMalloc(&txn_aux_h_->history_id, tbl_district_size_ * sizeof(uint32_t)));
	CUDA_CHECK(cudaMalloc(&txn_aux_h_->orderline_id, tbl_district_size_ * sizeof(uint32_t)));
	CUDA_CHECK(cudaMalloc(&txn_aux_h_->query_offset, batch_size_ * sizeof(uint32_t)));
	CUDA_CHECK(cudaMalloc(&txn_aux_d_,sizeof(EPIC_Txn_Aux)));
	CUDA_CHECK(cudaMemcpy(txn_aux_d_,txn_aux_h_,
		sizeof(EPIC_Txn_Aux),cudaMemcpyHostToDevice));



	clear_auxiliary_struct();
	PrintGpuMemoryUsage();
}

EPICHandle::~EPICHandle() {
	CUDA_CHECK(cudaFree(neworder_query_d_));
	CUDA_CHECK(cudaFree(payment_query_d_));
	CUDA_CHECK(cudaFree(neworder_results_d_));
	CUDA_CHECK(cudaFree(payment_results_d_));

	delete[] neworder_results_h_;
	delete[] payment_results_h_;

	CUDA_CHECK(cudaStreamDestroy(copy_stream_));
	CUDA_CHECK(cudaStreamDestroy(exec_stream_));
	CUDA_CHECK(cudaStreamDestroy(customer_stream_));
	CUDA_CHECK(cudaStreamDestroy(stock_stream_));

	CUDA_CHECK(cudaFree(txn_aux_h_->order_id));
	CUDA_CHECK(cudaFree(txn_aux_h_->neworder_id));
	CUDA_CHECK(cudaFree(txn_aux_h_->history_id));
	CUDA_CHECK(cudaFree(txn_aux_h_->orderline_id));
	CUDA_CHECK(cudaFree(txn_aux_h_->query_offset));
	CUDA_CHECK(cudaFreeHost(txn_aux_h_));
	CUDA_CHECK(cudaFree(txn_aux_d_));

	PrintGpuMemoryUsage();
}

void EPICHandle::import(void *export_queries, TPCC_OP type) {
	auto start = std::chrono::high_resolution_clock::now();
	if (type == TPCC_OP::NEWORDER) {
		neworder_query_h_ = static_cast<TPCC_Neworder_query *>(export_queries);
		CUDA_CHECK(cudaMemcpyAsync(neworder_query_d_, export_queries,
			neworder_size_ * sizeof(TPCC_Neworder_query), cudaMemcpyHostToDevice,copy_stream_));
	} else if (type == TPCC_OP::PAYMENT) {
		payment_query_h_ = static_cast<TPCC_Payment_query *>(export_queries);
		CUDA_CHECK(cudaMemcpyAsync(payment_query_d_, export_queries,
			payment_size_*sizeof(TPCC_Payment_query), cudaMemcpyHostToDevice,copy_stream_));
	} else {
		std::cout << "Unsupported type" << std::endl;
	}
	auto stop = std::chrono::high_resolution_clock::now();
	copy_time_ += std::chrono::duration_cast<std::chrono::microseconds>(stop - start).count();
}

void EPICHandle::print_stats() {
	std::cout << "  [EPICHandle] copy time cost: " << copy_time_ / batch_cnt_ << " μs" << std::endl;
	std::cout << "  [EPICHandle] exec time cost: " << exec_time_ / batch_cnt_ << " μs" << std::endl;
	std::cout << "  [EPICHandle] avg commit cnt: " << total_commit_cnt_ / batch_cnt_ << std::endl;
	std::cout << "  [EPICHandle] avg abort cnt : " << total_abort_cnt_ / batch_cnt_ << std::endl;
}

void EPICHandle::run(void *gpu_db_handle) {
	auto start = std::chrono::high_resolution_clock::now();
	CUDA_CHECK(cudaStreamSynchronize(copy_stream_));
	if (config_.benchmark == TPCC) {
		auto tpcc_db = static_cast<TPCCGPUDatabase *>(gpu_db_handle);



		CUDA_CHECK(cudaStreamSynchronize(customer_stream_));
		CUDA_CHECK(cudaStreamSynchronize(stock_stream_));
	} else if (config_.benchmark == YCSB) {
	} else {
	}
	auto stop = std::chrono::high_resolution_clock::now();
	exec_time_ += std::chrono::duration_cast<std::chrono::microseconds>(stop - start).count();
	++batch_cnt_;
	clear_auxiliary_struct();
}

void EPICHandle::get_results(uint32_t &commit_cnt, uint32_t &abort_cnt) {
	// std::cout << "[EPICHandle] commit cnt:" << commit_cnt_ << ", abort cnt:" << abort_cnt_ << std::endl;
	commit_cnt = neworder_size_ + payment_size_;
	abort_cnt = 0;
	total_commit_cnt_ += commit_cnt;
	total_abort_cnt_ += abort_cnt;
}

void EPICHandle::clear_auxiliary_struct() {
	CUDA_CHECK(cudaMemsetAsync(neworder_query_d_,0,
		neworder_size_*sizeof(TPCC_Neworder_query),copy_stream_));
	CUDA_CHECK(cudaMemsetAsync(payment_query_d_,0,
		payment_size_*sizeof(TPCC_Payment_query),copy_stream_));
	CUDA_CHECK(cudaMemsetAsync(neworder_results_d_,0,
		neworder_size_*sizeof(EPIC_neworder_result),copy_stream_));
	CUDA_CHECK(cudaMemsetAsync(payment_results_d_,0,
		payment_size_*sizeof(EPIC_payment_result),copy_stream_));

	// CUDA_CHECK(cudaMemsetAsync(txn_aux_h_->order_id,0,
	// 	tbl_district_size_*sizeof(uint32_t),copy_stream_));
	// CUDA_CHECK(cudaMemsetAsync(txn_aux_h_->neworder_id,0,
	// 	tbl_district_size_*sizeof(uint32_t),copy_stream_));
	// CUDA_CHECK(cudaMemsetAsync(txn_aux_h_->history_id,0,
	// 	tbl_district_size_*sizeof(uint32_t),copy_stream_));
	// CUDA_CHECK(cudaMemsetAsync(txn_aux_h_->orderline_id,0,
	// 	tbl_district_size_*sizeof(uint32_t),copy_stream_));
	// CUDA_CHECK(cudaMemsetAsync(txn_aux_h_->query_offset,0,
	// 	batch_size_*sizeof(uint32_t),copy_stream_));
	// CUDA_CHECK(cudaMemsetAsync(&txn_aux_d_->commit_cnt,0,
	// 	sizeof(uint32_t),copy_stream_));
	// CUDA_CHECK(cudaMemsetAsync(&txn_aux_d_->abort_cnt,0,
	// 	sizeof(uint32_t),copy_stream_));

}
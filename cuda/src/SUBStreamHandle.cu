#include "SUBStreamHandle.cuh"


#include <chrono>
#include <cub/device/device_scan.cuh>
#include <cub/warp/warp_merge_sort.cuh>

#include "common_gpu.cuh"
#include "cooperative_groups.h"
#include "cooperative_groups/scan.h"

SUBStreamHandle::SUBStreamHandle(const WorkloadConfig &config)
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
	CUDA_CHECK(cudaMalloc(&neworder_results_d_, neworder_size_ * sizeof(SUBStream_neworder_result)));
	CUDA_CHECK(cudaMalloc(&payment_results_d_, payment_size_ * sizeof(SUBStream_payment_result)));

	// neworder_query_h_= new TPCC_Neworder_query[neworder_size_];
	// payment_query_h_= new TPCC_Payment_query[payment_size_];
	neworder_results_h_ = new SUBStream_neworder_result[neworder_size_];
	payment_results_h_ = new SUBStream_payment_result[payment_size_];

	CUDA_CHECK(cudaStreamCreate(&copy_stream_));
	CUDA_CHECK(cudaStreamCreate(&exec_stream_));
	CUDA_CHECK(cudaStreamCreate(&customer_stream_));
	CUDA_CHECK(cudaStreamCreate(&stock_stream_));

	CUDA_CHECK(cudaMallocHost(&txn_aux_h_,sizeof(SUBStream_Txn_Aux)));
	txn_aux_h_->commit_cnt = 0;
	txn_aux_h_->abort_cnt = 0;
	CUDA_CHECK(cudaMalloc(&txn_aux_h_->order_id, tbl_district_size_ * sizeof(uint32_t)));
	CUDA_CHECK(cudaMalloc(&txn_aux_h_->neworder_id, tbl_district_size_ * sizeof(uint32_t)));
	CUDA_CHECK(cudaMalloc(&txn_aux_h_->history_id, tbl_district_size_ * sizeof(uint32_t)));
	CUDA_CHECK(cudaMalloc(&txn_aux_h_->orderline_id, tbl_district_size_ * sizeof(uint32_t)));
	CUDA_CHECK(cudaMalloc(&txn_aux_h_->query_offset, batch_size_ * sizeof(uint32_t)));
	CUDA_CHECK(cudaMalloc(&txn_aux_d_,sizeof(SUBStream_Txn_Aux)));
	CUDA_CHECK(cudaMemcpy(txn_aux_d_,txn_aux_h_,
		sizeof(SUBStream_Txn_Aux),cudaMemcpyHostToDevice));

	CUDA_CHECK(cudaMallocHost(&tbl_customer_record_h_,sizeof(SUBStream_table_record)));
	tbl_customer_record_h_->cur_offset = 0;
	CUDA_CHECK(cudaMalloc(&tbl_customer_record_h_->query_record,batch_size_*sizeof(uint32_t)));
	CUDA_CHECK(cudaMalloc(&tbl_customer_record_h_->query_txn_id,batch_size_*sizeof(uint32_t)));
	CUDA_CHECK(cudaMalloc(&tbl_customer_record_h_->query_record_out,batch_size_*sizeof(uint32_t)));
	CUDA_CHECK(cudaMalloc(&tbl_customer_record_h_->query_txn_id_out,batch_size_*sizeof(uint32_t)));
	CUDA_CHECK(cudaMalloc(&tbl_customer_record_h_->query_cnt,tbl_customer_size_*sizeof(uint32_t)));
	CUDA_CHECK(cudaMalloc(&tbl_customer_record_h_->query_offset,tbl_customer_size_*sizeof(uint32_t)));
	CUDA_CHECK(cudaMalloc(&tbl_customer_record_h_->query_mark,tbl_customer_size_*sizeof(uint32_t)));
	CUDA_CHECK(cudaMalloc(&tbl_customer_record_h_->query_mark_offset,tbl_customer_size_*sizeof(uint32_t)));
	CUDA_CHECK(cudaMalloc(&tbl_customer_record_h_->record_inside_offset,tbl_customer_size_*sizeof(uint32_t)));
	CUDA_CHECK(cudaMalloc(&tbl_customer_record_h_->uni_record_id,tbl_customer_size_*sizeof(uint32_t)));
	CUDA_CHECK(cudaMalloc(&tbl_customer_record_d_,sizeof(SUBStream_table_record)));
	CUDA_CHECK(cudaMemcpy(tbl_customer_record_d_,tbl_customer_record_h_,
		sizeof(SUBStream_table_record),cudaMemcpyHostToDevice));

	CUDA_CHECK(cudaMallocHost(&tbl_stock_record_h_,sizeof(SUBStream_table_record)));
	tbl_stock_record_h_->cur_offset = 0;
	CUDA_CHECK(cudaMalloc(&tbl_stock_record_h_->query_record,neworder_size_*MAX_OL_CNT*sizeof(uint32_t)));
	CUDA_CHECK(cudaMalloc(&tbl_stock_record_h_->query_txn_id,neworder_size_*MAX_OL_CNT*sizeof(uint32_t)));
	CUDA_CHECK(cudaMalloc(&tbl_stock_record_h_->query_record_out,neworder_size_*MAX_OL_CNT*sizeof(uint32_t)));
	CUDA_CHECK(cudaMalloc(&tbl_stock_record_h_->query_txn_id_out,neworder_size_*MAX_OL_CNT*sizeof(uint32_t)));
	CUDA_CHECK(cudaMalloc(&tbl_stock_record_h_->query_cnt,tbl_stock_size_*sizeof(uint32_t)));
	CUDA_CHECK(cudaMalloc(&tbl_stock_record_h_->query_offset,tbl_stock_size_*sizeof(uint32_t)));
	CUDA_CHECK(cudaMalloc(&tbl_stock_record_h_->query_mark,tbl_stock_size_*sizeof(uint32_t)));
	CUDA_CHECK(cudaMalloc(&tbl_stock_record_h_->query_mark_offset,tbl_stock_size_*sizeof(uint32_t)));
	CUDA_CHECK(cudaMalloc(&tbl_stock_record_h_->record_inside_offset,tbl_stock_size_*sizeof(uint32_t)));
	CUDA_CHECK(cudaMalloc(&tbl_stock_record_h_->uni_record_id,tbl_stock_size_*sizeof(uint32_t)));
	CUDA_CHECK(cudaMalloc(&tbl_stock_record_d_,sizeof(SUBStream_table_record)));
	CUDA_CHECK(cudaMemcpy(tbl_stock_record_d_,tbl_stock_record_h_,
		sizeof(SUBStream_table_record),cudaMemcpyHostToDevice));

	cub::DeviceScan::ExclusiveSum(
		customer_query_cnt_temp_storage_,
		customer_query_cnt_temp_storage_bytes_,
		tbl_customer_record_h_->query_cnt, tbl_customer_record_h_->query_offset,
		tbl_customer_size_, customer_stream_);
	CUDA_CHECK(cudaMalloc(&customer_query_cnt_temp_storage_,customer_query_cnt_temp_storage_bytes_));
	cub::DeviceScan::ExclusiveSum(
		stock_exclusive_sum_temp_storage_,
		stock_exclusive_sum_temp_storage_bytes_,
		tbl_stock_record_h_->query_cnt, tbl_stock_record_h_->query_offset,
		tbl_stock_size_, stock_stream_);
	CUDA_CHECK(cudaMalloc(&stock_exclusive_sum_temp_storage_,stock_exclusive_sum_temp_storage_bytes_));
	clear_auxiliary_struct();
	PrintGpuMemoryUsage();
}

SUBStreamHandle::~SUBStreamHandle() {
	CUDA_CHECK(cudaFree(neworder_query_d_));
	CUDA_CHECK(cudaFree(payment_query_d_));
	CUDA_CHECK(cudaFree(neworder_results_d_));
	CUDA_CHECK(cudaFree(payment_results_d_));
	// delete[] neworder_query_h_;
	// delete[] payment_query_h_;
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

	CUDA_CHECK(cudaFree(tbl_customer_record_h_->query_record));
	CUDA_CHECK(cudaFree(tbl_customer_record_h_->query_txn_id));
	CUDA_CHECK(cudaFree(tbl_customer_record_h_->query_record_out));
	CUDA_CHECK(cudaFree(tbl_customer_record_h_->query_txn_id_out));
	CUDA_CHECK(cudaFree(tbl_customer_record_h_->query_cnt));
	CUDA_CHECK(cudaFree(tbl_customer_record_h_->query_offset));
	CUDA_CHECK(cudaFree(tbl_customer_record_h_->query_mark));
	CUDA_CHECK(cudaFree(tbl_customer_record_h_->query_mark_offset));
	CUDA_CHECK(cudaFree(tbl_customer_record_h_->record_inside_offset));
	CUDA_CHECK(cudaFree(tbl_customer_record_h_->uni_record_id));
	CUDA_CHECK(cudaFreeHost(tbl_customer_record_h_));
	CUDA_CHECK(cudaFree(tbl_customer_record_d_));

	CUDA_CHECK(cudaFree(tbl_stock_record_h_->query_record));
	CUDA_CHECK(cudaFree(tbl_stock_record_h_->query_txn_id));
	CUDA_CHECK(cudaFree(tbl_stock_record_h_->query_record_out));
	CUDA_CHECK(cudaFree(tbl_stock_record_h_->query_txn_id_out));
	CUDA_CHECK(cudaFree(tbl_stock_record_h_->query_cnt));
	CUDA_CHECK(cudaFree(tbl_stock_record_h_->query_offset));
	CUDA_CHECK(cudaFree(tbl_stock_record_h_->query_mark));
	CUDA_CHECK(cudaFree(tbl_stock_record_h_->query_mark_offset));
	CUDA_CHECK(cudaFree(tbl_stock_record_h_->record_inside_offset));
	CUDA_CHECK(cudaFree(tbl_stock_record_h_->uni_record_id));
	CUDA_CHECK(cudaFreeHost(tbl_stock_record_h_));
	CUDA_CHECK(cudaFree(tbl_stock_record_d_));

	CUDA_CHECK(cudaFree(customer_query_cnt_temp_storage_));
	CUDA_CHECK(cudaFree(stock_exclusive_sum_temp_storage_));

	PrintGpuMemoryUsage();
}

void SUBStreamHandle::import(void *export_queries, TPCC_OP type) {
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

void SUBStreamHandle::print_stats() {
	std::cout << "  [SUBStreamHandle] copy time cost: " << copy_time_ / batch_cnt_ << " μs" << std::endl;
	std::cout << "  [SUBStreamHandle] exec time cost: " << exec_time_ / batch_cnt_ << " μs" << std::endl;
	std::cout << "  [SUBStreamHandle] avg commit cnt: " << total_commit_cnt_ / batch_cnt_ << std::endl;
	std::cout << "  [SUBStreamHandle] avg abort cnt : " << total_abort_cnt_ / batch_cnt_ << std::endl;
}

void SUBStreamHandle::run(void *gpu_db_handle) {
	auto start = std::chrono::high_resolution_clock::now();
	CUDA_CHECK(cudaStreamSynchronize(copy_stream_));
	if (config_.benchmark == TPCC) {
		auto tpcc_db = static_cast<TPCCGPUDatabase *>(gpu_db_handle);
		SUBStream_prepare_customer_kernel<<<(batch_size_ + 255) / 256,256,0,customer_stream_>>>(
			neworder_size_, payment_size_,
			neworder_query_d_, payment_query_d_, neworder_results_d_,
			payment_results_d_, txn_aux_d_, tbl_customer_record_d_,
			tpcc_db->get_customer_clast_index());
		SUBStream_prepare_stock_kernel<<<(neworder_size_ * 16 + 255) / 256,256,0,stock_stream_>>>(
			neworder_size_, payment_size_,
			neworder_query_d_, payment_query_d_, neworder_results_d_,
			payment_results_d_, txn_aux_d_, tbl_stock_record_d_,
			tpcc_db->get_item(), tpcc_db->get_customer_clast_index());

		// CUDA_CHECK(cudaStreamSynchronize(customer_stream_));
		// CUDA_CHECK(cudaStreamSynchronize(stock_stream_));
		prepare_kernel();

		SUBStream_execute_customer_kernel<<<(tbl_customer_size_ + 255) / 256,256,0,customer_stream_>>>(
			neworder_size_, payment_size_,
			neworder_query_d_, payment_query_d_, neworder_results_d_,
			payment_results_d_, txn_aux_d_, tbl_customer_record_d_, tpcc_db->get_customer());
		SUBStream_execute_stock_kernel<<<(tbl_stock_size_ + 255) / 256,256,0,stock_stream_>>>(
			neworder_size_, payment_size_,
			neworder_query_d_, payment_query_d_, neworder_results_d_,
			payment_results_d_, txn_aux_d_, tbl_stock_record_d_, tpcc_db->get_stock());

		tpcc_async_cpu_process(tpcc_db);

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

void SUBStreamHandle::get_results(uint32_t &commit_cnt, uint32_t &abort_cnt) {
	// std::cout << "[SUBStreamHandle] commit cnt:" << commit_cnt_ << ", abort cnt:" << abort_cnt_ << std::endl;
	commit_cnt = neworder_size_ + payment_size_;
	abort_cnt = 0;
	total_commit_cnt_ += commit_cnt;
	total_abort_cnt_ += abort_cnt;
}

void SUBStreamHandle::clear_auxiliary_struct() {
	CUDA_CHECK(cudaMemsetAsync(neworder_query_d_,0,
		neworder_size_*sizeof(TPCC_Neworder_query),copy_stream_));
	CUDA_CHECK(cudaMemsetAsync(payment_query_d_,0,
		payment_size_*sizeof(TPCC_Payment_query),copy_stream_));
	CUDA_CHECK(cudaMemsetAsync(neworder_results_d_,0,
		neworder_size_*sizeof(SUBStream_neworder_result),copy_stream_));
	CUDA_CHECK(cudaMemsetAsync(payment_results_d_,0,
		payment_size_*sizeof(SUBStream_payment_result),copy_stream_));

	// CUDA_CHECK(cudaMemsetAsync(txn_aux_h_->order_id,0,
	// 	tbl_district_size_*sizeof(uint32_t),copy_stream_));
	// CUDA_CHECK(cudaMemsetAsync(txn_aux_h_->neworder_id,0,
	// 	tbl_district_size_*sizeof(uint32_t),copy_stream_));
	// CUDA_CHECK(cudaMemsetAsync(txn_aux_h_->history_id,0,
	// 	tbl_district_size_*sizeof(uint32_t),copy_stream_));
	// CUDA_CHECK(cudaMemsetAsync(txn_aux_h_->orderline_id,0,
	// 	tbl_district_size_*sizeof(uint32_t),copy_stream_));
	CUDA_CHECK(cudaMemsetAsync(txn_aux_h_->query_offset,0,
		batch_size_*sizeof(uint32_t),copy_stream_));
	// CUDA_CHECK(cudaMemsetAsync(&txn_aux_d_->commit_cnt,0,
	// 	sizeof(uint32_t),copy_stream_));
	// CUDA_CHECK(cudaMemsetAsync(&txn_aux_d_->abort_cnt,0,
	// 	sizeof(uint32_t),copy_stream_));

	CUDA_CHECK(cudaMemsetAsync(tbl_customer_record_h_->query_record,0xff,
		batch_size_*sizeof(uint32_t),copy_stream_));
	CUDA_CHECK(cudaMemsetAsync(tbl_customer_record_h_->query_txn_id,0xff,
		batch_size_*sizeof(uint32_t),copy_stream_));
	CUDA_CHECK(cudaMemsetAsync(tbl_customer_record_h_->query_cnt,0,
		tbl_customer_size_*sizeof(uint32_t),copy_stream_));
	CUDA_CHECK(cudaMemsetAsync(tbl_customer_record_h_->query_offset,0,
		tbl_customer_size_*sizeof(uint32_t),copy_stream_));
	CUDA_CHECK(cudaMemsetAsync(tbl_customer_record_h_->query_mark,0,
		tbl_customer_size_*sizeof(uint32_t),copy_stream_));
	CUDA_CHECK(cudaMemsetAsync(tbl_customer_record_h_->query_mark_offset,0,
		tbl_customer_size_*sizeof(uint32_t),copy_stream_));
	CUDA_CHECK(cudaMemsetAsync(tbl_customer_record_h_->record_inside_offset,0,
		tbl_customer_size_*sizeof(uint32_t),copy_stream_));
	CUDA_CHECK(cudaMemsetAsync(tbl_customer_record_h_->uni_record_id,0xff,
		tbl_customer_size_*sizeof(uint32_t),copy_stream_));
	CUDA_CHECK(cudaMemcpyAsync(tbl_customer_record_d_,tbl_customer_record_h_,
		sizeof(SUBStream_table_record),cudaMemcpyHostToDevice,copy_stream_));

	CUDA_CHECK(cudaMemsetAsync(tbl_stock_record_h_->query_record,0xff,
		neworder_size_*MAX_OL_CNT*sizeof(uint32_t),copy_stream_));
	CUDA_CHECK(cudaMemsetAsync(tbl_stock_record_h_->query_txn_id,0xff,
		neworder_size_*MAX_OL_CNT*sizeof(uint32_t),copy_stream_));
	CUDA_CHECK(cudaMemsetAsync(tbl_stock_record_h_->query_cnt,0,
		tbl_stock_size_*sizeof(uint32_t),copy_stream_));
	CUDA_CHECK(cudaMemsetAsync(tbl_stock_record_h_->query_offset,0,
		tbl_stock_size_*sizeof(uint32_t),copy_stream_));
	CUDA_CHECK(cudaMemsetAsync(tbl_stock_record_h_->query_mark,0,
		tbl_stock_size_*sizeof(uint32_t),copy_stream_));
	CUDA_CHECK(cudaMemsetAsync(tbl_stock_record_h_->query_mark_offset,0,
		tbl_stock_size_*sizeof(uint32_t),copy_stream_));
	CUDA_CHECK(cudaMemsetAsync(tbl_stock_record_h_->record_inside_offset,0,
		tbl_stock_size_*sizeof(uint32_t),copy_stream_));
	CUDA_CHECK(cudaMemsetAsync(tbl_stock_record_h_->uni_record_id,0xff,
		tbl_stock_size_*sizeof(uint32_t),copy_stream_));
	CUDA_CHECK(cudaMemcpyAsync(tbl_stock_record_d_,tbl_stock_record_h_,
		sizeof(SUBStream_table_record),cudaMemcpyHostToDevice,copy_stream_));
}

void SUBStreamHandle::prepare_kernel() {
	cub::DeviceScan::ExclusiveSum(
		customer_query_cnt_temp_storage_, customer_query_cnt_temp_storage_bytes_,
		tbl_customer_record_h_->query_cnt, tbl_customer_record_h_->query_offset,
		tbl_customer_size_, customer_stream_);
	cub::DeviceScan::ExclusiveSum(
		stock_exclusive_sum_temp_storage_, stock_exclusive_sum_temp_storage_bytes_,
		tbl_stock_record_h_->query_cnt, tbl_stock_record_h_->query_offset,
		tbl_stock_size_, stock_stream_);
	cub::DeviceScan::ExclusiveSum(
		customer_query_cnt_temp_storage_, customer_query_cnt_temp_storage_bytes_,
		tbl_customer_record_h_->query_mark, tbl_customer_record_h_->query_mark_offset,
		tbl_customer_size_, customer_stream_);
	cub::DeviceScan::ExclusiveSum(
		stock_exclusive_sum_temp_storage_, stock_exclusive_sum_temp_storage_bytes_,
		tbl_stock_record_h_->query_mark, tbl_stock_record_h_->query_mark_offset,
		tbl_stock_size_, stock_stream_);

	// CUDA_CHECK(cudaStreamSynchronize(customer_stream_));
	// CUDA_CHECK(cudaStreamSynchronize(stock_stream_));

	SUBStream_compact_value_kernel<<<(batch_size_ + 255) / 256,256,0,customer_stream_>>>(
		tbl_customer_record_h_->query_record, tbl_customer_record_h_->query_txn_id,
		tbl_customer_record_h_->query_offset, tbl_customer_record_h_->query_mark_offset,
		tbl_customer_record_h_->record_inside_offset, tbl_customer_record_h_->query_mark,
		tbl_customer_size_, tbl_customer_record_h_->uni_record_id,
		tbl_customer_record_h_->query_record_out, tbl_customer_record_h_->query_txn_id_out,
		&tbl_customer_record_d_->cur_offset);
	SUBStream_compact_value_kernel<<<(neworder_size_ * MAX_OL_CNT + 255) / 256,256,0,stock_stream_>>>(
		tbl_stock_record_h_->query_record, tbl_stock_record_h_->query_txn_id,
		tbl_stock_record_h_->query_offset, tbl_stock_record_h_->query_mark_offset,
		tbl_stock_record_h_->record_inside_offset, tbl_stock_record_h_->query_mark,
		tbl_stock_size_, tbl_stock_record_h_->uni_record_id,
		tbl_stock_record_h_->query_record_out, tbl_stock_record_h_->query_txn_id_out,
		&tbl_stock_record_d_->cur_offset);
	// CUDA_CHECK(cudaStreamSynchronize(customer_stream_));
	// CUDA_CHECK(cudaStreamSynchronize(stock_stream_));

	CUDA_CHECK(cudaMemcpyAsync(&tbl_customer_record_d_->num_uni_records,
		&tbl_customer_record_h_->query_mark_offset[tbl_customer_size_-1],
		sizeof(int),cudaMemcpyDeviceToDevice,customer_stream_));
	CUDA_CHECK(cudaMemcpyAsync(&tbl_stock_record_d_->num_uni_records,
		&tbl_stock_record_h_->query_mark_offset[tbl_stock_size_-1],
		sizeof(int),cudaMemcpyDeviceToDevice,stock_stream_));
	// CUDA_CHECK(cudaStreamSynchronize(customer_stream_));
	// CUDA_CHECK(cudaStreamSynchronize(stock_stream_));
}

void SUBStreamHandle::tpcc_async_cpu_process(TPCCGPUDatabase *tpcc_db) {
	auto i = 0, j = 0;
	auto tbl_warehouse = tpcc_db->get_warehouse_cpu();
	auto tbl_district = tpcc_db->get_district_cpu();
	for (; i < neworder_size_ && j < payment_size_;) {
		auto neworder = neworder_query_h_[i];
		auto payment = payment_query_h_[j];
		if (neworder.txn_id < payment.txn_id) {
			auto w_id = neworder.no_w_id - 1;
			auto d_id = neworder.no_d_id - 1;
			volatile auto w_tax = tbl_warehouse[w_id].W_TAX;
			volatile auto d_tax = tbl_district[w_id * DIST_PER_WH + d_id].D_TAX;
			++i;
		} else {
			auto w_id = payment.p_w_id - 1;
			auto d_id = payment.p_d_id - 1;
			auto h_amount = payment.p_h_amount;
			tbl_warehouse[w_id].W_YTD += h_amount;
			tbl_district[w_id * DIST_PER_WH + d_id].D_YTD += h_amount;
			++j;
		}
	}
	for (; i < neworder_size_; ++i) {
		auto neworder = neworder_query_h_[i];
		auto w_id = neworder.no_w_id - 1;
		auto d_id = neworder.no_d_id - 1;
		volatile auto w_tax = tbl_warehouse[w_id].W_TAX;
		volatile auto d_tax = tbl_district[w_id * DIST_PER_WH + d_id].D_TAX;
	}
	for (; j < payment_size_; ++j) {
		auto payment = payment_query_h_[j];
		auto w_id = payment.p_w_id - 1;
		auto d_id = payment.p_d_id - 1;
		auto h_amount = payment.p_h_amount;
		tbl_warehouse[w_id].W_YTD += h_amount;
		tbl_district[w_id * DIST_PER_WH + d_id].D_YTD += h_amount;
	}
}

__global__ void SUBStream_prepare_customer_kernel(
	int neworder_cnt, int payment_cnt,
	TPCC_Neworder_query *neworder_query,
	TPCC_Payment_query *payment_query,
	SUBStream_neworder_result *neworder_result,
	SUBStream_payment_result *payment_result,
	SUBStream_Txn_Aux *txn_aux,
	SUBStream_table_record *tbl_customer_record,
	const CUSTOMER_clast_index *customer_clast_index) {
	auto thID = threadIdx.x + blockIdx.x * blockDim.x;
	if (thID < neworder_cnt + payment_cnt) {
		cooperative_groups::coalesced_group active = cooperative_groups::coalesced_threads();

		uint32_t idx = 0;
		if (active.thread_rank() == 0) {
			// 整个 active group 申请 n 个位置
			idx = atomicAdd(&tbl_customer_record->cur_offset, active.num_threads());
		}
		idx = active.shfl(idx, 0) + active.thread_rank();
		if (thID < neworder_cnt) {
			// NewOrder Logic
			int n_offset = thID;
			auto w_id = __ldg(&neworder_query[n_offset].no_w_id) - 1;
			auto d_id = __ldg(&neworder_query[n_offset].no_d_id) - 1;
			auto c_id = __ldg(&neworder_query[n_offset].no_c_id) - 1;
			auto txn_id = __ldg(&neworder_query[n_offset].txn_id);
			auto record_offset = (w_id * DIST_PER_WH + d_id) * CUST_PER_DIST + c_id;
			tbl_customer_record->query_record[idx] = record_offset;
			tbl_customer_record->query_txn_id[idx] = txn_id;
			txn_aux->query_offset[txn_id] = n_offset << 1 + 0;
			neworder_result[n_offset].c_discount = c_id;
			atomicAdd(&tbl_customer_record->query_cnt[record_offset], 1);
			atomicOr(&tbl_customer_record->query_mark[record_offset], 1);
		} else {
			// Payment Logic
			int p_offset = thID - neworder_cnt;
			auto w_id = __ldg(&payment_query[p_offset].p_w_id) - 1;
			auto d_id = __ldg(&payment_query[p_offset].p_d_id) - 1;
			uint32_t c_id = 0;
			if (payment_query[p_offset].p_by_last_name) {
				c_id = tpcc_payment_customer_find_id(p_offset, payment_query,
				                                     customer_clast_index) - 1;
			} else {
				c_id = __ldg(&payment_query[p_offset].p_c_id) - 1;
			}
			auto txn_id = __ldg(&payment_query[p_offset].txn_id);
			payment_result[p_offset].c_id = c_id;
			auto record_offset = (w_id * DIST_PER_WH + d_id) * CUST_PER_DIST + c_id;
			tbl_customer_record->query_record[idx] = record_offset;
			tbl_customer_record->query_txn_id[idx] = txn_id; //__ldg(&payment_query[p_offset].txn_id);
			txn_aux->query_offset[txn_id] = p_offset << 1 + 1;
			atomicAdd(&tbl_customer_record->query_cnt[record_offset], 1);
			atomicOr(&tbl_customer_record->query_mark[record_offset], 1);
		}
	}
}

__global__ void SUBStream_prepare_stock_kernel(
	int neworder_cnt, int payment_cnt,
	TPCC_Neworder_query *neworder_query,
	TPCC_Payment_query *payment_query,
	SUBStream_neworder_result *neworder_result,
	SUBStream_payment_result *payment_result,
	SUBStream_Txn_Aux *txn_aux,
	SUBStream_table_record *tbl_stock_record,
	ITEM_Table *item_table,
	const CUSTOMER_clast_index *customer_clast_index) {
	auto thID = threadIdx.x + blockIdx.x * blockDim.x;
	auto warpID = thID >> 5;
	auto warpCnt = (blockDim.x * gridDim.x) >> 5;
	auto laneID = thID & 31;
	for (auto i = warpID * 2; i < neworder_cnt; i += warpCnt * 2) {
		auto inside_idx = laneID >> 4;
		auto txn_index = i + inside_idx;
		auto inside_offset = laneID & 15;
		bool active = false;
		int s_w_id = 0, s_i_id = 0, txn_id = 0;
		if (txn_index < neworder_cnt) {
			// 这里直接拷贝整个结构体可能比较慢，建议只读需要的字段
			// 或者使用指针别名
			const auto cur_query_ptr = &neworder_query[txn_index];
			int ol_cnt = __ldg(&cur_query_ptr->no_ol_cnt);
			if (inside_offset < ol_cnt) {
				active = true;
				auto w_id = __ldg(&cur_query_ptr->no_w_id) - 1;
				s_w_id = __ldg(&cur_query_ptr->no_s_w_id[inside_offset]) - 1;
				s_i_id = __ldg(&cur_query_ptr->no_i_id[inside_offset]) - 1;
				txn_id = __ldg(&cur_query_ptr->txn_id);
				auto record_offset = s_w_id * MAX_ITEMS + s_i_id;
				auto cur_price = __ldg(&item_table[s_i_id].I_PRICE);
				auto cur_qty = __ldg(&cur_query_ptr->no_qty[inside_offset]);
				neworder_result[txn_index].i_price[inside_offset] = cur_price;
				neworder_result[txn_index].s_ytd[inside_offset] = cur_price * cur_qty;
				neworder_result[txn_index].s_offset[inside_offset] = record_offset;
				neworder_result[txn_index].s_quantity[inside_offset] = cur_qty;
				neworder_result[txn_index].s_remote_cnt[inside_offset] = w_id == s_w_id ? 0 : 1;
			}
		}
		__syncwarp();
		if (active) {
			cooperative_groups::coalesced_group ag = cooperative_groups::coalesced_threads();
			int base_offset = 0;
			if (ag.thread_rank() == 0) {
				base_offset = atomicAdd(&tbl_stock_record->cur_offset, ag.num_threads());
			}
			base_offset = ag.shfl(base_offset, 0);
			int final_idx = base_offset + ag.thread_rank();
			auto record_offset = s_w_id * MAX_ITEMS + s_i_id;
			tbl_stock_record->query_record[final_idx] = record_offset;
			tbl_stock_record->query_txn_id[final_idx] = (txn_id << 4) + inside_offset;
			atomicAdd(&tbl_stock_record->query_cnt[record_offset], 1);
			atomicOr(&tbl_stock_record->query_mark[record_offset], 1);
		}
	}
}


__global__ void SUBStream_compact_value_kernel(
	const uint32_t *keys,
	const uint32_t *values,
	const uint32_t *offsets,
	const uint32_t *uni_record_offsets,
	uint32_t *record_inside_offsets,
	uint32_t *marks,
	uint32_t num_records,
	uint32_t *uni_record_id_out,
	uint32_t *keys_out,
	uint32_t *values_out,
	const uint32_t *d_real_count) {
	auto thID = threadIdx.x + blockIdx.x * blockDim.x;
	if (d_real_count && thID >= *d_real_count) return;
	auto key = keys[thID];
	auto value = values[thID];
	if (key >= num_records) return;
	auto mark = marks[key];
	if (mark == 0) return;
	auto inside_offset = atomicAdd(&record_inside_offsets[key], 1);
	auto outside_offset = offsets[key];
	keys_out[inside_offset + outside_offset] = key;
	values_out[inside_offset + outside_offset] = value;
	if (inside_offset == 0) {
		auto uni_record_offset = uni_record_offsets[key];
		uni_record_id_out[uni_record_offset] = key;
	}
}

__global__ void SUBStream_execute_customer_kernel(int neworder_cnt, int payment_cnt,
                                            TPCC_Neworder_query *neworder_query,
                                            TPCC_Payment_query *payment_query,
                                            SUBStream_neworder_result *neworder_result,
                                            SUBStream_payment_result *payment_result,
                                            SUBStream_Txn_Aux *txn_aux,
                                            SUBStream_table_record *customer_record,
                                            CUSTOMER_Table *customer_table) {
	auto thID = blockIdx.x * blockDim.x + threadIdx.x;
	auto warpGlobalID = thID >> 5;
	auto warpBlockID = threadIdx.x >> 5;
	auto laneID = threadIdx.x & 31;
	auto table_offset = (warpGlobalID << 5) + laneID;

	if (warpGlobalID << 5 < customer_record->num_uni_records) {
		int offset = 0;
		int query_cnt = 0;
		if (table_offset < customer_record->num_uni_records) {
			offset = customer_record->uni_record_id[table_offset];
			query_cnt = customer_record->query_cnt[table_offset];
			// printf("task:%d,offset:%d,cnt:%d\n", table_offset, offset, query_cnt);
			if (offset < 0) return;
			if (query_cnt == 1) {
				auto c_balance = customer_table[offset].C_BALANCE;
				auto c_ytd_payment = customer_table[offset].C_YTD_PAYMENT;
				auto c_payment_cnt = customer_table[offset].C_PAYMENT_CNT;
				auto txn_start_offset = customer_record->query_offset[table_offset];

				auto txn_id = customer_record->query_txn_id[txn_start_offset];
				auto query_type = txn_aux->query_offset[txn_id] & 1;
				auto query_id = txn_aux->query_offset[txn_id] >> 1;
				auto h_amount = query_type == 1 ? payment_query[query_id].p_h_amount : 0.0;
				auto p_cnt = query_type == 1 ? 1 : 0;
				c_balance -= h_amount;
				c_ytd_payment += h_amount;
				c_payment_cnt += p_cnt;
				if (query_type == 1) {
					payment_result[query_id].c_balance = c_balance;
					payment_result[query_id].c_ytd_payment = c_ytd_payment;
				}
				customer_table[offset].C_BALANCE = c_balance;
				customer_table[offset].C_YTD_PAYMENT = c_ytd_payment;
				customer_table[offset].C_PAYMENT_CNT = c_payment_cnt;
			}
		}
		cooperative_groups::thread_block_tile<32> warp =
				cooperative_groups::tiled_partition<32>(cooperative_groups::this_thread_block());
		auto res = warp.ballot(query_cnt > 1);
		using WarpMergeSortT = cub::WarpMergeSort<uint32_t, 1, 32>;
		__shared__ typename WarpMergeSortT::TempStorage temp_storage[8];
		while (res > 0) {
			auto task_rank = __ffs(res) - 1;
			auto cur_cnt = warp.shfl(query_cnt, task_rank);
			auto cur_offset = warp.shfl(offset, task_rank);
			auto txn_start_offset = customer_record->query_offset[warpGlobalID + task_rank];
			uint32_t my_txnid[1];
			my_txnid[0] = laneID >= cur_cnt ? UINT_MAX : customer_record->query_txn_id[txn_start_offset + laneID];

			WarpMergeSortT(temp_storage[warpBlockID]).Sort(my_txnid, CustomLessSUBStream());
			warp.sync();
			auto c_balance = customer_table[cur_offset].C_BALANCE;
			auto c_ytd_payment = customer_table[cur_offset].C_YTD_PAYMENT;
			auto c_payment_cnt = customer_table[cur_offset].C_PAYMENT_CNT;
			if (laneID < cur_cnt) {
				cooperative_groups::coalesced_group active = cooperative_groups::coalesced_threads();
				auto txn_id = my_txnid[0]; //customer_record->query_txn_id[txn_start_offset];
				auto query_type = txn_aux->query_offset[txn_id] & 1;
				auto query_id = txn_aux->query_offset[txn_id] >> 1;
				auto h_amount = query_type == 1 ? payment_query[query_id].p_h_amount : 0.0;
				auto subasync_h_amount = query_type == 1 ? -payment_query[query_id].p_h_amount : 0.0;
				auto p_cnt = query_type == 1 ? 1 : 0;
				auto cur_h_amount = cooperative_groups::exclusive_scan(active, h_amount,
				                                                       cooperative_groups::plus<double>());
				auto cur_subasync_h_amount = cooperative_groups::exclusive_scan(active, subasync_h_amount,
					cooperative_groups::plus<double>());
				auto cur_p_cnt = cooperative_groups::exclusive_scan(active, p_cnt,
				                                                    cooperative_groups::plus<int>());
				c_balance += cur_subasync_h_amount + subasync_h_amount;
				c_ytd_payment += cur_h_amount + h_amount;
				c_payment_cnt += cur_p_cnt + p_cnt;
				if (query_type == 1) {
					payment_result[query_id].c_balance = c_balance;
					payment_result[query_id].c_ytd_payment = c_ytd_payment;
				}
				if (active.thread_rank() == active.num_threads() - 1) {
					customer_table[cur_offset].C_BALANCE = c_balance;
					customer_table[cur_offset].C_YTD_PAYMENT = c_ytd_payment;
					customer_table[cur_offset].C_PAYMENT_CNT = c_payment_cnt;
				}
			}
			warp.sync();
			res &= ~(1u << task_rank);
		}
	}
}

__global__ void SUBStream_execute_stock_kernel(int neworder_cnt, int payment_cnt,
                                         TPCC_Neworder_query *neworder_query,
                                         TPCC_Payment_query *payment_query,
                                         SUBStream_neworder_result *neworder_result,
                                         SUBStream_payment_result *payment_result,
                                         SUBStream_Txn_Aux *txn_aux,
                                         SUBStream_table_record *stock_record,
                                         STOCK_Table *stock_table) {
	auto thID = blockIdx.x * blockDim.x + threadIdx.x;
	auto warpGlobalID = thID >> 5;
	auto warpBlockID = threadIdx.x >> 5;
	auto laneID = threadIdx.x & 31;
	auto table_offset = (warpGlobalID << 5) + laneID;
	int offset = 0;
	int query_cnt = 0;

	if (warpGlobalID << 5 < stock_record->num_uni_records) {
		if (table_offset < stock_record->num_uni_records) {
			offset = stock_record->uni_record_id[table_offset];
			query_cnt = stock_record->query_cnt[table_offset];
			if (offset < 0) return;
			// printf("task:%d,offset:%d,cnt:%d\n", table_offset, offset, query_cnt);
			if (query_cnt == 1) {
				auto s_quantity = stock_table[offset].S_QUANTITY;
				auto s_ytd = stock_table[offset].S_YTD;
				auto s_order_cnt = stock_table[offset].S_ORDER_CNT;
				auto s_remote_cnt = stock_table[offset].S_REMOTE_CNT;
				auto txn_start_offset = stock_record->query_offset[table_offset];

				auto query_info_offset = stock_record->query_txn_id[txn_start_offset];
				auto inside_offset = query_info_offset & 0xf;
				auto query_id = query_info_offset >> 4;

				s_quantity -= neworder_result[query_id].s_quantity[inside_offset];
				s_ytd += neworder_result[query_id].s_ytd[inside_offset];
				s_order_cnt += 1;
				s_remote_cnt += neworder_result[query_id].s_remote_cnt[inside_offset];

				stock_table[offset].S_QUANTITY = s_quantity;
				stock_table[offset].S_YTD = s_ytd;
				stock_table[offset].S_ORDER_CNT = s_order_cnt;
				stock_table[offset].S_REMOTE_CNT = s_remote_cnt;
			}
		}
		cooperative_groups::thread_block_tile<32> warp =
				cooperative_groups::tiled_partition<32>(cooperative_groups::this_thread_block());
		auto res = warp.ballot(query_cnt > 1);
		using WarpMergeSortT = cub::WarpMergeSort<uint32_t, 1, 32>;
		__shared__ typename WarpMergeSortT::TempStorage temp_storage[8];
		while (res > 0) {
			auto task_rank = __ffs(res) - 1;
			auto cur_cnt = warp.shfl(query_cnt, task_rank);
			auto cur_offset = warp.shfl(offset, task_rank);
			auto txn_start_offset = stock_record->query_offset[warpGlobalID + task_rank];
			uint32_t my_txnid[1];
			my_txnid[0] = laneID >= cur_cnt ? UINT_MAX : stock_record->query_txn_id[txn_start_offset + laneID];

			WarpMergeSortT(temp_storage[warpBlockID]).Sort(my_txnid, CustomLessSUBStream());
			warp.sync();
			auto s_quantity = stock_table[cur_offset].S_QUANTITY;
			auto s_ytd = stock_table[cur_offset].S_YTD;
			auto s_order_cnt = stock_table[cur_offset].S_ORDER_CNT;
			auto s_remote_cnt = stock_table[cur_offset].S_REMOTE_CNT;
			if (laneID < cur_cnt) {
				cooperative_groups::coalesced_group active = cooperative_groups::coalesced_threads();
				auto query_info_offset = my_txnid[0]; // stock_record->query_txn_id[txn_start_offset];
				auto inside_offset = query_info_offset & 0xf;
				auto query_id = query_info_offset >> 4;
				auto cur_s_quantity = 0;
				auto cur_s_ytd = 0;
				auto cur_s_order_cnt = 0;
				auto cur_s_remote_cnt = 0;

				cur_s_quantity = neworder_result[query_id].s_quantity[inside_offset];
				cur_s_ytd = neworder_result[query_id].s_ytd[inside_offset];
				cur_s_order_cnt = 1;
				cur_s_remote_cnt = neworder_result[query_id].s_remote_cnt[inside_offset];

				active.sync();
				auto sum_s_quantity = cooperative_groups::exclusive_scan(active, cur_s_quantity,
				                                                         cooperative_groups::plus<int>());
				auto sum_s_ytd = cooperative_groups::exclusive_scan(active, cur_s_ytd,
				                                                    cooperative_groups::plus<int>());
				auto sum_s_order_cnt = cooperative_groups::exclusive_scan(active, cur_s_order_cnt,
				                                                          cooperative_groups::plus<int>());
				auto sum_s_remote_cnt = cooperative_groups::exclusive_scan(active, cur_s_remote_cnt,
				                                                           cooperative_groups::plus<int>());
				s_quantity += sum_s_quantity + cur_s_quantity;
				s_ytd += sum_s_ytd + cur_s_ytd;
				s_order_cnt += sum_s_order_cnt + cur_s_order_cnt;
				s_remote_cnt += sum_s_remote_cnt + cur_s_remote_cnt;
				if (active.thread_rank() == active.num_threads() - 1) {
					stock_table[cur_offset].S_QUANTITY = s_quantity;
					stock_table[cur_offset].S_YTD = s_ytd;
					stock_table[cur_offset].S_ORDER_CNT = s_order_cnt;
					stock_table[cur_offset].S_REMOTE_CNT = s_remote_cnt;
				}
			}
			warp.sync();
			res &= ~(1u << task_rank);
		}
	}
}

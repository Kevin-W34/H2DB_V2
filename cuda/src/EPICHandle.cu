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
	  tbl_item_size_(MAX_ITEMS),
	  tbl_ycsb_size_(config.scale_factor * YCSB_SF_UNIT_SIZE) {
	CUDA_CHECK(cudaStreamCreate(&copy_stream_));
	CUDA_CHECK(cudaStreamCreate(&exec_stream_));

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

	if (config_.benchmark == TPCC) {
		CUDA_CHECK(cudaMalloc(&neworder_query_d_, neworder_size_ * sizeof(TPCC_Neworder_query)));
		CUDA_CHECK(cudaMalloc(&payment_query_d_, payment_size_ * sizeof(TPCC_Payment_query)));
		CUDA_CHECK(cudaMalloc(&neworder_results_d_, neworder_size_ * sizeof(EPIC_neworder_result)));
		CUDA_CHECK(cudaMalloc(&payment_results_d_, payment_size_ * sizeof(EPIC_payment_result)));

		neworder_results_h_ = new EPIC_neworder_result[neworder_size_];
		payment_results_h_ = new EPIC_payment_result[payment_size_];

		CUDA_CHECK(cudaStreamCreate(&n_w_stream_));
		CUDA_CHECK(cudaStreamCreate(&n_d_stream_));
		CUDA_CHECK(cudaStreamCreate(&n_c_stream_));
		CUDA_CHECK(cudaStreamCreate(&n_s_stream_));
		CUDA_CHECK(cudaStreamCreate(&p_w_stream_));
		CUDA_CHECK(cudaStreamCreate(&p_d_stream_));
		CUDA_CHECK(cudaStreamCreate(&p_c_stream_));

		CUDA_CHECK(cudaStreamCreate(&warehouse_stream_));
		CUDA_CHECK(cudaStreamCreate(&district_stream_));
		CUDA_CHECK(cudaStreamCreate(&customer_stream_));
		CUDA_CHECK(cudaStreamCreate(&stock_stream_));

		CUDA_CHECK(cudaMalloc(&warehouse_flag_d_,batch_size_ * sizeof(uint32_t)));
		CUDA_CHECK(cudaMalloc(&warehouse_writes_before_d_,batch_size_ * sizeof(uint32_t)));
		CUDA_CHECK(cudaMalloc(&warehouse_writes_glb_offset_d_,batch_size_ * sizeof(uint32_t)));
		CUDA_CHECK(cudaMalloc(&warehouse_keys_d_,batch_size_ * sizeof(uint32_t)));
		CUDA_CHECK(cudaMalloc(&warehouse_keys_d_sorted_,batch_size_ * sizeof(uint32_t)));
		CUDA_CHECK(cudaMalloc(&warehouse_versions_d_,batch_size_ * sizeof(EPIC_warehouse_version)));
		CUDA_CHECK(cudaMalloc(&warehouse_versions_d_sorted_,batch_size_ * sizeof(EPIC_warehouse_version)));
		CUDA_CHECK(cudaMalloc(&warehouse_scratchpad_d_,batch_size_ * sizeof(EPIC_warehouse_scratchpad)));
		CUDA_CHECK(cudaMalloc(&warehouse_access_plan_d_,batch_size_ * sizeof(EPIC_Access_Plan)));

		CUDA_CHECK(cudaMalloc(&district_flag_d_,batch_size_ * sizeof(uint32_t)));
		CUDA_CHECK(cudaMalloc(&district_writes_before_d_,batch_size_ * sizeof(uint32_t)));
		CUDA_CHECK(cudaMalloc(&district_writes_glb_offset_d_,batch_size_ * sizeof(uint32_t)));
		CUDA_CHECK(cudaMalloc(&district_keys_d_,batch_size_ * sizeof(uint32_t)));
		CUDA_CHECK(cudaMalloc(&district_keys_d_sorted_,batch_size_ * sizeof(uint32_t)));
		CUDA_CHECK(cudaMalloc(&district_versions_d_,batch_size_ * sizeof(EPIC_district_version)));
		CUDA_CHECK(cudaMalloc(&district_versions_d_sorted_,batch_size_ * sizeof(EPIC_district_version)));
		CUDA_CHECK(cudaMalloc(&district_scratchpad_d_,batch_size_ * sizeof(EPIC_district_scratchpad)));
		CUDA_CHECK(cudaMalloc(&district_access_plan_d_,batch_size_ * sizeof(EPIC_Access_Plan)));

		CUDA_CHECK(cudaMalloc(&customer_flag_d_,batch_size_ * sizeof(uint32_t)));
		CUDA_CHECK(cudaMalloc(&customer_writes_before_d_,batch_size_ * sizeof(uint32_t)));
		CUDA_CHECK(cudaMalloc(&customer_writes_glb_offset_d_,batch_size_ * sizeof(uint32_t)));
		CUDA_CHECK(cudaMalloc(&customer_keys_d_,batch_size_ * sizeof(uint32_t)));
		CUDA_CHECK(cudaMalloc(&customer_keys_d_sorted_,batch_size_ * sizeof(uint32_t)));
		CUDA_CHECK(cudaMalloc(&customer_versions_d_,batch_size_ * sizeof(EPIC_customer_version)));
		CUDA_CHECK(cudaMalloc(&customer_versions_d_sorted_,batch_size_ * sizeof(EPIC_customer_version)));
		CUDA_CHECK(cudaMalloc(&customer_scratchpad_d_,batch_size_ * sizeof(EPIC_customer_scratchpad)));
		CUDA_CHECK(cudaMalloc(&customer_access_plan_d_,batch_size_*sizeof(EPIC_Access_Plan)));

		CUDA_CHECK(cudaMalloc(&stock_flag_d_,neworder_size_*16 * sizeof(uint32_t)));
		CUDA_CHECK(cudaMalloc(&stock_writes_before_d_,neworder_size_*16 * sizeof(uint32_t)));
		CUDA_CHECK(cudaMalloc(&stock_writes_glb_offset_d_,neworder_size_*16 * sizeof(uint32_t)));
		CUDA_CHECK(cudaMalloc(&stock_keys_d_,neworder_size_*16 * sizeof(uint32_t)));
		CUDA_CHECK(cudaMalloc(&stock_keys_d_sorted_,neworder_size_*16 * sizeof(uint32_t)));
		CUDA_CHECK(cudaMalloc(&stock_versions_d_,neworder_size_*16 * sizeof(EPIC_stock_version)));
		CUDA_CHECK(cudaMalloc(&stock_versions_d_sorted_,neworder_size_*16 * sizeof(EPIC_stock_version)));
		CUDA_CHECK(cudaMalloc(&stock_scratchpad_d_,neworder_size_*16 * sizeof(EPIC_stock_scratchpad)));
		CUDA_CHECK(cudaMalloc(&stock_access_plan_d_,neworder_size_*16 * sizeof(EPIC_Access_Plan)));


		cub::DeviceRadixSort::SortPairs(
			warehouse_sort_temp_storage_, warehouse_sort_temp_storage_bytes_,
			warehouse_keys_d_, warehouse_keys_d_sorted_,
			warehouse_versions_d_, warehouse_versions_d_sorted_,
			batch_size_, 0, sizeof(uint32_t) * 8, warehouse_stream_);
		CUDA_CHECK(cudaMalloc(&warehouse_sort_temp_storage_,warehouse_sort_temp_storage_bytes_));
		cub::DeviceRadixSort::SortPairs(
			district_sort_temp_storage_, district_sort_temp_storage_bytes_,
			district_keys_d_, district_keys_d_sorted_,
			district_versions_d_, district_versions_d_sorted_,
			batch_size_, 0, sizeof(uint32_t) * 8, district_stream_);
		CUDA_CHECK(cudaMalloc(&district_sort_temp_storage_,district_sort_temp_storage_bytes_));
		cub::DeviceRadixSort::SortPairs(
			customer_sort_temp_storage_, customer_sort_temp_storage_bytes_,
			customer_keys_d_, customer_keys_d_sorted_,
			customer_versions_d_, customer_versions_d_sorted_,
			batch_size_, 0, sizeof(uint32_t) * 8, customer_stream_);
		CUDA_CHECK(cudaMalloc(&customer_sort_temp_storage_,customer_sort_temp_storage_bytes_));
		cub::DeviceRadixSort::SortPairs(
			stock_sort_temp_storage_, stock_sort_temp_storage_bytes_,
			stock_keys_d_, stock_keys_d_sorted_,
			stock_versions_d_, stock_versions_d_sorted_,
			neworder_size_ * 16, 0, sizeof(uint32_t) * 8, stock_stream_);
		CUDA_CHECK(cudaMalloc(&stock_sort_temp_storage_,stock_sort_temp_storage_bytes_));

		size_t bytes_1 = 0;
		size_t bytes_2 = 0;
		cub::DeviceScan::ExclusiveSumByKey(
			nullptr, bytes_1,
			warehouse_keys_d_, warehouse_flag_d_, warehouse_writes_before_d_,
			batch_size_, cub::Equality(), warehouse_stream_);
		cub::DeviceScan::ExclusiveSum(
			nullptr, bytes_2,
			warehouse_flag_d_, warehouse_writes_glb_offset_d_,
			batch_size_, warehouse_stream_);
		warehouse_scan_temp_storage_bytes_ = std::max(bytes_1, bytes_2);
		CUDA_CHECK(cudaMalloc(&warehouse_scan_temp_storage_,warehouse_scan_temp_storage_bytes_));

		bytes_1 = 0;
		bytes_2 = 0;
		cub::DeviceScan::ExclusiveSumByKey(
			nullptr, district_scan_temp_storage_bytes_,
			district_keys_d_, district_flag_d_, district_writes_before_d_,
			batch_size_, cub::Equality(), district_stream_);
		cub::DeviceScan::ExclusiveSum(
			nullptr, district_scan_temp_storage_bytes_,
			district_flag_d_, district_writes_glb_offset_d_,
			batch_size_, district_stream_);
		district_scan_temp_storage_bytes_ = std::max(bytes_1, bytes_2);
		CUDA_CHECK(cudaMalloc(&district_scan_temp_storage_,district_scan_temp_storage_bytes_));

		bytes_1 = 0;
		bytes_2 = 0;
		cub::DeviceScan::ExclusiveSumByKey(
			nullptr, customer_scan_temp_storage_bytes_,
			customer_keys_d_, customer_flag_d_, customer_writes_before_d_,
			batch_size_, cub::Equality(), customer_stream_);
		cub::DeviceScan::ExclusiveSum(
			nullptr, customer_scan_temp_storage_bytes_,
			customer_flag_d_, customer_writes_glb_offset_d_,
			batch_size_, customer_stream_);
		customer_scan_temp_storage_bytes_ = std::max(bytes_1, bytes_2);
		CUDA_CHECK(cudaMalloc(&customer_scan_temp_storage_,customer_scan_temp_storage_bytes_));

		bytes_1 = 0;
		bytes_2 = 0;
		cub::DeviceScan::ExclusiveSumByKey(
			nullptr, stock_scan_temp_storage_bytes_,
			stock_keys_d_, stock_flag_d_, stock_writes_before_d_,
			neworder_size_ * 16, cub::Equality(), stock_stream_);
		cub::DeviceScan::ExclusiveSum(
			nullptr, stock_scan_temp_storage_bytes_,
			stock_flag_d_, stock_writes_glb_offset_d_,
			neworder_size_ * 16, stock_stream_);
		stock_scan_temp_storage_bytes_ = std::max(bytes_1, bytes_2);
		CUDA_CHECK(cudaMalloc(&stock_scan_temp_storage_,stock_scan_temp_storage_bytes_));
	} else if (config_.benchmark == YCSB) {
		CUDA_CHECK(cudaMalloc(&ycsb_query_d_,batch_size_*sizeof(YCSB_query)));
		CUDA_CHECK(cudaMalloc(&ycsb_results_d_,batch_size_*sizeof(EPIC_ycsb_result)));

		ycsb_results_h_ = new EPIC_ycsb_result[batch_size_];

		CUDA_CHECK(cudaStreamCreate(&ycsb_stream_));

		CUDA_CHECK(cudaMalloc(&ycsb_flag_d_,batch_size_*YCSB_REQ_PER_TXN * sizeof(uint32_t)));
		CUDA_CHECK(cudaMalloc(&ycsb_writes_before_d_,batch_size_*YCSB_REQ_PER_TXN * sizeof(uint32_t)));
		CUDA_CHECK(cudaMalloc(&ycsb_writes_glb_offset_d_,batch_size_*YCSB_REQ_PER_TXN * sizeof(uint32_t)));
		CUDA_CHECK(cudaMalloc(&ycsb_keys_d_,batch_size_*YCSB_REQ_PER_TXN * sizeof(uint32_t)));
		CUDA_CHECK(cudaMalloc(&ycsb_keys_d_sorted_,batch_size_*YCSB_REQ_PER_TXN * sizeof(uint32_t)));
		CUDA_CHECK(cudaMalloc(&ycsb_versions_d_,batch_size_*YCSB_REQ_PER_TXN * sizeof(EPIC_ycsb_version)));
		CUDA_CHECK(cudaMalloc(&ycsb_versions_d_sorted_,batch_size_*YCSB_REQ_PER_TXN * sizeof(EPIC_ycsb_version)));
		CUDA_CHECK(cudaMalloc(&ycsb_scratchpad_d_,batch_size_*YCSB_REQ_PER_TXN * sizeof(EPIC_ycsb_scratchpad)));
		CUDA_CHECK(cudaMalloc(&ycsb_access_plan_d_,batch_size_*YCSB_REQ_PER_TXN * sizeof(EPIC_Access_Plan)));

		cub::DeviceRadixSort::SortPairs(
			ycsb_sort_temp_storage_, ycsb_sort_temp_storage_bytes_,
			ycsb_keys_d_, ycsb_keys_d_sorted_,
			ycsb_versions_d_, ycsb_versions_d_sorted_,
			batch_size_ * YCSB_REQ_PER_TXN, 0, sizeof(uint32_t) * 8, ycsb_stream_);
		CUDA_CHECK(cudaMalloc(&ycsb_sort_temp_storage_,ycsb_sort_temp_storage_bytes_));
		size_t bytes_1 = 0;
		size_t bytes_2 = 0;
		cub::DeviceScan::ExclusiveSumByKey(
			nullptr, bytes_1,
			ycsb_keys_d_, ycsb_flag_d_, ycsb_writes_before_d_,
			batch_size_ * YCSB_REQ_PER_TXN, cub::Equality(), ycsb_stream_);
		cub::DeviceScan::ExclusiveSum(
			nullptr, bytes_2,
			ycsb_keys_d_, ycsb_writes_glb_offset_d_,
			batch_size_ * YCSB_REQ_PER_TXN, ycsb_stream_);
		ycsb_scan_temp_storage_bytes_ = std::max(bytes_1, bytes_2);
		CUDA_CHECK(cudaMalloc(&ycsb_scan_temp_storage_,ycsb_scan_temp_storage_bytes_));
	} else {
	}

	clear_auxiliary_struct();

	PrintGpuMemoryUsage();
}

EPICHandle::~EPICHandle() {
	CUDA_CHECK(cudaStreamDestroy(copy_stream_));
	CUDA_CHECK(cudaStreamDestroy(exec_stream_));
	CUDA_CHECK(cudaFree(txn_aux_h_->order_id));
	CUDA_CHECK(cudaFree(txn_aux_h_->neworder_id));
	CUDA_CHECK(cudaFree(txn_aux_h_->history_id));
	CUDA_CHECK(cudaFree(txn_aux_h_->orderline_id));
	CUDA_CHECK(cudaFree(txn_aux_h_->query_offset));
	CUDA_CHECK(cudaFreeHost(txn_aux_h_));
	CUDA_CHECK(cudaFree(txn_aux_d_));
	if (config_.benchmark == TPCC) {
		CUDA_CHECK(cudaFree(neworder_query_d_));
		CUDA_CHECK(cudaFree(payment_query_d_));
		CUDA_CHECK(cudaFree(neworder_results_d_));
		CUDA_CHECK(cudaFree(payment_results_d_));

		delete[] neworder_results_h_;
		delete[] payment_results_h_;

		CUDA_CHECK(cudaStreamDestroy(n_w_stream_));
		CUDA_CHECK(cudaStreamDestroy(n_d_stream_));
		CUDA_CHECK(cudaStreamDestroy(n_c_stream_));
		CUDA_CHECK(cudaStreamDestroy(n_s_stream_));
		CUDA_CHECK(cudaStreamDestroy(p_w_stream_));
		CUDA_CHECK(cudaStreamDestroy(p_d_stream_));
		CUDA_CHECK(cudaStreamDestroy(p_c_stream_));

		CUDA_CHECK(cudaStreamDestroy(warehouse_stream_));
		CUDA_CHECK(cudaStreamDestroy(district_stream_));
		CUDA_CHECK(cudaStreamDestroy(customer_stream_));
		CUDA_CHECK(cudaStreamDestroy(stock_stream_));

		CUDA_CHECK(cudaFree(warehouse_flag_d_));
		CUDA_CHECK(cudaFree(warehouse_writes_before_d_));
		CUDA_CHECK(cudaFree(warehouse_writes_glb_offset_d_));
		CUDA_CHECK(cudaFree(warehouse_keys_d_));
		CUDA_CHECK(cudaFree(warehouse_keys_d_sorted_));
		CUDA_CHECK(cudaFree(warehouse_versions_d_));
		CUDA_CHECK(cudaFree(warehouse_versions_d_sorted_));
		CUDA_CHECK(cudaFree(warehouse_scratchpad_d_));
		CUDA_CHECK(cudaFree(warehouse_access_plan_d_));

		CUDA_CHECK(cudaFree(district_flag_d_));
		CUDA_CHECK(cudaFree(district_writes_before_d_));
		CUDA_CHECK(cudaFree(district_writes_glb_offset_d_));
		CUDA_CHECK(cudaFree(district_keys_d_));
		CUDA_CHECK(cudaFree(district_keys_d_sorted_));
		CUDA_CHECK(cudaFree(district_versions_d_));
		CUDA_CHECK(cudaFree(district_versions_d_sorted_));
		CUDA_CHECK(cudaFree(district_scratchpad_d_));
		CUDA_CHECK(cudaFree(district_access_plan_d_));

		CUDA_CHECK(cudaFree(customer_flag_d_));
		CUDA_CHECK(cudaFree(customer_writes_before_d_));
		CUDA_CHECK(cudaFree(customer_writes_glb_offset_d_));
		CUDA_CHECK(cudaFree(customer_keys_d_));
		CUDA_CHECK(cudaFree(customer_keys_d_sorted_));
		CUDA_CHECK(cudaFree(customer_versions_d_));
		CUDA_CHECK(cudaFree(customer_versions_d_sorted_));
		CUDA_CHECK(cudaFree(customer_scratchpad_d_));
		CUDA_CHECK(cudaFree(customer_access_plan_d_));

		CUDA_CHECK(cudaFree(stock_flag_d_));
		CUDA_CHECK(cudaFree(stock_writes_before_d_));
		CUDA_CHECK(cudaFree(stock_writes_glb_offset_d_));
		CUDA_CHECK(cudaFree(stock_keys_d_));
		CUDA_CHECK(cudaFree(stock_keys_d_sorted_));
		CUDA_CHECK(cudaFree(stock_versions_d_));
		CUDA_CHECK(cudaFree(stock_versions_d_sorted_));
		CUDA_CHECK(cudaFree(stock_scratchpad_d_));
		CUDA_CHECK(cudaFree(stock_access_plan_d_));

		CUDA_CHECK(cudaFree(warehouse_sort_temp_storage_));
		CUDA_CHECK(cudaFree(district_sort_temp_storage_));
		CUDA_CHECK(cudaFree(customer_sort_temp_storage_));
		CUDA_CHECK(cudaFree(stock_sort_temp_storage_));

		CUDA_CHECK(cudaFree(warehouse_scan_temp_storage_));
		CUDA_CHECK(cudaFree(district_scan_temp_storage_));
		CUDA_CHECK(cudaFree(customer_scan_temp_storage_));
		CUDA_CHECK(cudaFree(stock_scan_temp_storage_));
	} else if (config_.benchmark == YCSB) {
		CUDA_CHECK(cudaFree(ycsb_query_d_));
		delete[]ycsb_results_h_;
		CUDA_CHECK(cudaFree(ycsb_results_d_));

		CUDA_CHECK(cudaStreamDestroy(ycsb_stream_));

		CUDA_CHECK(cudaFree(ycsb_flag_d_));
		CUDA_CHECK(cudaFree(ycsb_writes_before_d_));
		CUDA_CHECK(cudaFree(ycsb_writes_glb_offset_d_));
		CUDA_CHECK(cudaFree(ycsb_keys_d_));
		CUDA_CHECK(cudaFree(ycsb_keys_d_sorted_));
		CUDA_CHECK(cudaFree(ycsb_versions_d_));
		CUDA_CHECK(cudaFree(ycsb_versions_d_sorted_));
		CUDA_CHECK(cudaFree(ycsb_scratchpad_d_));
		CUDA_CHECK(cudaFree(ycsb_access_plan_d_));

		CUDA_CHECK(cudaFree(ycsb_sort_temp_storage_));

		CUDA_CHECK(cudaFree(ycsb_scan_temp_storage_));
	} else {
	}

	PrintGpuMemoryUsage();
}

void EPICHandle::import_tpcc(void *export_queries, TPCC_OP type) {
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

void EPICHandle::import_ycsb(void *export_queries) {
	auto start = std::chrono::high_resolution_clock::now();

	ycsb_query_h_ = static_cast<YCSB_query *>(export_queries);
	CUDA_CHECK(cudaMemcpyAsync(ycsb_query_d_, export_queries,
		batch_size_ * sizeof(YCSB_query), cudaMemcpyHostToDevice,copy_stream_));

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

		if (neworder_size_ > 0) {
			mark_neworder_warehouse_kernel<<<(neworder_size_ + 255) / 256,256,0,n_w_stream_>>>(
				neworder_size_, payment_size_,
				neworder_query_d_, payment_query_d_,
				neworder_results_d_, payment_results_d_, txn_aux_d_,
				warehouse_keys_d_, warehouse_flag_d_, warehouse_versions_d_);
			mark_neworder_district_kernel<<<(neworder_size_ + 255) / 256,256,0,n_d_stream_>>>(
				neworder_size_, payment_size_,
				neworder_query_d_, payment_query_d_,
				neworder_results_d_, payment_results_d_, txn_aux_d_,
				district_keys_d_, district_flag_d_, district_versions_d_);
			mark_neworder_customer_kernel<<<(neworder_size_ + 255) / 256,256,0,n_c_stream_>>>(
				neworder_size_, payment_size_,
				neworder_query_d_, payment_query_d_,
				neworder_results_d_, payment_results_d_, txn_aux_d_,
				customer_keys_d_, customer_flag_d_, customer_versions_d_);
			mark_neworder_stock_kernel<<<(neworder_size_ * 16 + 255) / 256,256,0,n_s_stream_>>>(
				neworder_size_, payment_size_,
				neworder_query_d_, payment_query_d_,
				neworder_results_d_, payment_results_d_, txn_aux_d_,
				stock_keys_d_, stock_flag_d_, stock_versions_d_, tpcc_db->get_item());
		}
		if (payment_size_ > 0) {
			mark_payment_warehouse_kernel<<<(payment_size_ + 255) / 256,256,0,p_w_stream_>>>(
				neworder_size_, payment_size_,
				neworder_query_d_, payment_query_d_,
				neworder_results_d_, payment_results_d_, txn_aux_d_,
				warehouse_keys_d_, warehouse_flag_d_, warehouse_versions_d_);
			mark_payment_district_kernel<<<(payment_size_ + 255) / 256,256,0,p_d_stream_>>>(
				neworder_size_, payment_size_,
				neworder_query_d_, payment_query_d_,
				neworder_results_d_, payment_results_d_, txn_aux_d_,
				district_keys_d_, district_flag_d_, district_versions_d_);
			mark_payment_customer_kernel<<<(payment_size_ + 255) / 256,256,0,p_c_stream_>>>(
				neworder_size_, payment_size_,
				neworder_query_d_, payment_query_d_,
				neworder_results_d_, payment_results_d_, txn_aux_d_,
				customer_keys_d_, customer_flag_d_, customer_versions_d_,
				tpcc_db->get_customer_clast_index());
		}

		if (neworder_size_ > 0) {
			CUDA_CHECK(cudaStreamSynchronize(n_w_stream_));
			CUDA_CHECK(cudaStreamSynchronize(n_d_stream_));
			CUDA_CHECK(cudaStreamSynchronize(n_c_stream_));
			CUDA_CHECK(cudaStreamSynchronize(n_s_stream_));
		}
		if (payment_size_ > 0) {
			CUDA_CHECK(cudaStreamSynchronize(p_w_stream_));
			CUDA_CHECK(cudaStreamSynchronize(p_d_stream_));
			CUDA_CHECK(cudaStreamSynchronize(p_c_stream_));
		}

		prepare_tpcc_kernel();

		execute_warehouse_kernel<<<(batch_size_ + 255) / 256,256,0,warehouse_stream_>>>(
			neworder_size_, payment_size_,
			neworder_query_d_, payment_query_d_,
			neworder_results_d_, payment_results_d_,
			warehouse_versions_d_sorted_, warehouse_scratchpad_d_,
			warehouse_access_plan_d_, warehouse_keys_d_sorted_, tpcc_db->get_warehouse());
		execute_district_kernel<<<(batch_size_ + 255) / 256,256,0,district_stream_>>>(
			neworder_size_, payment_size_,
			neworder_query_d_, payment_query_d_,
			neworder_results_d_, payment_results_d_,
			district_versions_d_sorted_, district_scratchpad_d_,
			district_access_plan_d_, district_keys_d_sorted_, tpcc_db->get_district());
		execute_customer_kernel<<<(batch_size_ + 255) / 256,256,0,customer_stream_>>>(
			neworder_size_, payment_size_,
			neworder_query_d_, payment_query_d_,
			neworder_results_d_, payment_results_d_,
			customer_versions_d_sorted_, customer_scratchpad_d_,
			customer_access_plan_d_, customer_keys_d_sorted_, tpcc_db->get_customer());
		if (neworder_size_ > 0) {
			execute_stock_kernel<<<(neworder_size_ * 16 + 255) / 256,256,0,stock_stream_>>>(
				neworder_size_, payment_size_,
				neworder_query_d_, payment_query_d_,
				neworder_results_d_, payment_results_d_,
				stock_versions_d_sorted_, stock_scratchpad_d_,
				stock_access_plan_d_, stock_keys_d_sorted_, tpcc_db->get_stock());
		}


		CUDA_CHECK(cudaStreamSynchronize(warehouse_stream_));
		CUDA_CHECK(cudaStreamSynchronize(district_stream_));
		CUDA_CHECK(cudaStreamSynchronize(customer_stream_));
		if (neworder_size_ > 0) {
			CUDA_CHECK(cudaStreamSynchronize(stock_stream_));
		}
	} else if (config_.benchmark == YCSB) {
		auto ycsb_db = static_cast<YCSBGPUDatabase *>(gpu_db_handle);

		mark_ycsb_kernel<<<(batch_size_ * YCSB_REQ_PER_TXN + 255) / 256,256,0,ycsb_stream_>>>(
			batch_size_ * YCSB_REQ_PER_TXN,
			ycsb_query_d_,
			ycsb_results_d_, txn_aux_d_,
			ycsb_keys_d_, ycsb_flag_d_, ycsb_versions_d_);
		CUDA_CHECK(cudaStreamSynchronize(ycsb_stream_));

		prepare_ycsb_kernel();

		execute_ycsb_kernel<<<(batch_size_ * YCSB_REQ_PER_TXN + 255) / 256,256,0,ycsb_stream_>>>(
			batch_size_ * YCSB_REQ_PER_TXN,
			ycsb_query_d_,
			ycsb_results_d_,
			ycsb_versions_d_sorted_, ycsb_scratchpad_d_,
			ycsb_access_plan_d_, ycsb_keys_d_sorted_, ycsb_db->get_ycsb());

		CUDA_CHECK(cudaStreamSynchronize(ycsb_stream_));
	} else {
	}
	auto stop = std::chrono::high_resolution_clock::now();
	exec_time_ += std::chrono::duration_cast<std::chrono::microseconds>(stop - start).count();
	++batch_cnt_;
	clear_auxiliary_struct();
}

void EPICHandle::get_results(uint32_t &commit_cnt, uint32_t &abort_cnt) {
	if (config_.benchmark == TPCC) {
		commit_cnt = neworder_size_ + payment_size_;
		abort_cnt = 0;
		total_commit_cnt_ += commit_cnt;
		total_abort_cnt_ += abort_cnt;
	} else if (config_.benchmark == YCSB) {
		commit_cnt = batch_size_;
		abort_cnt = 0;
		total_commit_cnt_ += commit_cnt;
		total_abort_cnt_ += abort_cnt;
	} else {
	}
}

void EPICHandle::clear_auxiliary_struct() {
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
	if (config_.benchmark == TPCC) {
		CUDA_CHECK(cudaMemsetAsync(neworder_query_d_,0,
			neworder_size_*sizeof(TPCC_Neworder_query),copy_stream_));
		CUDA_CHECK(cudaMemsetAsync(payment_query_d_,0,
			payment_size_*sizeof(TPCC_Payment_query),copy_stream_));
		CUDA_CHECK(cudaMemsetAsync(neworder_results_d_,0,
			neworder_size_*sizeof(EPIC_neworder_result),copy_stream_));
		CUDA_CHECK(cudaMemsetAsync(payment_results_d_,0,
			payment_size_*sizeof(EPIC_payment_result),copy_stream_));

		CUDA_CHECK(cudaMemsetAsync(warehouse_flag_d_,0,
			batch_size_*sizeof(uint32_t),copy_stream_));
		CUDA_CHECK(cudaMemsetAsync(warehouse_keys_d_sorted_,0,
			batch_size_*sizeof(uint32_t),copy_stream_));
		CUDA_CHECK(cudaMemsetAsync(warehouse_writes_before_d_,0,
			batch_size_*sizeof(uint32_t),copy_stream_));
		CUDA_CHECK(cudaMemsetAsync(warehouse_writes_glb_offset_d_,0,
			batch_size_*sizeof(uint32_t),copy_stream_));
		CUDA_CHECK(cudaMemsetAsync(warehouse_versions_d_sorted_,0,
			batch_size_*sizeof(EPIC_warehouse_version),copy_stream_));
		CUDA_CHECK(cudaMemsetAsync(warehouse_scratchpad_d_,0,
			batch_size_*sizeof(EPIC_warehouse_scratchpad),copy_stream_));
		CUDA_CHECK(cudaMemsetAsync(warehouse_access_plan_d_,0,
			batch_size_*sizeof(EPIC_Access_Plan),copy_stream_));

		CUDA_CHECK(cudaMemsetAsync(district_flag_d_,0,
			batch_size_*sizeof(uint32_t),copy_stream_));
		CUDA_CHECK(cudaMemsetAsync(district_keys_d_sorted_,0,
			batch_size_*sizeof(uint32_t),copy_stream_));
		CUDA_CHECK(cudaMemsetAsync(district_writes_before_d_,0,
			batch_size_*sizeof(uint32_t),copy_stream_));
		CUDA_CHECK(cudaMemsetAsync(district_writes_glb_offset_d_,0,
			batch_size_*sizeof(uint32_t),copy_stream_));
		CUDA_CHECK(cudaMemsetAsync(district_versions_d_sorted_,0,
			batch_size_*sizeof(EPIC_district_version),copy_stream_));
		CUDA_CHECK(cudaMemsetAsync(district_scratchpad_d_,0,
			batch_size_*sizeof(EPIC_district_scratchpad),copy_stream_));
		CUDA_CHECK(cudaMemsetAsync(district_access_plan_d_,0,
			batch_size_*sizeof(EPIC_Access_Plan),copy_stream_));

		CUDA_CHECK(cudaMemsetAsync(customer_flag_d_,0,
			batch_size_*sizeof(uint32_t),copy_stream_));
		CUDA_CHECK(cudaMemsetAsync(customer_keys_d_sorted_,0,
			batch_size_*sizeof(uint32_t),copy_stream_));
		CUDA_CHECK(cudaMemsetAsync(customer_writes_before_d_,0,
			batch_size_*sizeof(uint32_t),copy_stream_));
		CUDA_CHECK(cudaMemsetAsync(customer_writes_glb_offset_d_,0,
			batch_size_*sizeof(uint32_t),copy_stream_));
		CUDA_CHECK(cudaMemsetAsync(customer_versions_d_sorted_,0,
			batch_size_*sizeof(EPIC_customer_version),copy_stream_));
		CUDA_CHECK(cudaMemsetAsync(customer_scratchpad_d_,0,
			batch_size_*sizeof(EPIC_customer_scratchpad),copy_stream_));
		CUDA_CHECK(cudaMemsetAsync(customer_access_plan_d_,0,
			batch_size_*sizeof(EPIC_Access_Plan),copy_stream_));

		CUDA_CHECK(cudaMemsetAsync(stock_flag_d_,0,
			neworder_size_*16*sizeof(uint32_t),copy_stream_));
		CUDA_CHECK(cudaMemsetAsync(stock_keys_d_sorted_,0,
			neworder_size_*16*sizeof(uint32_t),copy_stream_));
		CUDA_CHECK(cudaMemsetAsync(stock_writes_before_d_,0,
			neworder_size_*16*sizeof(uint32_t),copy_stream_));
		CUDA_CHECK(cudaMemsetAsync(stock_writes_glb_offset_d_,0,
			neworder_size_*16*sizeof(uint32_t),copy_stream_));
		CUDA_CHECK(cudaMemsetAsync(stock_versions_d_sorted_,0,
			neworder_size_*16*sizeof(EPIC_stock_version),copy_stream_));
		CUDA_CHECK(cudaMemsetAsync(stock_scratchpad_d_,0,
			neworder_size_*16*sizeof(EPIC_stock_scratchpad),copy_stream_));
		CUDA_CHECK(cudaMemsetAsync(stock_access_plan_d_,0,
			neworder_size_*16*sizeof(EPIC_Access_Plan),copy_stream_));
	} else if (config_.benchmark == YCSB) {
		CUDA_CHECK(cudaMemsetAsync(ycsb_flag_d_,0,
			batch_size_*YCSB_REQ_PER_TXN*sizeof(uint32_t),copy_stream_));
		CUDA_CHECK(cudaMemsetAsync(ycsb_keys_d_sorted_,0,
			batch_size_*YCSB_REQ_PER_TXN*sizeof(uint32_t),copy_stream_));
		CUDA_CHECK(cudaMemsetAsync(ycsb_writes_before_d_,0,
			batch_size_*YCSB_REQ_PER_TXN*sizeof(uint32_t),copy_stream_));
		CUDA_CHECK(cudaMemsetAsync(ycsb_writes_glb_offset_d_,0,
			batch_size_*YCSB_REQ_PER_TXN*sizeof(uint32_t),copy_stream_));
		CUDA_CHECK(cudaMemsetAsync(ycsb_versions_d_sorted_,0,
			batch_size_*YCSB_REQ_PER_TXN*sizeof(EPIC_ycsb_version),copy_stream_));
		CUDA_CHECK(cudaMemsetAsync(ycsb_scratchpad_d_,0,
			batch_size_*YCSB_REQ_PER_TXN*sizeof(EPIC_ycsb_scratchpad),copy_stream_));
		CUDA_CHECK(cudaMemsetAsync(ycsb_access_plan_d_,0,
			batch_size_*YCSB_REQ_PER_TXN*sizeof(EPIC_Access_Plan),copy_stream_));
	} else {
	}
}

void EPICHandle::prepare_tpcc_kernel() {
	cub::DeviceRadixSort::SortPairs(
		warehouse_sort_temp_storage_, warehouse_sort_temp_storage_bytes_,
		warehouse_keys_d_, warehouse_keys_d_sorted_,
		warehouse_versions_d_, warehouse_versions_d_sorted_,
		batch_size_, 0, sizeof(uint32_t) * 8, warehouse_stream_);
	cub::DeviceRadixSort::SortPairs(
		district_sort_temp_storage_, district_sort_temp_storage_bytes_,
		district_keys_d_, district_keys_d_sorted_,
		district_versions_d_, district_versions_d_sorted_,
		batch_size_, 0, sizeof(uint32_t) * 8, district_stream_);
	cub::DeviceRadixSort::SortPairs(
		customer_sort_temp_storage_, customer_sort_temp_storage_bytes_,
		customer_keys_d_, customer_keys_d_sorted_,
		customer_versions_d_, customer_versions_d_sorted_,
		batch_size_, 0, sizeof(uint32_t) * 8, customer_stream_);
	if (neworder_size_ > 0) {
		cub::DeviceRadixSort::SortPairs(
			stock_sort_temp_storage_, stock_sort_temp_storage_bytes_,
			stock_keys_d_, stock_keys_d_sorted_,
			stock_versions_d_, stock_versions_d_sorted_,
			neworder_size_ * 16, 0, sizeof(uint32_t) * 8, stock_stream_);
	}

	extract_sorted_flags_kernel<<<(batch_size_ + 255) / 256, 256, 0, warehouse_stream_>>>(
		batch_size_, warehouse_versions_d_sorted_, warehouse_flag_d_);
	extract_sorted_flags_kernel<<<(batch_size_ + 255) / 256, 256, 0, district_stream_>>>(
		batch_size_, district_versions_d_sorted_, district_flag_d_);
	extract_sorted_flags_kernel<<<(batch_size_ + 255) / 256, 256, 0, customer_stream_>>>(
		batch_size_, customer_versions_d_sorted_, customer_flag_d_);
	if (neworder_size_ > 0) {
		extract_sorted_flags_kernel<<<(neworder_size_ * 16 + 255) / 256, 256, 0, stock_stream_>>>(
			neworder_size_ * 16, stock_versions_d_sorted_, stock_flag_d_);
	}

	cub::DeviceScan::ExclusiveSumByKey(
		warehouse_scan_temp_storage_, warehouse_scan_temp_storage_bytes_,
		warehouse_keys_d_sorted_, warehouse_flag_d_, warehouse_writes_before_d_,
		batch_size_, cub::Equality(), warehouse_stream_);
	cub::DeviceScan::ExclusiveSumByKey(
		district_scan_temp_storage_, district_scan_temp_storage_bytes_,
		district_keys_d_sorted_, district_flag_d_, district_writes_before_d_,
		batch_size_, cub::Equality(), district_stream_);
	cub::DeviceScan::ExclusiveSumByKey(
		customer_scan_temp_storage_, customer_scan_temp_storage_bytes_,
		customer_keys_d_sorted_, customer_flag_d_, customer_writes_before_d_,
		batch_size_, cub::Equality(), customer_stream_);
	if (neworder_size_ > 0) {
		cub::DeviceScan::ExclusiveSumByKey(
			stock_scan_temp_storage_, stock_scan_temp_storage_bytes_,
			stock_keys_d_sorted_, stock_flag_d_, stock_writes_before_d_,
			neworder_size_ * 16, cub::Equality(), stock_stream_);
	}

	cub::DeviceScan::ExclusiveSum(
		warehouse_scan_temp_storage_, warehouse_scan_temp_storage_bytes_,
		warehouse_flag_d_, warehouse_writes_glb_offset_d_,
		batch_size_, warehouse_stream_);
	cub::DeviceScan::ExclusiveSum(
		district_scan_temp_storage_, district_scan_temp_storage_bytes_,
		district_flag_d_, district_writes_glb_offset_d_,
		batch_size_, district_stream_);
	cub::DeviceScan::ExclusiveSum(
		customer_scan_temp_storage_, customer_scan_temp_storage_bytes_,
		customer_flag_d_, customer_writes_glb_offset_d_,
		batch_size_, customer_stream_);
	if (neworder_size_ > 0) {
		cub::DeviceScan::ExclusiveSum(
			stock_scan_temp_storage_, stock_scan_temp_storage_bytes_,
			stock_flag_d_, stock_writes_glb_offset_d_,
			neworder_size_ * 16, stock_stream_);
	}

	generate_warehouse_plan_kernel<<<(batch_size_ + 255) / 256,256,0,warehouse_stream_>>>(
		batch_size_, warehouse_flag_d_, warehouse_writes_before_d_,
		warehouse_writes_glb_offset_d_, warehouse_keys_d_sorted_,
		warehouse_versions_d_sorted_, warehouse_access_plan_d_);
	generate_district_plan_kernel<<<(batch_size_ + 255) / 256,256,0,district_stream_>>>(
		batch_size_, district_flag_d_, district_writes_before_d_,
		district_writes_glb_offset_d_, district_keys_d_sorted_,
		district_versions_d_sorted_, district_access_plan_d_);
	generate_customer_plan_kernel<<<(batch_size_ + 255) / 256,256,0,customer_stream_>>>(
		batch_size_, customer_flag_d_, customer_writes_before_d_,
		customer_writes_glb_offset_d_, customer_keys_d_sorted_,
		customer_versions_d_sorted_, customer_access_plan_d_);
	if (neworder_size_ > 0) {
		generate_stock_plan_kernel<<<(neworder_size_ * 16 + 255) / 256,256,0,stock_stream_>>>(
			neworder_size_ * 16, stock_flag_d_, stock_writes_before_d_,
			stock_writes_glb_offset_d_, stock_keys_d_sorted_,
			stock_versions_d_sorted_, stock_access_plan_d_);
	}

	CUDA_CHECK(cudaStreamSynchronize(warehouse_stream_));
	CUDA_CHECK(cudaStreamSynchronize(district_stream_));
	CUDA_CHECK(cudaStreamSynchronize(customer_stream_));
	if (neworder_size_) {
		CUDA_CHECK(cudaStreamSynchronize(stock_stream_));
	}
}

void EPICHandle::prepare_ycsb_kernel() {
	cub::DeviceRadixSort::SortPairs(
		ycsb_sort_temp_storage_, ycsb_sort_temp_storage_bytes_,
		ycsb_keys_d_, ycsb_keys_d_sorted_,
		ycsb_versions_d_, ycsb_versions_d_sorted_,
		batch_size_ * YCSB_REQ_PER_TXN, 0, sizeof(uint32_t) * 8, ycsb_stream_);

	extract_sorted_flags_kernel<<<(batch_size_ * YCSB_REQ_PER_TXN + 255) / 256, 256, 0, ycsb_stream_>>>(
		batch_size_ * YCSB_REQ_PER_TXN, ycsb_versions_d_sorted_, ycsb_flag_d_);

	cub::DeviceScan::ExclusiveSumByKey(
		ycsb_scan_temp_storage_, ycsb_scan_temp_storage_bytes_,
		ycsb_keys_d_sorted_, ycsb_flag_d_, ycsb_writes_before_d_,
		batch_size_ * YCSB_REQ_PER_TXN, cub::Equality(), ycsb_stream_);

	cub::DeviceScan::ExclusiveSum(
		ycsb_scan_temp_storage_, ycsb_scan_temp_storage_bytes_,
		ycsb_flag_d_, ycsb_writes_glb_offset_d_,
		batch_size_ * YCSB_REQ_PER_TXN, ycsb_stream_);

	generate_ycsb_plan_kernel<<<(batch_size_ * YCSB_REQ_PER_TXN + 255) / 256,256,0,ycsb_stream_>>>(
		batch_size_ * YCSB_REQ_PER_TXN, ycsb_flag_d_, ycsb_writes_before_d_,
		ycsb_writes_glb_offset_d_, ycsb_keys_d_sorted_,
		ycsb_versions_d_sorted_, ycsb_access_plan_d_);

	CUDA_CHECK(cudaStreamSynchronize(ycsb_stream_));
}

__global__ void mark_neworder_warehouse_kernel(
	uint32_t neworder_cnt, uint32_t payment_cnt,
	TPCC_Neworder_query *neworder_query,
	TPCC_Payment_query *payment_query,
	EPIC_neworder_result *neworder_results,
	EPIC_payment_result *payment_results,
	EPIC_Txn_Aux *txn_aux,
	uint32_t *out_keys,
	uint32_t *out_flags,
	EPIC_warehouse_version *out_vals) {
	auto thID = threadIdx.x + blockIdx.x * blockDim.x;
	if (thID >= neworder_cnt)return;
	auto txn_id = neworder_query[thID].txn_id;
	auto w_id = neworder_query[thID].no_w_id - 1;
	auto idx = w_id;
	out_keys[txn_id] = idx;
	out_flags[txn_id] = 0;
	out_vals[txn_id].op = READ;
	out_vals[txn_id].txn_id = txn_id;
	out_vals[txn_id].query_offset = thID;
}

__global__ void mark_neworder_district_kernel(
	uint32_t neworder_cnt, uint32_t payment_cnt,
	TPCC_Neworder_query *neworder_query,
	TPCC_Payment_query *payment_query,
	EPIC_neworder_result *neworder_results,
	EPIC_payment_result *payment_results,
	EPIC_Txn_Aux *txn_aux,
	uint32_t *out_keys,
	uint32_t *out_flags,
	EPIC_district_version *out_vals) {
	auto thID = threadIdx.x + blockIdx.x * blockDim.x;
	if (thID >= neworder_cnt)return;
	auto txn_id = neworder_query[thID].txn_id;
	auto w_id = neworder_query[thID].no_w_id - 1;
	auto d_id = neworder_query[thID].no_d_id - 1;
	auto idx = w_id * DIST_PER_WH + d_id;
	out_keys[txn_id] = idx;
	out_flags[txn_id] = 0;
	out_vals[txn_id].op = READ;
	out_vals[txn_id].txn_id = txn_id;
	out_vals[txn_id].query_offset = thID;
}

__global__ void mark_neworder_customer_kernel(
	uint32_t neworder_cnt, uint32_t payment_cnt,
	TPCC_Neworder_query *neworder_query,
	TPCC_Payment_query *payment_query,
	EPIC_neworder_result *neworder_results,
	EPIC_payment_result *payment_results,
	EPIC_Txn_Aux *txn_aux,
	uint32_t *out_keys,
	uint32_t *out_flags,
	EPIC_customer_version *out_vals) {
	auto thID = threadIdx.x + blockIdx.x * blockDim.x;
	if (thID >= neworder_cnt)return;
	auto txn_id = neworder_query[thID].txn_id;
	auto w_id = neworder_query[thID].no_w_id - 1;
	auto d_id = neworder_query[thID].no_d_id - 1;
	auto c_id = neworder_query[thID].no_c_id - 1;
	auto idx = (w_id * DIST_PER_WH + d_id) * CUST_PER_DIST + c_id;
	out_keys[txn_id] = idx;
	out_flags[txn_id] = 0;
	out_vals[txn_id].op = READ;
	out_vals[txn_id].txn_id = txn_id;
	out_vals[txn_id].query_offset = thID;
}

__global__ void mark_neworder_stock_kernel(
	uint32_t neworder_cnt, uint32_t payment_cnt,
	TPCC_Neworder_query *neworder_query,
	TPCC_Payment_query *payment_query,
	EPIC_neworder_result *neworder_results,
	EPIC_payment_result *payment_results,
	EPIC_Txn_Aux *txn_aux,
	uint32_t *out_keys,
	uint32_t *out_flags,
	EPIC_stock_version *out_vals,
	ITEM_Table *item_table) {
	auto thID = threadIdx.x + blockIdx.x * blockDim.x;
	if (thID >= neworder_cnt * 16) return;
	auto q_offset = thID >> 4;
	auto q_id = thID & 0xF;
	auto no_ol_cnt = neworder_query[q_offset].no_ol_cnt;
	if (q_id >= no_ol_cnt) {
		out_keys[q_offset * 16 + q_id] = 0xffffffff;
		out_flags[q_offset * 16 + q_id] = 0;
		out_vals[q_offset * 16 + q_id].op = NONE;
		out_vals[q_offset * 16 + q_id].txn_id = 0xffffffff;

		return;
	}
	auto s_w_id = neworder_query[q_offset].no_s_w_id[q_id] - 1;
	auto s_i_id = neworder_query[q_offset].no_i_id[q_id] - 1;
	auto idx = s_w_id * MAX_ITEMS + s_i_id;
	out_keys[q_offset * 16 + q_id] = idx;
	out_flags[q_offset * 16 + q_id] = 1;
	out_vals[q_offset * 16 + q_id].op = WRITE;
	out_vals[q_offset * 16 + q_id].txn_id = q_offset;
	out_vals[q_offset * 16 + q_id].query_offset = q_offset * 16 + q_id;
}

__global__ void mark_payment_warehouse_kernel(
	uint32_t neworder_cnt, uint32_t payment_cnt,
	TPCC_Neworder_query *neworder_query,
	TPCC_Payment_query *payment_query,
	EPIC_neworder_result *neworder_results,
	EPIC_payment_result *payment_results,
	EPIC_Txn_Aux *txn_aux,
	uint32_t *out_keys,
	uint32_t *out_flags,
	EPIC_warehouse_version *out_vals) {
	auto thID = threadIdx.x + blockIdx.x * blockDim.x;
	if (thID >= payment_cnt)return;
	auto txn_id = payment_query[thID].txn_id;
	auto w_id = payment_query[thID].p_w_id - 1;
	auto idx = w_id;
	out_keys[txn_id] = idx;
	out_flags[txn_id] = 1;
	out_vals[txn_id].op = WRITE;
	out_vals[txn_id].txn_id = txn_id;
	out_vals[txn_id].query_offset = thID;
}

__global__ void mark_payment_district_kernel(
	uint32_t neworder_cnt, uint32_t payment_cnt,
	TPCC_Neworder_query *neworder_query,
	TPCC_Payment_query *payment_query,
	EPIC_neworder_result *neworder_results,
	EPIC_payment_result *payment_results,
	EPIC_Txn_Aux *txn_aux,
	uint32_t *out_keys,
	uint32_t *out_flags,
	EPIC_district_version *out_vals) {
	auto thID = threadIdx.x + blockIdx.x * blockDim.x;
	if (thID >= payment_cnt)return;
	auto txn_id = payment_query[thID].txn_id;
	auto w_id = payment_query[thID].p_w_id - 1;
	auto d_id = payment_query[thID].p_d_id - 1;
	auto idx = w_id * DIST_PER_WH + d_id;
	out_keys[txn_id] = idx;
	out_flags[txn_id] = 1;
	out_vals[txn_id].op = WRITE;
	out_vals[txn_id].txn_id = txn_id;
	out_vals[txn_id].query_offset = thID;
}

__global__ void mark_payment_customer_kernel(
	uint32_t neworder_cnt, uint32_t payment_cnt,
	TPCC_Neworder_query *neworder_query,
	TPCC_Payment_query *payment_query,
	EPIC_neworder_result *neworder_results,
	EPIC_payment_result *payment_results,
	EPIC_Txn_Aux *txn_aux,
	uint32_t *out_keys,
	uint32_t *out_flags,
	EPIC_customer_version *out_vals,
	const CUSTOMER_clast_index *customer_clast_index) {
	auto thID = threadIdx.x + blockIdx.x * blockDim.x;
	if (thID >= payment_cnt)return;
	auto txn_id = payment_query[thID].txn_id;
	auto w_id = payment_query[thID].p_w_id - 1;
	auto d_id = payment_query[thID].p_d_id - 1;
	uint32_t c_id{0};
	if (payment_query[thID].p_by_last_name) {
		c_id = tpcc_payment_customer_find_id(thID, payment_query,
		                                     customer_clast_index) - 1;
	} else {
		c_id = payment_query[thID].p_c_id - 1;
	}
	auto idx = (w_id * DIST_PER_WH + d_id) * CUST_PER_DIST + c_id;
	out_keys[txn_id] = idx;
	out_flags[txn_id] = 1;
	out_vals[txn_id].op = WRITE;
	out_vals[txn_id].txn_id = txn_id;
	out_vals[txn_id].query_offset = thID;
}

__global__ void generate_warehouse_plan_kernel(
	uint32_t num_items,
	uint32_t *sorted_flags, // 排序后的读写标志 (0=Read, 1=Write)
	uint32_t *writes_before, // ExclusiveSum 的结果
	uint32_t *glb_offsets,
	uint32_t *sorted_keys, // 排序后的 Key (用于处理边界)
	EPIC_warehouse_version *sorted_vals,
	EPIC_Access_Plan *out_plan) {
	auto thID = threadIdx.x + blockIdx.x * blockDim.x;
	if (thID >= num_items)return;
	auto is_write = sorted_flags[thID];
	auto local_offset = writes_before[thID];
	auto glb_offset = glb_offsets[thID];

	auto txn_id = sorted_vals[thID].txn_id;
	auto query_offset = sorted_vals[thID].query_offset;
	out_plan[txn_id].txn_id = txn_id;
	out_plan[txn_id].query_offset = query_offset;
	out_plan[txn_id].key = sorted_keys[thID];
	out_plan[txn_id].is_write = is_write;
	out_plan[txn_id].is_read_initial = local_offset == 0;
	out_plan[txn_id].version_index = is_write ? glb_offset : (local_offset > 0) ? glb_offset - 1 : 0xFFFFFFFF;
}

__global__ void generate_district_plan_kernel(
	uint32_t num_items,
	uint32_t *sorted_flags, // 排序后的读写标志 (0=Read, 1=Write)
	uint32_t *writes_before, // ExclusiveSum 的结果
	uint32_t *glb_offsets,
	uint32_t *sorted_keys, // 排序后的 Key (用于处理边界)
	EPIC_district_version *sorted_vals,
	EPIC_Access_Plan *out_plan) {
	auto thID = threadIdx.x + blockIdx.x * blockDim.x;
	if (thID >= num_items)return;
	auto is_write = sorted_flags[thID];
	auto local_offset = writes_before[thID];
	auto glb_offset = glb_offsets[thID];

	auto txn_id = sorted_vals[thID].txn_id;
	auto query_offset = sorted_vals[thID].query_offset;
	out_plan[txn_id].txn_id = txn_id;
	out_plan[txn_id].query_offset = query_offset;
	out_plan[txn_id].key = sorted_keys[thID];
	out_plan[txn_id].is_write = is_write;
	out_plan[txn_id].is_read_initial = local_offset == 0;
	out_plan[txn_id].version_index = is_write ? glb_offset : (local_offset > 0) ? glb_offset - 1 : 0xFFFFFFFF;
}

__global__ void generate_customer_plan_kernel(
	uint32_t num_items,
	uint32_t *sorted_flags, // 排序后的读写标志 (0=Read, 1=Write)
	uint32_t *writes_before, // ExclusiveSum 的结果
	uint32_t *glb_offsets,
	uint32_t *sorted_keys, // 排序后的 Key (用于处理边界)
	EPIC_customer_version *sorted_vals,
	EPIC_Access_Plan *out_plan) {
	auto thID = threadIdx.x + blockIdx.x * blockDim.x;
	if (thID >= num_items)return;
	auto is_write = sorted_flags[thID];
	auto local_offset = writes_before[thID];
	auto glb_offset = glb_offsets[thID];

	auto txn_id = sorted_vals[thID].txn_id;
	auto query_offset = sorted_vals[thID].query_offset;
	out_plan[txn_id].txn_id = txn_id;
	out_plan[txn_id].query_offset = query_offset;
	out_plan[txn_id].key = sorted_keys[thID];
	out_plan[txn_id].is_write = is_write;
	out_plan[txn_id].is_read_initial = local_offset == 0;
	out_plan[txn_id].version_index = is_write ? glb_offset : (local_offset > 0) ? glb_offset - 1 : 0xFFFFFFFF;
}

__global__ void generate_stock_plan_kernel(
	uint32_t num_items,
	uint32_t *sorted_flags, // 排序后的读写标志 (0=Read, 1=Write)
	uint32_t *writes_before, // ExclusiveSum 的结果
	uint32_t *glb_offsets,
	uint32_t *sorted_keys, // 排序后的 Key (用于处理边界)
	EPIC_stock_version *sorted_vals,
	EPIC_Access_Plan *out_plan) {
	auto thID = threadIdx.x + blockIdx.x * blockDim.x;
	if (thID >= num_items)return;
	auto is_write = sorted_flags[thID];
	auto local_offset = writes_before[thID];
	auto glb_offset = glb_offsets[thID];

	auto txn_id = sorted_vals[thID].txn_id;
	auto query_offset = sorted_vals[thID].query_offset;

	if (txn_id < 0xffffffff) {
		out_plan[txn_id].txn_id = txn_id;
		out_plan[txn_id].query_offset = query_offset;
		out_plan[txn_id].key = sorted_keys[thID];
		out_plan[txn_id].is_write = is_write;
		out_plan[txn_id].is_read_initial = local_offset == 0;
		out_plan[txn_id].version_index = is_write ? glb_offset : (local_offset > 0) ? glb_offset - 1 : 0xFFFFFFFF;
	}
}

__global__ void execute_warehouse_kernel(
	uint32_t neworder_cnt, uint32_t payment_cnt,
	TPCC_Neworder_query *neworder_query,
	TPCC_Payment_query *payment_query,
	EPIC_neworder_result *neworder_results,
	EPIC_payment_result *payment_results,
	EPIC_warehouse_version *sorted_vals,
	volatile EPIC_warehouse_scratchpad *scratchpad,
	EPIC_Access_Plan *out_plan,
	uint32_t *sorted_keys,
	WAREHOUSE_Table *tbl_warehouse) {
	uint32_t thID = blockIdx.x * blockDim.x + threadIdx.x;
	if (thID >= neworder_cnt + payment_cnt) return;

	cooperative_groups::coalesced_group active = cooperative_groups::coalesced_threads();
	uint32_t real_txn_id = sorted_vals[thID].txn_id;
	EPIC_Access_Plan plan = out_plan[real_txn_id];

	double h_amount = 0.0;
	auto key = plan.key;
	auto ver_idx = plan.version_index;
	auto is_read_initial = plan.is_read_initial;
	bool is_write = plan.is_write;

	if (is_write) {
		auto p_idx = plan.query_offset;
		h_amount = payment_query[p_idx].p_h_amount;
	}

	double cur_w_tax{0.0};
	double cur_w_ytd{0.0};

	if (is_read_initial) {
		cur_w_tax = tbl_warehouse[key].W_TAX;
		cur_w_ytd = tbl_warehouse[key].W_YTD;
		if (is_write) {
			cur_w_ytd += h_amount;
			scratchpad[ver_idx].w_tax = cur_w_tax;
			scratchpad[ver_idx].w_ytd = cur_w_ytd;
			scratchpad[ver_idx].readyFlag = true;
		}
	}
	active.sync();
	if (!is_read_initial) {
		bool done = false;
		while (!done) {
			if (is_write) {
				volatile auto flag_ptr = scratchpad[ver_idx - 1].readyFlag;
				if (flag_ptr) {
					cur_w_tax = scratchpad[ver_idx - 1].w_tax;
					cur_w_ytd = scratchpad[ver_idx - 1].w_ytd;
					cur_w_ytd += h_amount;
					scratchpad[ver_idx].w_tax = cur_w_tax;
					scratchpad[ver_idx].w_ytd = cur_w_ytd;
					// if (key == 0) {
					// 	printf("key:%d,txn_id:%d,ver_dest:%d\n", key, txn_id, ver_idx);
					// }
					scratchpad[ver_idx].readyFlag = true;
					done = true;
				}
			} else {
				volatile auto flag_ptr = scratchpad[ver_idx].readyFlag;
				if (flag_ptr) {
					cur_w_tax = scratchpad[ver_idx].w_tax;
					cur_w_ytd = scratchpad[ver_idx].w_ytd;
					// if (key == 0) {
					// 	printf("key:%d,txn_id:%d,ver_dest:%d\n", key, txn_id, ver_idx);
					// }
					done = true;
				}
			}
		}
	}
	// Write back logic
	bool is_last_op = (thID == neworder_cnt + payment_cnt - 1) || (sorted_keys[thID + 1] != key);
	if (is_last_op && (!is_read_initial || is_write)) {
		tbl_warehouse[key].W_YTD = is_read_initial ? cur_w_ytd : scratchpad[ver_idx].w_ytd;
	}
}


__global__ void execute_district_kernel(
	uint32_t neworder_cnt, uint32_t payment_cnt,
	TPCC_Neworder_query *neworder_query,
	TPCC_Payment_query *payment_query,
	EPIC_neworder_result *neworder_results,
	EPIC_payment_result *payment_results,
	EPIC_district_version *sorted_vals,
	EPIC_district_scratchpad *scratchpad,
	EPIC_Access_Plan *out_plan,
	uint32_t *sorted_keys,
	DISTRICT_Table *tbl_district) {
	uint32_t thID = blockIdx.x * blockDim.x + threadIdx.x;
	if (thID >= neworder_cnt + payment_cnt) return;

	cooperative_groups::coalesced_group active = cooperative_groups::coalesced_threads();

	uint32_t real_txn_id = sorted_vals[thID].txn_id;
	EPIC_Access_Plan plan = out_plan[real_txn_id];

	double h_amount = 0.0;
	auto key = plan.key;
	auto ver_idx = plan.version_index;
	auto is_read_initial = plan.is_read_initial;
	bool is_write = plan.is_write;

	if (is_write) {
		auto p_idx = plan.query_offset;
		h_amount = payment_query[p_idx].p_h_amount;
	}

	double cur_d_tax{0.0};
	double cur_d_ytd{0.0};

	if (is_read_initial) {
		cur_d_tax = tbl_district[key].D_TAX;
		cur_d_ytd = tbl_district[key].D_YTD;
		if (is_write) {
			cur_d_ytd += h_amount;
			scratchpad[ver_idx].d_tax = cur_d_tax;
			scratchpad[ver_idx].d_ytd = cur_d_ytd;
			scratchpad[ver_idx].readyFlag = true;
		}
	}
	active.sync();
	if (!is_read_initial) {
		bool done = false;
		while (!done) {
			if (is_write) {
				volatile auto flag_ptr = scratchpad[ver_idx - 1].readyFlag;
				if (flag_ptr) {
					cur_d_tax = scratchpad[ver_idx - 1].d_tax;
					cur_d_ytd = scratchpad[ver_idx - 1].d_ytd;
					cur_d_ytd += h_amount;
					scratchpad[ver_idx].d_tax = cur_d_tax;
					scratchpad[ver_idx].d_ytd = cur_d_ytd;
					scratchpad[ver_idx].readyFlag = true;
					done = true;
				}
			} else {
				volatile auto flag_ptr = scratchpad[ver_idx].readyFlag;
				if (flag_ptr) {
					cur_d_tax = scratchpad[ver_idx].d_tax;
					cur_d_ytd = scratchpad[ver_idx].d_ytd;
					done = true;
				}
			}
		}
	}
	// Write back logic
	bool is_last_op = (thID == neworder_cnt + payment_cnt - 1) || (sorted_keys[thID + 1] != key);
	if (is_last_op && (!is_read_initial || is_write)) {
		tbl_district[key].D_YTD = is_read_initial ? cur_d_ytd : scratchpad[ver_idx].d_ytd;
	}
}

__global__ void execute_customer_kernel(
	uint32_t neworder_cnt, uint32_t payment_cnt,
	TPCC_Neworder_query *neworder_query,
	TPCC_Payment_query *payment_query,
	EPIC_neworder_result *neworder_results,
	EPIC_payment_result *payment_results,
	EPIC_customer_version *sorted_vals,
	EPIC_customer_scratchpad *scratchpad,
	EPIC_Access_Plan *out_plan,
	uint32_t *sorted_keys,
	CUSTOMER_Table *tbl_customer) {
	uint32_t thID = blockIdx.x * blockDim.x + threadIdx.x;
	if (thID >= neworder_cnt + payment_cnt) return;

	cooperative_groups::coalesced_group active = cooperative_groups::coalesced_threads();

	uint32_t real_txn_id = sorted_vals[thID].txn_id;
	EPIC_Access_Plan plan = out_plan[real_txn_id];

	double h_amount = 0.0;
	auto key = plan.key;
	auto ver_idx = plan.version_index;
	auto is_read_initial = plan.is_read_initial;
	bool is_write = plan.is_write;

	if (is_write) {
		auto p_idx = plan.query_offset;
		h_amount = payment_query[p_idx].p_h_amount;
	}

	double cur_c_balance{0.0};
	uint64_t cur_c_payment_cnt{0};
	double cur_c_ytd_payment{0.0};

	if (is_read_initial) {
		cur_c_balance = tbl_customer[key].C_BALANCE;
		cur_c_payment_cnt = tbl_customer[key].C_PAYMENT_CNT;
		cur_c_ytd_payment = tbl_customer[key].C_YTD_PAYMENT;
		if (is_write) {
			cur_c_ytd_payment += h_amount;
			scratchpad[ver_idx].c_balance = cur_c_balance;
			scratchpad[ver_idx].c_payment_cnt = cur_c_payment_cnt;
			scratchpad[ver_idx].c_ytd_payment = cur_c_ytd_payment;
			scratchpad[ver_idx].readyFlag = true;
		}
	}
	active.sync();
	if (!is_read_initial) {
		bool done = false;
		while (!done) {
			if (is_write) {
				volatile auto flag_ptr = scratchpad[ver_idx - 1].readyFlag;
				if (flag_ptr) {
					cur_c_balance = scratchpad[ver_idx - 1].c_balance;
					cur_c_payment_cnt = scratchpad[ver_idx - 1].c_payment_cnt;
					cur_c_ytd_payment = scratchpad[ver_idx - 1].c_ytd_payment;
					cur_c_payment_cnt += 1;
					cur_c_ytd_payment += h_amount;
					scratchpad[ver_idx].c_balance = cur_c_balance;
					scratchpad[ver_idx].c_payment_cnt = cur_c_payment_cnt;
					scratchpad[ver_idx].c_ytd_payment = cur_c_ytd_payment;
					scratchpad[ver_idx].readyFlag = true;
					done = true;
				}
			} else {
				volatile auto flag_ptr = scratchpad[ver_idx].readyFlag;
				if (flag_ptr) {
					cur_c_balance = scratchpad[ver_idx].c_balance;
					cur_c_payment_cnt = scratchpad[ver_idx].c_payment_cnt;
					cur_c_ytd_payment = scratchpad[ver_idx].c_ytd_payment;
					done = true;
				}
			}
		}
	}

	bool is_last_op = (thID == neworder_cnt + payment_cnt - 1) || (sorted_keys[thID + 1] != key);
	if (is_last_op && (!is_read_initial || is_write)) {
		if (is_read_initial) {
			tbl_customer[key].C_BALANCE = cur_c_balance;
			tbl_customer[key].C_PAYMENT_CNT = cur_c_payment_cnt;
			tbl_customer[key].C_YTD_PAYMENT = cur_c_ytd_payment;
		} else {
			tbl_customer[key].C_BALANCE = scratchpad[ver_idx].c_balance;
			tbl_customer[key].C_PAYMENT_CNT = scratchpad[ver_idx].c_payment_cnt;
			tbl_customer[key].C_YTD_PAYMENT = scratchpad[ver_idx].c_ytd_payment;
		}
	}
}

__global__ void execute_stock_kernel(
	uint32_t neworder_cnt, uint32_t payment_cnt,
	TPCC_Neworder_query *neworder_query,
	TPCC_Payment_query *payment_query,
	EPIC_neworder_result *neworder_results,
	EPIC_payment_result *payment_results,
	EPIC_stock_version *sorted_vals,
	EPIC_stock_scratchpad *scratchpad,
	EPIC_Access_Plan *out_plan,
	uint32_t *sorted_keys,
	STOCK_Table *tbl_stock) {
	uint32_t thID = blockIdx.x * blockDim.x + threadIdx.x;
	if (thID >= neworder_cnt * 16) return;

	if (sorted_vals[thID].txn_id == 0xffffffff) return;

	cooperative_groups::coalesced_group active = cooperative_groups::coalesced_threads();

	uint32_t query_offset = sorted_vals[thID].query_offset;
	EPIC_Access_Plan plan = out_plan[query_offset];

	double h_amount = 0.0;
	auto key = plan.key;
	auto ver_idx = plan.version_index;
	auto is_read_initial = plan.is_read_initial;
	bool is_write = plan.is_write;

	if (is_write) {
		auto q_offset = plan.query_offset >> 4;
		auto q_id = plan.query_offset & 0xf;
		h_amount = neworder_query[q_offset].no_qty[q_id];
	}

	uint64_t cur_s_quantity{0};
	uint64_t cur_s_ytd{0};
	uint64_t cur_s_order_cnt{0};
	uint64_t cur_s_remote_cnt{0};

	if (is_read_initial) {
		cur_s_quantity = tbl_stock[key].S_QUANTITY;
		cur_s_ytd = tbl_stock[key].S_YTD;
		cur_s_order_cnt = tbl_stock[key].S_ORDER_CNT;
		cur_s_remote_cnt = tbl_stock[key].S_REMOTE_CNT;
		if (is_write) {
			cur_s_quantity -= h_amount;
			cur_s_ytd += h_amount;
			cur_s_order_cnt += 1;
			cur_s_remote_cnt += 1;
			scratchpad[ver_idx].s_quantity = cur_s_quantity;
			scratchpad[ver_idx].s_ytd = cur_s_ytd;
			scratchpad[ver_idx].s_order_cnt = cur_s_order_cnt;
			scratchpad[ver_idx].s_remote_cnt = cur_s_remote_cnt;
			scratchpad[ver_idx].readyFlag = true;
		}
	}
	active.sync();
	if (!is_read_initial) {
		bool done = false;
		while (!done) {
			if (is_write) {
				volatile auto flag_ptr = scratchpad[ver_idx - 1].readyFlag;
				if (flag_ptr) {
					cur_s_quantity = scratchpad[ver_idx - 1].s_quantity;
					cur_s_ytd = scratchpad[ver_idx - 1].s_ytd;
					cur_s_order_cnt = scratchpad[ver_idx - 1].s_order_cnt;
					cur_s_remote_cnt = scratchpad[ver_idx - 1].s_remote_cnt;
					cur_s_quantity -= h_amount;
					cur_s_ytd += h_amount;
					cur_s_order_cnt += 1;
					cur_s_remote_cnt += 1;
					scratchpad[ver_idx].s_quantity = cur_s_quantity;
					scratchpad[ver_idx].s_ytd = cur_s_ytd;
					scratchpad[ver_idx].s_order_cnt = cur_s_order_cnt;
					scratchpad[ver_idx].s_remote_cnt = cur_s_order_cnt;
					scratchpad[ver_idx].readyFlag = true;
					done = true;
				}
			} else {
				volatile auto flag_ptr = scratchpad[ver_idx].readyFlag;
				if (flag_ptr) {
					cur_s_quantity = scratchpad[ver_idx].s_quantity;
					cur_s_ytd = scratchpad[ver_idx].s_ytd;
					cur_s_order_cnt = scratchpad[ver_idx].s_order_cnt;
					cur_s_remote_cnt = scratchpad[ver_idx].s_remote_cnt;
					done = true;
				}
			}
		}
	}

	bool is_last_op = (thID == neworder_cnt * 16 - 1) || (sorted_keys[thID + 1] != key);
	if (is_last_op && (!is_read_initial || is_write)) {
		if (is_read_initial) {
			tbl_stock[key].S_QUANTITY = cur_s_quantity;
			tbl_stock[key].S_YTD = cur_s_ytd;
			tbl_stock[key].S_ORDER_CNT = cur_s_order_cnt;
			tbl_stock[key].S_REMOTE_CNT = cur_s_remote_cnt;
		} else {
			tbl_stock[key].S_QUANTITY = scratchpad[ver_idx].s_quantity;
			tbl_stock[key].S_YTD = scratchpad[ver_idx].s_ytd;
			tbl_stock[key].S_ORDER_CNT = scratchpad[ver_idx].s_order_cnt;
			tbl_stock[key].S_REMOTE_CNT = scratchpad[ver_idx].s_remote_cnt;
		}
	}
}

__global__ void mark_ycsb_kernel(
	uint32_t batch_size,
	YCSB_query *query,
	EPIC_ycsb_result *ycsb_results,
	EPIC_Txn_Aux *txn_aux,
	uint32_t *out_keys,
	uint32_t *out_flags,
	EPIC_ycsb_version *out_vals) {
	// 计算全局线程索引，每个线程处理一个请求
	uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;

	if (idx >= batch_size) return;

	uint32_t txn_id = idx / YCSB_REQ_PER_TXN;
	uint32_t req_idx = idx % YCSB_REQ_PER_TXN;

	// 根据具体 YCSB_query 定义，这里可能需要调整访问方式
	auto request_key = query[txn_id].requests[req_idx].key;
	auto request_op = query[txn_id].requests[req_idx].op;

	// 设置 Key 用于后续排序
	out_keys[idx] = request_key;

	bool is_write = request_op == YCSB_OP::UPDATE;
	out_flags[idx] = is_write ? 1 : 0;

	// 设置 Version 信息，用于后续携带 txn_id 和 idx
	out_vals[idx].op = is_write ? WRITE : READ;
	out_vals[idx].txn_id = txn_id;
	out_vals[idx].query_offset = idx;
}

__global__ void generate_ycsb_plan_kernel(
	uint32_t num_items,
	uint32_t *sorted_flags, // 排序后的读写标志 (0=Read, 1=Write)
	uint32_t *writes_before, // ExclusiveSum 的结果
	uint32_t *glb_offsets,
	uint32_t *sorted_keys, // 排序后的 Key (用于处理边界)
	EPIC_ycsb_version *sorted_vals,
	EPIC_Access_Plan *out_plan) {
	uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
	if (idx >= num_items) return;

	// 读取扫描阶段计算出的依赖信息
	auto is_write = sorted_flags[idx];
	auto local_offset = writes_before[idx];
	auto glb_offset = glb_offsets[idx];

	// 获取排序前的 txn_id，将计划写回对应的位置
	auto txn_id = sorted_vals[idx].txn_id;
	auto query_offset = sorted_vals[idx].query_offset; // 注意：这通常是扁平化的 offset

	uint32_t plan_idx = query_offset; // 使用扁平化的索引

	out_plan[plan_idx].txn_id = txn_id;
	out_plan[plan_idx].query_offset = query_offset;
	out_plan[plan_idx].key = sorted_keys[idx];
	out_plan[plan_idx].is_write = is_write;

	// 核心逻辑：确定版本索引
	// is_read_initial: 如果在此之前没有 Write 操作 (local_offset == 0)，则读取初始数据库状态
	out_plan[plan_idx].is_read_initial = (local_offset == 0);

	// version_index:
	// 如果是 Write: 写入到全局版本池的 glb_offset 位置
	// 如果是 Read 且不是 Initial: 读取前一个 Write 的版本 (glb_offset - 1)
	out_plan[plan_idx].version_index = is_write ? glb_offset : local_offset > 0 ? glb_offset - 1 : 0xFFFFFFFF;
}

__global__ void execute_ycsb_kernel(
	uint32_t batch_size,
	YCSB_query *query,
	EPIC_ycsb_result *ycsb_results,
	EPIC_ycsb_version *sorted_vals,
	volatile EPIC_ycsb_scratchpad *scratchpad,
	EPIC_Access_Plan *out_plan,
	uint32_t *sorted_keys,
	YCSB_Table *tbl_ycsb) {
	// 注意：Execute Kernel 是按 **排序后** 的顺序启动线程的
	// 这样相邻线程处理相同的 Key，属于同一个 Cooperative Group
	uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;

	if (idx >= batch_size) return;

	// 使用 Coalesced Group 来同步处理相同 Key 的线程
	cooperative_groups::coalesced_group active = cooperative_groups::coalesced_threads();

	EPIC_Access_Plan plan = out_plan[idx];

	uint32_t key = plan.key;
	uint32_t ver_idx = plan.version_index;
	bool is_write = plan.is_write;
	bool is_read_initial = plan.is_read_initial;
	uint32_t txn_id = plan.txn_id;

	uint32_t local_txn_id; // 寄存器/栈上的临时行数据

	if (is_read_initial) {
		local_txn_id = tbl_ycsb[key].Y_KEY;
		if (is_write) {
			scratchpad[ver_idx].txn_id = txn_id;
			scratchpad[ver_idx].readyFlag = true;
		}
	}
	active.sync();
	if (!is_read_initial) {
		bool done = false;
		while (!done) {
			if (is_write) {
				volatile auto flag_ptr = scratchpad[ver_idx - 1].readyFlag;
				if (flag_ptr) {
					// 读取依赖版本
					local_txn_id = scratchpad[ver_idx - 1].txn_id;
					scratchpad[ver_idx].txn_id = local_txn_id;
					scratchpad[ver_idx].readyFlag = true;
					done = true;
				}
			} else {
				volatile auto flag_ptr = scratchpad[ver_idx].readyFlag;
				if (flag_ptr) {
					done = true;
				}
			}
		}
	}

	bool is_last_op = (idx == batch_size - 1) || (sorted_keys[idx + 1] != key);
	if (is_last_op && (!is_read_initial || is_write)) {
		if (is_read_initial) {
			tbl_ycsb[key].txn_id = txn_id;
		} else {
			tbl_ycsb[key].txn_id = scratchpad[ver_idx].txn_id;
		}
	}
}

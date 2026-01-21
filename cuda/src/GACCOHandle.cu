#include "GACCOHandle.cuh"

#include <chrono>
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>
#include <cub/warp/warp_merge_sort.cuh>

#include "common_gpu.cuh"
#include "cooperative_groups.h"
#include "cooperative_groups/scan.h"
#include "cooperative_groups/reduce.h"

#define GACCO_FALLBACK 1

GACCOHandle::GACCOHandle(const WorkloadConfig &config)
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

	CUDA_CHECK(cudaMallocHost(&txn_aux_h_,sizeof(GACCO_Txn_Aux)));
	txn_aux_h_->commit_cnt = 0;
	txn_aux_h_->abort_cnt = 0;
	CUDA_CHECK(cudaMalloc(&txn_aux_h_->order_id, tbl_district_size_ * sizeof(uint32_t)));
	CUDA_CHECK(cudaMalloc(&txn_aux_h_->neworder_id, tbl_district_size_ * sizeof(uint32_t)));
	CUDA_CHECK(cudaMalloc(&txn_aux_h_->history_id, tbl_district_size_ * sizeof(uint32_t)));
	CUDA_CHECK(cudaMalloc(&txn_aux_h_->orderline_id, tbl_district_size_ * sizeof(uint32_t)));
	CUDA_CHECK(cudaMalloc(&txn_aux_d_,sizeof(GACCO_Txn_Aux)));
	CUDA_CHECK(cudaMemcpy(txn_aux_d_,txn_aux_h_,
		sizeof(GACCO_Txn_Aux),cudaMemcpyHostToDevice));

	if (config_.benchmark == TPCC) {
		CUDA_CHECK(cudaMalloc(&neworder_query_d_, neworder_size_ * sizeof(TPCC_Neworder_query)));
		CUDA_CHECK(cudaMalloc(&payment_query_d_, payment_size_ * sizeof(TPCC_Payment_query)));
		CUDA_CHECK(cudaMalloc(&neworder_results_d_, neworder_size_ * sizeof(GACCO_neworder_result)));
		CUDA_CHECK(cudaMalloc(&payment_results_d_, payment_size_ * sizeof(GACCO_payment_result)));

		CUDA_CHECK(cudaStreamCreate(&warehouse_stream_));
		CUDA_CHECK(cudaStreamCreate(&district_stream_));
		CUDA_CHECK(cudaStreamCreate(&customer_stream_));
		CUDA_CHECK(cudaStreamCreate(&stock_stream_));


		CUDA_CHECK(cudaMallocHost(&tbl_warehouse_access_table_h_, sizeof(GACCO_Access_Table)));
		tbl_warehouse_access_table_h_->num_accesses = 0;
		CUDA_CHECK(cudaMalloc(&tbl_warehouse_access_table_h_->object_ids, batch_size_*sizeof(uint32_t)));
		CUDA_CHECK(cudaMalloc(&tbl_warehouse_access_table_h_->txn_ids, batch_size_*sizeof(uint32_t)));
		CUDA_CHECK(cudaMalloc(&tbl_warehouse_access_table_h_->object_ids_out, batch_size_*sizeof(uint32_t)));
		CUDA_CHECK(cudaMalloc(&tbl_warehouse_access_table_h_->txn_ids_out, batch_size_*sizeof(uint32_t)));
		CUDA_CHECK(cudaMalloc(&tbl_warehouse_access_table_d_, sizeof(GACCO_Access_Table)));
		CUDA_CHECK(cudaMemcpy(tbl_warehouse_access_table_d_,tbl_warehouse_access_table_h_,
			sizeof(GACCO_Access_Table),cudaMemcpyHostToDevice));
		CUDA_CHECK(cudaMallocHost(&tbl_district_access_table_h_, sizeof(GACCO_Access_Table)));
		tbl_district_access_table_h_->num_accesses = 0;
		CUDA_CHECK(cudaMalloc(&tbl_district_access_table_h_->object_ids, batch_size_*sizeof(uint32_t)));
		CUDA_CHECK(cudaMalloc(&tbl_district_access_table_h_->txn_ids, batch_size_*sizeof(uint32_t)));
		CUDA_CHECK(cudaMalloc(&tbl_district_access_table_h_->object_ids_out, batch_size_*sizeof(uint32_t)));
		CUDA_CHECK(cudaMalloc(&tbl_district_access_table_h_->txn_ids_out, batch_size_*sizeof(uint32_t)));
		CUDA_CHECK(cudaMalloc(&tbl_district_access_table_d_, sizeof(GACCO_Access_Table)));
		CUDA_CHECK(cudaMemcpy(tbl_district_access_table_d_,tbl_district_access_table_h_,
			sizeof(GACCO_Access_Table),cudaMemcpyHostToDevice));
		CUDA_CHECK(cudaMallocHost(&tbl_customer_access_table_h_, sizeof(GACCO_Access_Table)));
		tbl_customer_access_table_h_->num_accesses = 0;
		CUDA_CHECK(cudaMalloc(&tbl_customer_access_table_h_->object_ids, batch_size_*sizeof(uint32_t)));
		CUDA_CHECK(cudaMalloc(&tbl_customer_access_table_h_->txn_ids, batch_size_*sizeof(uint32_t)));
		CUDA_CHECK(cudaMalloc(&tbl_customer_access_table_h_->object_ids_out, batch_size_*sizeof(uint32_t)));
		CUDA_CHECK(cudaMalloc(&tbl_customer_access_table_h_->txn_ids_out, batch_size_*sizeof(uint32_t)));
		CUDA_CHECK(cudaMalloc(&tbl_customer_access_table_d_, sizeof(GACCO_Access_Table)));
		CUDA_CHECK(cudaMemcpy(tbl_customer_access_table_d_,tbl_customer_access_table_h_,
			sizeof(GACCO_Access_Table),cudaMemcpyHostToDevice));
		CUDA_CHECK(cudaMallocHost(&tbl_stock_access_table_h_, sizeof(GACCO_Access_Table)));
		tbl_stock_access_table_h_->num_accesses = 0;
		CUDA_CHECK(cudaMalloc(&tbl_stock_access_table_h_->object_ids, MAX_OL_CNT*neworder_size_*sizeof(uint32_t)));
		CUDA_CHECK(cudaMalloc(&tbl_stock_access_table_h_->txn_ids, MAX_OL_CNT*neworder_size_*sizeof(uint32_t)));
		CUDA_CHECK(cudaMalloc(&tbl_stock_access_table_h_->object_ids_out, MAX_OL_CNT*neworder_size_*sizeof(uint32_t)));
		CUDA_CHECK(cudaMalloc(&tbl_stock_access_table_h_->txn_ids_out, MAX_OL_CNT*neworder_size_*sizeof(uint32_t)));
		CUDA_CHECK(cudaMalloc(&tbl_stock_access_table_d_, sizeof(GACCO_Access_Table)));
		CUDA_CHECK(cudaMemcpy(tbl_stock_access_table_d_,tbl_stock_access_table_h_,
			sizeof(GACCO_Access_Table),cudaMemcpyHostToDevice));

		CUDA_CHECK(cudaMallocHost(&tbl_warehouse_auxiliary_table_h_,sizeof(GACCO_Auxiliary_Table)));
		CUDA_CHECK(cudaMalloc(&tbl_warehouse_auxiliary_table_h_->hist,tbl_warehouse_size_*sizeof(uint32_t)));
		CUDA_CHECK(cudaMalloc(&tbl_warehouse_auxiliary_table_h_->offset,tbl_warehouse_size_*sizeof(uint32_t)));
		CUDA_CHECK(cudaMalloc(&tbl_warehouse_auxiliary_table_h_->lock,tbl_warehouse_size_*sizeof(uint32_t)));
		CUDA_CHECK(cudaMalloc(&tbl_warehouse_auxiliary_table_d_,sizeof(GACCO_Auxiliary_Table)));
		CUDA_CHECK(cudaMemcpy(tbl_warehouse_auxiliary_table_d_,tbl_warehouse_auxiliary_table_h_,
			sizeof(GACCO_Auxiliary_Table),cudaMemcpyHostToDevice));
		CUDA_CHECK(cudaMallocHost(&tbl_district_auxiliary_table_h_,sizeof(GACCO_Auxiliary_Table)));
		CUDA_CHECK(cudaMalloc(&tbl_district_auxiliary_table_h_->hist,tbl_district_size_*sizeof(uint32_t)));
		CUDA_CHECK(cudaMalloc(&tbl_district_auxiliary_table_h_->offset,tbl_district_size_*sizeof(uint32_t)));
		CUDA_CHECK(cudaMalloc(&tbl_district_auxiliary_table_h_->lock,tbl_district_size_*sizeof(uint32_t)));
		CUDA_CHECK(cudaMalloc(&tbl_district_auxiliary_table_d_,sizeof(GACCO_Auxiliary_Table)));
		CUDA_CHECK(cudaMemcpy(tbl_district_auxiliary_table_d_,tbl_district_auxiliary_table_h_,
			sizeof(GACCO_Auxiliary_Table),cudaMemcpyHostToDevice));
		CUDA_CHECK(cudaMallocHost(&tbl_customer_auxiliary_table_h_,sizeof(GACCO_Auxiliary_Table)));
		CUDA_CHECK(cudaMalloc(&tbl_customer_auxiliary_table_h_->hist,tbl_customer_size_*sizeof(uint32_t)));
		CUDA_CHECK(cudaMalloc(&tbl_customer_auxiliary_table_h_->offset,tbl_customer_size_*sizeof(uint32_t)));
		CUDA_CHECK(cudaMalloc(&tbl_customer_auxiliary_table_h_->lock,tbl_customer_size_*sizeof(uint32_t)));
		CUDA_CHECK(cudaMalloc(&tbl_customer_auxiliary_table_d_,sizeof(GACCO_Auxiliary_Table)));
		CUDA_CHECK(cudaMemcpy(tbl_customer_auxiliary_table_d_,tbl_customer_auxiliary_table_h_,
			sizeof(GACCO_Auxiliary_Table),cudaMemcpyHostToDevice));
		CUDA_CHECK(cudaMallocHost(&tbl_stock_auxiliary_table_h_,sizeof(GACCO_Auxiliary_Table)));
		CUDA_CHECK(cudaMalloc(&tbl_stock_auxiliary_table_h_->hist,tbl_stock_size_*sizeof(uint32_t)));
		CUDA_CHECK(cudaMalloc(&tbl_stock_auxiliary_table_h_->offset,tbl_stock_size_*sizeof(uint32_t)));
		CUDA_CHECK(cudaMalloc(&tbl_stock_auxiliary_table_h_->lock,tbl_stock_size_*sizeof(uint32_t)));
		CUDA_CHECK(cudaMalloc(&tbl_stock_auxiliary_table_d_,sizeof(GACCO_Auxiliary_Table)));
		CUDA_CHECK(cudaMemcpy(tbl_stock_auxiliary_table_d_,tbl_stock_auxiliary_table_h_,
			sizeof(GACCO_Auxiliary_Table),cudaMemcpyHostToDevice));

		cub::DeviceRadixSort::SortPairs(
			warehouse_sort_temp_storage_, warehouse_sort_temp_storage_bytes_,
			tbl_warehouse_access_table_h_->txn_ids, tbl_warehouse_access_table_h_->txn_ids_out,
			tbl_warehouse_access_table_h_->object_ids, tbl_warehouse_access_table_h_->object_ids_out,
			batch_size_);
		CUDA_CHECK(cudaMalloc(&warehouse_sort_temp_storage_,warehouse_sort_temp_storage_bytes_));
		cub::DeviceRadixSort::SortPairs(
			district_sort_temp_storage_, district_sort_temp_storage_bytes_,
			tbl_district_access_table_h_->txn_ids, tbl_district_access_table_h_->txn_ids_out,
			tbl_district_access_table_h_->object_ids, tbl_district_access_table_h_->object_ids_out,
			batch_size_);
		CUDA_CHECK(cudaMalloc(&district_sort_temp_storage_,district_sort_temp_storage_bytes_));
		cub::DeviceRadixSort::SortPairs(
			customer_sort_temp_storage_, customer_sort_temp_storage_bytes_,
			tbl_customer_access_table_h_->txn_ids, tbl_customer_access_table_h_->txn_ids_out,
			tbl_customer_access_table_h_->object_ids, tbl_customer_access_table_h_->object_ids_out,
			batch_size_);
		CUDA_CHECK(cudaMalloc(&customer_sort_temp_storage_,customer_sort_temp_storage_bytes_));
		cub::DeviceRadixSort::SortPairs(
			stock_sort_temp_storage_, stock_sort_temp_storage_bytes_,
			tbl_stock_access_table_h_->txn_ids, tbl_stock_access_table_h_->txn_ids_out,
			tbl_stock_access_table_h_->object_ids, tbl_stock_access_table_h_->object_ids_out,
			MAX_OL_CNT * neworder_size_);
		CUDA_CHECK(cudaMalloc(&stock_sort_temp_storage_,stock_sort_temp_storage_bytes_));

		cub::DeviceScan::ExclusiveScan(
			warehouse_scan_temp_storage_, warehouse_scan_temp_storage_bytes_,
			tbl_warehouse_auxiliary_table_h_->hist, tbl_warehouse_auxiliary_table_h_->offset,
			cub::Sum(), 0, tbl_warehouse_size_);
		CUDA_CHECK(cudaMalloc(&warehouse_scan_temp_storage_,warehouse_scan_temp_storage_bytes_));
		cub::DeviceScan::ExclusiveScan(
			district_scan_temp_storage_, district_scan_temp_storage_bytes_,
			tbl_district_auxiliary_table_h_->hist, tbl_district_auxiliary_table_h_->offset,
			cub::Sum(), 0, tbl_district_size_);
		CUDA_CHECK(cudaMalloc(&district_scan_temp_storage_,district_scan_temp_storage_bytes_));
		cub::DeviceScan::ExclusiveScan(
			customer_scan_temp_storage_, customer_scan_temp_storage_bytes_,
			tbl_customer_auxiliary_table_h_->hist, tbl_customer_auxiliary_table_h_->offset,
			cub::Sum(), 0, tbl_customer_size_);
		CUDA_CHECK(cudaMalloc(&customer_scan_temp_storage_,customer_scan_temp_storage_bytes_));
		cub::DeviceScan::ExclusiveScan(
			stock_scan_temp_storage_, stock_scan_temp_storage_bytes_,
			tbl_stock_auxiliary_table_h_->hist, tbl_stock_auxiliary_table_h_->offset,
			cub::Sum(), 0, tbl_stock_size_);
		CUDA_CHECK(cudaMalloc(&stock_scan_temp_storage_,stock_scan_temp_storage_bytes_));
	} else if (config_.benchmark == YCSB) {
		CUDA_CHECK(cudaMalloc(&ycsb_query_d_,batch_size_*sizeof(YCSB_query)));
		CUDA_CHECK(cudaMalloc(&ycsb_results_d_,batch_size_*sizeof(GACCO_ycsb_result)));

		CUDA_CHECK(cudaStreamCreate(&ycsb_stream_));

		CUDA_CHECK(cudaMallocHost(&tbl_ycsb_access_table_h_, sizeof(GACCO_Access_Table)));
		tbl_ycsb_access_table_h_->num_accesses = 0;
		CUDA_CHECK(cudaMalloc(&tbl_ycsb_access_table_h_->object_ids,
			batch_size_*YCSB_REQ_PER_TXN*sizeof(uint32_t)));
		CUDA_CHECK(cudaMalloc(&tbl_ycsb_access_table_h_->txn_ids,
			batch_size_*YCSB_REQ_PER_TXN*sizeof(uint32_t)));
		CUDA_CHECK(cudaMalloc(&tbl_ycsb_access_table_h_->object_ids_out,
			batch_size_*YCSB_REQ_PER_TXN*sizeof(uint32_t)));
		CUDA_CHECK(cudaMalloc(&tbl_ycsb_access_table_h_->txn_ids_out,
			batch_size_*YCSB_REQ_PER_TXN*sizeof(uint32_t)));
		CUDA_CHECK(cudaMalloc(&tbl_ycsb_access_table_d_, sizeof(GACCO_Access_Table)));
		CUDA_CHECK(cudaMemcpy(tbl_ycsb_access_table_d_,tbl_ycsb_access_table_h_,
			sizeof(GACCO_Access_Table),cudaMemcpyHostToDevice));

		CUDA_CHECK(cudaMallocHost(&tbl_ycsb_auxiliary_table_h_,sizeof(GACCO_Auxiliary_Table)));
		CUDA_CHECK(cudaMalloc(&tbl_ycsb_auxiliary_table_h_->hist,tbl_ycsb_size_*sizeof(uint32_t)));
		CUDA_CHECK(cudaMalloc(&tbl_ycsb_auxiliary_table_h_->offset,tbl_ycsb_size_*sizeof(uint32_t)));
		CUDA_CHECK(cudaMalloc(&tbl_ycsb_auxiliary_table_h_->lock,tbl_ycsb_size_*sizeof(uint32_t)));
		CUDA_CHECK(cudaMalloc(&tbl_ycsb_auxiliary_table_d_,sizeof(GACCO_Auxiliary_Table)));
		CUDA_CHECK(cudaMemcpy(tbl_ycsb_auxiliary_table_d_,tbl_ycsb_auxiliary_table_h_,
			sizeof(GACCO_Auxiliary_Table),cudaMemcpyHostToDevice));

		cub::DeviceRadixSort::SortPairs(
			ycsb_sort_temp_storage_, ycsb_sort_temp_storage_bytes_,
			tbl_ycsb_access_table_h_->txn_ids, tbl_ycsb_access_table_h_->txn_ids_out,
			tbl_ycsb_access_table_h_->object_ids, tbl_ycsb_access_table_h_->object_ids_out,
			batch_size_ * YCSB_REQ_PER_TXN);
		CUDA_CHECK(cudaMalloc(&ycsb_sort_temp_storage_,ycsb_sort_temp_storage_bytes_));
		cub::DeviceScan::ExclusiveScan(
			ycsb_scan_temp_storage_, ycsb_scan_temp_storage_bytes_,
			tbl_ycsb_auxiliary_table_h_->hist, tbl_ycsb_auxiliary_table_h_->offset,
			cub::Sum(), 0, tbl_ycsb_size_);
		CUDA_CHECK(cudaMalloc(&ycsb_scan_temp_storage_,ycsb_scan_temp_storage_bytes_));
	} else {
	}

	clear_auxiliary_struct();
	PrintGpuMemoryUsage();
}

GACCOHandle::~GACCOHandle() {
	CUDA_CHECK(cudaStreamDestroy(copy_stream_));
	CUDA_CHECK(cudaStreamDestroy(exec_stream_));

	CUDA_CHECK(cudaFree(txn_aux_h_->order_id));
	CUDA_CHECK(cudaFree(txn_aux_h_->neworder_id));
	CUDA_CHECK(cudaFree(txn_aux_h_->history_id));
	CUDA_CHECK(cudaFree(txn_aux_h_->orderline_id));
	CUDA_CHECK(cudaFreeHost(txn_aux_h_));
	CUDA_CHECK(cudaFree(txn_aux_d_));

	if (config_.benchmark == TPCC) {
		CUDA_CHECK(cudaFree(neworder_query_d_));
		CUDA_CHECK(cudaFree(payment_query_d_));
		CUDA_CHECK(cudaFree(neworder_results_d_));
		CUDA_CHECK(cudaFree(payment_results_d_));

		CUDA_CHECK(cudaStreamDestroy(warehouse_stream_));
		CUDA_CHECK(cudaStreamDestroy(district_stream_));
		CUDA_CHECK(cudaStreamDestroy(customer_stream_));
		CUDA_CHECK(cudaStreamDestroy(stock_stream_));


		CUDA_CHECK(cudaFree(tbl_warehouse_access_table_h_->object_ids));
		CUDA_CHECK(cudaFree(tbl_warehouse_access_table_h_->txn_ids));
		CUDA_CHECK(cudaFree(tbl_warehouse_access_table_h_->object_ids_out));
		CUDA_CHECK(cudaFree(tbl_warehouse_access_table_h_->txn_ids_out));
		CUDA_CHECK(cudaFreeHost(tbl_warehouse_access_table_h_));
		CUDA_CHECK(cudaFree(tbl_warehouse_access_table_d_));
		CUDA_CHECK(cudaFree(tbl_district_access_table_h_->object_ids));
		CUDA_CHECK(cudaFree(tbl_district_access_table_h_->txn_ids));
		CUDA_CHECK(cudaFree(tbl_district_access_table_h_->object_ids_out));
		CUDA_CHECK(cudaFree(tbl_district_access_table_h_->txn_ids_out));
		CUDA_CHECK(cudaFreeHost(tbl_district_access_table_h_));
		CUDA_CHECK(cudaFree(tbl_district_access_table_d_));
		CUDA_CHECK(cudaFree(tbl_customer_access_table_h_->object_ids));
		CUDA_CHECK(cudaFree(tbl_customer_access_table_h_->txn_ids));
		CUDA_CHECK(cudaFree(tbl_customer_access_table_h_->object_ids_out));
		CUDA_CHECK(cudaFree(tbl_customer_access_table_h_->txn_ids_out));
		CUDA_CHECK(cudaFreeHost(tbl_customer_access_table_h_));
		CUDA_CHECK(cudaFree(tbl_customer_access_table_d_));
		CUDA_CHECK(cudaFree(tbl_stock_access_table_h_->object_ids));
		CUDA_CHECK(cudaFree(tbl_stock_access_table_h_->txn_ids));
		CUDA_CHECK(cudaFree(tbl_stock_access_table_h_->object_ids_out));
		CUDA_CHECK(cudaFree(tbl_stock_access_table_h_->txn_ids_out));
		CUDA_CHECK(cudaFreeHost(tbl_stock_access_table_h_));
		CUDA_CHECK(cudaFree(tbl_stock_access_table_d_));

		CUDA_CHECK(cudaFree(tbl_warehouse_auxiliary_table_h_->hist));
		CUDA_CHECK(cudaFree(tbl_warehouse_auxiliary_table_h_->offset));
		CUDA_CHECK(cudaFree(tbl_warehouse_auxiliary_table_h_->lock));
		CUDA_CHECK(cudaFreeHost(tbl_warehouse_auxiliary_table_h_));
		CUDA_CHECK(cudaFree(tbl_warehouse_auxiliary_table_d_));
		CUDA_CHECK(cudaFree(tbl_district_auxiliary_table_h_->hist));
		CUDA_CHECK(cudaFree(tbl_district_auxiliary_table_h_->offset));
		CUDA_CHECK(cudaFree(tbl_district_auxiliary_table_h_->lock));
		CUDA_CHECK(cudaFreeHost(tbl_district_auxiliary_table_h_));
		CUDA_CHECK(cudaFree(tbl_district_auxiliary_table_d_));
		CUDA_CHECK(cudaFree(tbl_customer_auxiliary_table_h_->hist));
		CUDA_CHECK(cudaFree(tbl_customer_auxiliary_table_h_->offset));
		CUDA_CHECK(cudaFree(tbl_customer_auxiliary_table_h_->lock));
		CUDA_CHECK(cudaFreeHost(tbl_customer_auxiliary_table_h_));
		CUDA_CHECK(cudaFree(tbl_customer_auxiliary_table_d_));
		CUDA_CHECK(cudaFree(tbl_stock_auxiliary_table_h_->hist));
		CUDA_CHECK(cudaFree(tbl_stock_auxiliary_table_h_->offset));
		CUDA_CHECK(cudaFree(tbl_stock_auxiliary_table_h_->lock));
		CUDA_CHECK(cudaFreeHost(tbl_stock_auxiliary_table_h_));
		CUDA_CHECK(cudaFree(tbl_stock_auxiliary_table_d_));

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
		CUDA_CHECK(cudaFree(ycsb_results_d_));

		CUDA_CHECK(cudaStreamDestroy(ycsb_stream_));

		CUDA_CHECK(cudaFree(tbl_ycsb_access_table_h_->object_ids));
		CUDA_CHECK(cudaFree(tbl_ycsb_access_table_h_->txn_ids));
		CUDA_CHECK(cudaFree(tbl_ycsb_access_table_h_->object_ids_out));
		CUDA_CHECK(cudaFree(tbl_ycsb_access_table_h_->txn_ids_out));
		CUDA_CHECK(cudaFreeHost(tbl_ycsb_access_table_h_));
		CUDA_CHECK(cudaFree(tbl_ycsb_access_table_d_));

		CUDA_CHECK(cudaFree(tbl_ycsb_auxiliary_table_h_->hist));
		CUDA_CHECK(cudaFree(tbl_ycsb_auxiliary_table_h_->offset));
		CUDA_CHECK(cudaFree(tbl_ycsb_auxiliary_table_h_->lock));
		CUDA_CHECK(cudaFreeHost(tbl_ycsb_auxiliary_table_h_));
		CUDA_CHECK(cudaFree(tbl_ycsb_auxiliary_table_d_));

		CUDA_CHECK(cudaFree(ycsb_sort_temp_storage_));

		CUDA_CHECK(cudaFree(ycsb_scan_temp_storage_));
	} else {
	}

	PrintGpuMemoryUsage();
}

void GACCOHandle::import_tpcc(void *export_queries, TPCC_OP type) {
	auto start = std::chrono::high_resolution_clock::now();
	if (type == TPCC_OP::NEWORDER) {
		CUDA_CHECK(cudaMemcpyAsync(neworder_query_d_, export_queries,
			neworder_size_*sizeof(TPCC_Neworder_query), cudaMemcpyHostToDevice,copy_stream_));
	} else if (type == TPCC_OP::PAYMENT) {
		CUDA_CHECK(cudaMemcpyAsync(payment_query_d_, export_queries,
			payment_size_*sizeof(TPCC_Payment_query), cudaMemcpyHostToDevice,copy_stream_));
	} else {
		std::cout << "Unsupported type" << std::endl;
	}
	auto stop = std::chrono::high_resolution_clock::now();
	copy_time_ += std::chrono::duration_cast<std::chrono::microseconds>(stop - start).count();
}

void GACCOHandle::import_ycsb(void *export_queries) {
	auto start = std::chrono::high_resolution_clock::now();

	CUDA_CHECK(cudaMemcpyAsync(ycsb_query_d_,export_queries,
		batch_size_*sizeof(YCSB_query),cudaMemcpyHostToDevice,copy_stream_));

	auto stop = std::chrono::high_resolution_clock::now();
	copy_time_ += std::chrono::duration_cast<std::chrono::microseconds>(stop - start).count();
}

void GACCOHandle::print_stats() {
	std::cout << "  [GACCOHandle] copy time cost: " << copy_time_ / batch_cnt_ << " μs" << std::endl;
	std::cout << "  [GACCOHandle] exec time cost: " << exec_time_ / batch_cnt_ << " μs" << std::endl;
	std::cout << "  [GACCOHandle] avg commit cnt: " << total_commit_cnt_ / batch_cnt_ << std::endl;
	std::cout << "  [GACCOHandle] avg abort cnt : " << total_abort_cnt_ / batch_cnt_ << std::endl;
}

void GACCOHandle::run(void *gpu_db_handle) {
	auto start = std::chrono::high_resolution_clock::now();
	CUDA_CHECK(cudaStreamSynchronize(copy_stream_));
	if (config_.benchmark == TPCC) {
		auto tpcc_db = static_cast<TPCCGPUDatabase *>(gpu_db_handle);
		if (neworder_size_ > 0) {
			prepare_neworder_kernel<<<(neworder_size_ + 255) / 256, 256, 0, exec_stream_>>>(
				neworder_size_, payment_size_, neworder_query_d_, payment_query_d_,
				neworder_results_d_, payment_results_d_, txn_aux_d_,
				tbl_warehouse_access_table_d_, tbl_district_access_table_d_,
				tbl_customer_access_table_d_, tbl_history_access_table_d_,
				tbl_neworder_access_table_d_, tbl_order_access_table_d_,
				tbl_orderline_access_table_d_, tbl_stock_access_table_d_,
				tbl_item_access_table_d_,
				tbl_warehouse_auxiliary_table_d_, tbl_district_auxiliary_table_d_,
				tbl_customer_auxiliary_table_d_, tbl_history_auxiliary_table_d_,
				tbl_neworder_auxiliary_table_d_, tbl_order_auxiliary_table_d_,
				tbl_orderline_auxiliary_table_d_, tbl_stock_auxiliary_table_d_,
				tbl_item_auxiliary_table_d_,
				tpcc_db->get_customer_clast_index());
			CUDA_CHECK(cudaStreamSynchronize(exec_stream_));
			prepare_neworder_auxiliary();
			exec_neworder_kernel<<<(neworder_size_ * 32 + 255) / 256, 256, 0, exec_stream_>>>(
				neworder_size_, payment_size_, neworder_query_d_, payment_query_d_,
				neworder_results_d_, payment_results_d_, txn_aux_d_,
				tpcc_db->get_warehouse(), tpcc_db->get_district(), tpcc_db->get_customer(),
				tpcc_db->get_history(), tpcc_db->get_neworder(), tpcc_db->get_order(),
				tpcc_db->get_orderline(), tpcc_db->get_stock(), tpcc_db->get_item(),
				tbl_warehouse_access_table_d_, tbl_district_access_table_d_,
				tbl_customer_access_table_d_, tbl_history_access_table_d_,
				tbl_neworder_access_table_d_, tbl_order_access_table_d_,
				tbl_orderline_access_table_d_, tbl_stock_access_table_d_,
				tbl_item_access_table_d_,
				tbl_warehouse_auxiliary_table_d_, tbl_district_auxiliary_table_d_,
				tbl_customer_auxiliary_table_d_, tbl_history_auxiliary_table_d_,
				tbl_neworder_auxiliary_table_d_, tbl_order_auxiliary_table_d_,
				tbl_orderline_auxiliary_table_d_, tbl_stock_auxiliary_table_d_,
				tbl_item_auxiliary_table_d_);
			CUDA_CHECK(cudaStreamSynchronize(exec_stream_));
		}
		reset_auxliary_struct();
		if (payment_size_ > 0) {
			prepare_payment_kernel<<<(payment_size_ + 255) / 256, 256, 0, exec_stream_>>>(
				neworder_size_, payment_size_, neworder_query_d_, payment_query_d_,
				neworder_results_d_, payment_results_d_, txn_aux_d_,
				tbl_warehouse_access_table_d_, tbl_district_access_table_d_,
				tbl_customer_access_table_d_, tbl_history_access_table_d_,
				tbl_neworder_access_table_d_, tbl_order_access_table_d_,
				tbl_orderline_access_table_d_, tbl_stock_access_table_d_,
				tbl_item_access_table_d_,
				tbl_warehouse_auxiliary_table_d_, tbl_district_auxiliary_table_d_,
				tbl_customer_auxiliary_table_d_, tbl_history_auxiliary_table_d_,
				tbl_neworder_auxiliary_table_d_, tbl_order_auxiliary_table_d_,
				tbl_orderline_auxiliary_table_d_, tbl_stock_auxiliary_table_d_,
				tbl_item_auxiliary_table_d_,
				tpcc_db->get_customer_clast_index());
			CUDA_CHECK(cudaStreamSynchronize(exec_stream_));
			prepare_payment_auxiliary();
			exec_payment_kernel<<<(payment_size_ * 32 + 255) / 256, 256, 0, exec_stream_>>>(
				neworder_size_, payment_size_, neworder_query_d_, payment_query_d_,
				neworder_results_d_, payment_results_d_, txn_aux_d_,
				tpcc_db->get_warehouse(), tpcc_db->get_district(), tpcc_db->get_customer(),
				tpcc_db->get_history(), tpcc_db->get_neworder(), tpcc_db->get_order(),
				tpcc_db->get_orderline(), tpcc_db->get_stock(), tpcc_db->get_item(),
				tbl_warehouse_access_table_d_, tbl_district_access_table_d_,
				tbl_customer_access_table_d_, tbl_history_access_table_d_,
				tbl_neworder_access_table_d_, tbl_order_access_table_d_,
				tbl_orderline_access_table_d_, tbl_stock_access_table_d_,
				tbl_item_access_table_d_,
				tbl_warehouse_auxiliary_table_d_, tbl_district_auxiliary_table_d_,
				tbl_customer_auxiliary_table_d_, tbl_history_auxiliary_table_d_,
				tbl_neworder_auxiliary_table_d_, tbl_order_auxiliary_table_d_,
				tbl_orderline_auxiliary_table_d_, tbl_stock_auxiliary_table_d_,
				tbl_item_auxiliary_table_d_);
			CUDA_CHECK(cudaStreamSynchronize(exec_stream_));
		}
	} else if (config_.benchmark == YCSB) {
		auto ycsb_db = static_cast<YCSBGPUDatabase *>(gpu_db_handle);
		prepare_ycsb_kernel<<<(batch_size_ + 255) / 256, 256, 0, exec_stream_>>>(
			batch_size_, ycsb_query_d_, ycsb_results_d_,
			txn_aux_d_, ycsb_db->get_ycsb(),
			tbl_ycsb_access_table_d_, tbl_ycsb_auxiliary_table_d_);
		CUDA_CHECK(cudaStreamSynchronize(exec_stream_));
		prepare_ycsb_auxiliary();
		exec_ycsb_kernel<<<(batch_size_ * 32 + 255) / 256, 256, 0, exec_stream_>>>(
			batch_size_, ycsb_query_d_, ycsb_results_d_,
			txn_aux_d_, ycsb_db->get_ycsb(),
			tbl_ycsb_access_table_d_, tbl_ycsb_auxiliary_table_d_);
		CUDA_CHECK(cudaStreamSynchronize(exec_stream_));
	} else {
	}
	auto stop = std::chrono::high_resolution_clock::now();
	exec_time_ += std::chrono::duration_cast<std::chrono::microseconds>(stop - start).count();
	++batch_cnt_;
	clear_auxiliary_struct();
}

void GACCOHandle::get_results(uint32_t &commit_cnt, uint32_t &abort_cnt) {
	commit_cnt = neworder_size_ + payment_size_;
	abort_cnt = 0;
	total_commit_cnt_ += commit_cnt;
	total_abort_cnt_ += abort_cnt;
}

void GACCOHandle::reset_auxliary_struct() {
	CUDA_CHECK(cudaMemsetAsync(txn_aux_h_->order_id,0,
		tbl_district_size_*sizeof(uint32_t),copy_stream_));
	CUDA_CHECK(cudaMemsetAsync(txn_aux_h_->neworder_id,0,
		tbl_district_size_*sizeof(uint32_t),copy_stream_));
	CUDA_CHECK(cudaMemsetAsync(txn_aux_h_->history_id,0,
		tbl_district_size_*sizeof(uint32_t),copy_stream_));
	CUDA_CHECK(cudaMemsetAsync(txn_aux_h_->orderline_id,0,
		tbl_district_size_*sizeof(uint32_t),copy_stream_));
	CUDA_CHECK(cudaMemcpyAsync(txn_aux_d_,txn_aux_h_,
		sizeof(GACCO_Txn_Aux),cudaMemcpyHostToDevice,copy_stream_));

	if (config_.benchmark == TPCC) {
		tbl_warehouse_access_table_h_->num_accesses = 0;
		CUDA_CHECK(cudaMemsetAsync(tbl_warehouse_access_table_h_->object_ids,0xff,
			batch_size_*sizeof(uint32_t),copy_stream_));
		CUDA_CHECK(cudaMemsetAsync(tbl_warehouse_access_table_h_->txn_ids,0xff,
			batch_size_*sizeof(uint32_t),copy_stream_));
		CUDA_CHECK(cudaMemsetAsync(tbl_warehouse_access_table_h_->object_ids_out,0xff,
			batch_size_*sizeof(uint32_t),copy_stream_));
		CUDA_CHECK(cudaMemsetAsync(tbl_warehouse_access_table_h_->txn_ids_out,0xff,
			batch_size_*sizeof(uint32_t),copy_stream_));
		CUDA_CHECK(cudaMemcpyAsync(tbl_warehouse_access_table_d_,tbl_warehouse_access_table_h_,
			sizeof(GACCO_Access_Table),cudaMemcpyHostToDevice,copy_stream_));
		tbl_district_access_table_h_->num_accesses = 0;
		CUDA_CHECK(cudaMemsetAsync(tbl_district_access_table_h_->object_ids,0xff,
			batch_size_*sizeof(uint32_t),copy_stream_));
		CUDA_CHECK(cudaMemsetAsync(tbl_district_access_table_h_->txn_ids,0xff,
			batch_size_*sizeof(uint32_t),copy_stream_));
		CUDA_CHECK(cudaMemsetAsync(tbl_district_access_table_h_->object_ids_out,0xff,
			batch_size_*sizeof(uint32_t),copy_stream_));
		CUDA_CHECK(cudaMemsetAsync(tbl_district_access_table_h_->txn_ids_out,0xff,
			batch_size_*sizeof(uint32_t),copy_stream_));
		CUDA_CHECK(cudaMemcpyAsync(tbl_district_access_table_d_,tbl_district_access_table_h_,
			sizeof(GACCO_Access_Table),cudaMemcpyHostToDevice,copy_stream_));
		tbl_customer_access_table_h_->num_accesses = 0;
		CUDA_CHECK(cudaMemsetAsync(tbl_customer_access_table_h_->object_ids,0xff,
			batch_size_*sizeof(uint32_t),copy_stream_));
		CUDA_CHECK(cudaMemsetAsync(tbl_customer_access_table_h_->txn_ids,0xff,
			batch_size_*sizeof(uint32_t),copy_stream_));
		CUDA_CHECK(cudaMemsetAsync(tbl_customer_access_table_h_->object_ids_out,0xff,
			batch_size_*sizeof(uint32_t),copy_stream_));
		CUDA_CHECK(cudaMemsetAsync(tbl_customer_access_table_h_->txn_ids_out,0xff,
			batch_size_*sizeof(uint32_t),copy_stream_));
		CUDA_CHECK(cudaMemcpyAsync(tbl_customer_access_table_d_,tbl_customer_access_table_h_,
			sizeof(GACCO_Access_Table),cudaMemcpyHostToDevice,copy_stream_));
		tbl_stock_access_table_h_->num_accesses = 0;
		CUDA_CHECK(cudaMemsetAsync(tbl_stock_access_table_h_->object_ids,0xff,
			MAX_OL_CNT*neworder_size_*sizeof(uint32_t),copy_stream_));
		CUDA_CHECK(cudaMemsetAsync(tbl_stock_access_table_h_->txn_ids,0xff,
			MAX_OL_CNT*neworder_size_*sizeof(uint32_t),copy_stream_));
		CUDA_CHECK(cudaMemsetAsync(tbl_stock_access_table_h_->object_ids_out,0xff,
			MAX_OL_CNT*neworder_size_*sizeof(uint32_t),copy_stream_));
		CUDA_CHECK(cudaMemsetAsync(tbl_stock_access_table_h_->txn_ids_out,0xff,
			MAX_OL_CNT*neworder_size_*sizeof(uint32_t),copy_stream_));
		CUDA_CHECK(cudaMemcpyAsync(tbl_stock_access_table_d_,tbl_stock_access_table_h_,
			sizeof(GACCO_Access_Table),cudaMemcpyHostToDevice,copy_stream_));

		CUDA_CHECK(cudaMemsetAsync(tbl_warehouse_auxiliary_table_h_->hist,0,
			tbl_warehouse_size_*sizeof(uint32_t),copy_stream_));
		CUDA_CHECK(cudaMemsetAsync(tbl_warehouse_auxiliary_table_h_->offset,0,
			tbl_warehouse_size_*sizeof(uint32_t),copy_stream_));
		CUDA_CHECK(cudaMemsetAsync(tbl_district_auxiliary_table_h_->hist,0,
			tbl_district_size_*sizeof(uint32_t),copy_stream_));
		CUDA_CHECK(cudaMemsetAsync(tbl_district_auxiliary_table_h_->offset,0,
			tbl_district_size_*sizeof(uint32_t),copy_stream_));
		CUDA_CHECK(cudaMemsetAsync(tbl_customer_auxiliary_table_h_->hist,0,
			tbl_customer_size_*sizeof(uint32_t),copy_stream_));
		CUDA_CHECK(cudaMemsetAsync(tbl_customer_auxiliary_table_h_->offset,0,
			tbl_customer_size_*sizeof(uint32_t),copy_stream_));
		CUDA_CHECK(cudaMemsetAsync(tbl_stock_auxiliary_table_h_->hist,0,
			tbl_stock_size_*sizeof(uint32_t),copy_stream_));
		CUDA_CHECK(cudaMemsetAsync(tbl_stock_auxiliary_table_h_->offset,0,
			tbl_stock_size_*sizeof(uint32_t),copy_stream_));
		CUDA_CHECK(cudaStreamSynchronize(copy_stream_));
	} else if (config_.benchmark == YCSB) {
	} else {
	}
}

void GACCOHandle::clear_auxiliary_struct() {
	CUDA_CHECK(cudaMemsetAsync(txn_aux_h_->order_id,0,
		tbl_district_size_*sizeof(uint32_t),copy_stream_));
	CUDA_CHECK(cudaMemsetAsync(txn_aux_h_->neworder_id,0,
		tbl_district_size_*sizeof(uint32_t),copy_stream_));
	CUDA_CHECK(cudaMemsetAsync(txn_aux_h_->history_id,0,
		tbl_district_size_*sizeof(uint32_t),copy_stream_));
	CUDA_CHECK(cudaMemsetAsync(txn_aux_h_->orderline_id,0,
		tbl_district_size_*sizeof(uint32_t),copy_stream_));
	CUDA_CHECK(cudaMemcpyAsync(txn_aux_d_,txn_aux_h_,
		sizeof(GACCO_Txn_Aux),cudaMemcpyHostToDevice,copy_stream_));


	if (config_.benchmark == TPCC) {
		CUDA_CHECK(cudaMemsetAsync(neworder_query_d_,0,
			neworder_size_*sizeof(TPCC_Neworder_query),copy_stream_));
		CUDA_CHECK(cudaMemsetAsync(payment_query_d_,0,
			payment_size_*sizeof(TPCC_Payment_query),copy_stream_));
		CUDA_CHECK(cudaMemsetAsync(neworder_results_d_,0,
			neworder_size_*sizeof(GACCO_neworder_result),copy_stream_));
		CUDA_CHECK(cudaMemsetAsync(payment_results_d_,0,
			payment_size_*sizeof(GACCO_payment_result),copy_stream_));
		tbl_warehouse_access_table_h_->num_accesses = 0;
		CUDA_CHECK(cudaMemsetAsync(tbl_warehouse_access_table_h_->object_ids,0xff,
			batch_size_*sizeof(uint32_t),copy_stream_));
		CUDA_CHECK(cudaMemsetAsync(tbl_warehouse_access_table_h_->txn_ids,0xff,
			batch_size_*sizeof(uint32_t),copy_stream_));
		CUDA_CHECK(cudaMemsetAsync(tbl_warehouse_access_table_h_->object_ids_out,0xff,
			batch_size_*sizeof(uint32_t),copy_stream_));
		CUDA_CHECK(cudaMemsetAsync(tbl_warehouse_access_table_h_->txn_ids_out,0xff,
			batch_size_*sizeof(uint32_t),copy_stream_));
		CUDA_CHECK(cudaMemcpyAsync(tbl_warehouse_access_table_d_,tbl_warehouse_access_table_h_,
			sizeof(GACCO_Access_Table),cudaMemcpyHostToDevice,copy_stream_));
		tbl_district_access_table_h_->num_accesses = 0;
		CUDA_CHECK(cudaMemsetAsync(tbl_district_access_table_h_->object_ids,0xff,
			batch_size_*sizeof(uint32_t),copy_stream_));
		CUDA_CHECK(cudaMemsetAsync(tbl_district_access_table_h_->txn_ids,0xff,
			batch_size_*sizeof(uint32_t),copy_stream_));
		CUDA_CHECK(cudaMemsetAsync(tbl_district_access_table_h_->object_ids_out,0xff,
			batch_size_*sizeof(uint32_t),copy_stream_));
		CUDA_CHECK(cudaMemsetAsync(tbl_district_access_table_h_->txn_ids_out,0xff,
			batch_size_*sizeof(uint32_t),copy_stream_));
		CUDA_CHECK(cudaMemcpyAsync(tbl_district_access_table_d_,tbl_district_access_table_h_,
			sizeof(GACCO_Access_Table),cudaMemcpyHostToDevice,copy_stream_));
		tbl_customer_access_table_h_->num_accesses = 0;
		CUDA_CHECK(cudaMemsetAsync(tbl_customer_access_table_h_->object_ids,0xff,
			batch_size_*sizeof(uint32_t),copy_stream_));
		CUDA_CHECK(cudaMemsetAsync(tbl_customer_access_table_h_->txn_ids,0xff,
			batch_size_*sizeof(uint32_t),copy_stream_));
		CUDA_CHECK(cudaMemsetAsync(tbl_customer_access_table_h_->object_ids_out,0xff,
			batch_size_*sizeof(uint32_t),copy_stream_));
		CUDA_CHECK(cudaMemsetAsync(tbl_customer_access_table_h_->txn_ids_out,0xff,
			batch_size_*sizeof(uint32_t),copy_stream_));
		CUDA_CHECK(cudaMemcpyAsync(tbl_customer_access_table_d_,tbl_customer_access_table_h_,
			sizeof(GACCO_Access_Table),cudaMemcpyHostToDevice,copy_stream_));
		tbl_stock_access_table_h_->num_accesses = 0;
		CUDA_CHECK(cudaMemsetAsync(tbl_stock_access_table_h_->object_ids,0xff,
			MAX_OL_CNT*neworder_size_*sizeof(uint32_t),copy_stream_));
		CUDA_CHECK(cudaMemsetAsync(tbl_stock_access_table_h_->txn_ids,0xff,
			MAX_OL_CNT*neworder_size_*sizeof(uint32_t),copy_stream_));
		CUDA_CHECK(cudaMemsetAsync(tbl_stock_access_table_h_->object_ids_out,0xff,
			MAX_OL_CNT*neworder_size_*sizeof(uint32_t),copy_stream_));
		CUDA_CHECK(cudaMemsetAsync(tbl_stock_access_table_h_->txn_ids_out,0xff,
			MAX_OL_CNT*neworder_size_*sizeof(uint32_t),copy_stream_));
		CUDA_CHECK(cudaMemcpyAsync(tbl_stock_access_table_d_,tbl_stock_access_table_h_,
			sizeof(GACCO_Access_Table),cudaMemcpyHostToDevice,copy_stream_));

		CUDA_CHECK(cudaMemsetAsync(tbl_warehouse_auxiliary_table_h_->hist,0,
			tbl_warehouse_size_*sizeof(uint32_t),copy_stream_));
		CUDA_CHECK(cudaMemsetAsync(tbl_warehouse_auxiliary_table_h_->offset,0,
			tbl_warehouse_size_*sizeof(uint32_t),copy_stream_));
		CUDA_CHECK(cudaMemsetAsync(tbl_district_auxiliary_table_h_->hist,0,
			tbl_district_size_*sizeof(uint32_t),copy_stream_));
		CUDA_CHECK(cudaMemsetAsync(tbl_district_auxiliary_table_h_->offset,0,
			tbl_district_size_*sizeof(uint32_t),copy_stream_));
		CUDA_CHECK(cudaMemsetAsync(tbl_customer_auxiliary_table_h_->hist,0,
			tbl_customer_size_*sizeof(uint32_t),copy_stream_));
		CUDA_CHECK(cudaMemsetAsync(tbl_customer_auxiliary_table_h_->offset,0,
			tbl_customer_size_*sizeof(uint32_t),copy_stream_));
		CUDA_CHECK(cudaMemsetAsync(tbl_stock_auxiliary_table_h_->hist,0,
			tbl_stock_size_*sizeof(uint32_t),copy_stream_));
		CUDA_CHECK(cudaMemsetAsync(tbl_stock_auxiliary_table_h_->offset,0,
			tbl_stock_size_*sizeof(uint32_t),copy_stream_));
	} else if (config_.benchmark == YCSB) {
		CUDA_CHECK(cudaMemsetAsync(tbl_ycsb_access_table_h_->object_ids,0xff,
			batch_size_*YCSB_REQ_PER_TXN*sizeof(uint32_t),copy_stream_));
		CUDA_CHECK(cudaMemsetAsync(tbl_ycsb_access_table_h_->txn_ids,0xff,
			batch_size_*YCSB_REQ_PER_TXN*sizeof(uint32_t),copy_stream_));
		CUDA_CHECK(cudaMemsetAsync(tbl_ycsb_access_table_h_->object_ids_out,0xff,
			batch_size_*YCSB_REQ_PER_TXN*sizeof(uint32_t),copy_stream_));
		CUDA_CHECK(cudaMemsetAsync(tbl_ycsb_access_table_h_->txn_ids_out,0xff,
			batch_size_*YCSB_REQ_PER_TXN*sizeof(uint32_t),copy_stream_));
		CUDA_CHECK(cudaMemcpyAsync(tbl_ycsb_access_table_d_,tbl_ycsb_access_table_h_,
			sizeof(GACCO_Access_Table),cudaMemcpyHostToDevice,copy_stream_));

		CUDA_CHECK(cudaMemsetAsync(tbl_ycsb_auxiliary_table_h_->hist,0,
			tbl_ycsb_size_*sizeof(uint32_t),copy_stream_));
		CUDA_CHECK(cudaMemsetAsync(tbl_ycsb_auxiliary_table_h_->offset,0,
			tbl_ycsb_size_*sizeof(uint32_t),copy_stream_));
	} else {
	}
}

void GACCOHandle::prepare_neworder_auxiliary() {
	cub::DeviceRadixSort::SortPairs(
		warehouse_sort_temp_storage_, warehouse_sort_temp_storage_bytes_,
		tbl_warehouse_access_table_h_->txn_ids, tbl_warehouse_access_table_h_->txn_ids_out,
		tbl_warehouse_access_table_h_->object_ids, tbl_warehouse_access_table_h_->object_ids_out,
		batch_size_, 0, sizeof(uint32_t) * 8, warehouse_stream_);
	cub::DeviceRadixSort::SortPairs(
		district_sort_temp_storage_, district_sort_temp_storage_bytes_,
		tbl_district_access_table_h_->txn_ids, tbl_district_access_table_h_->txn_ids_out,
		tbl_district_access_table_h_->object_ids, tbl_district_access_table_h_->object_ids_out,
		batch_size_, 0, sizeof(uint32_t) * 8, district_stream_);
	cub::DeviceRadixSort::SortPairs(
		customer_sort_temp_storage_, customer_sort_temp_storage_bytes_,
		tbl_customer_access_table_h_->txn_ids, tbl_customer_access_table_h_->txn_ids_out,
		tbl_customer_access_table_h_->object_ids, tbl_customer_access_table_h_->object_ids_out,
		batch_size_, 0, sizeof(uint32_t) * 8, customer_stream_);
	cub::DeviceRadixSort::SortPairs(
		stock_sort_temp_storage_, stock_sort_temp_storage_bytes_,
		tbl_stock_access_table_h_->txn_ids, tbl_stock_access_table_h_->txn_ids_out,
		tbl_stock_access_table_h_->object_ids, tbl_stock_access_table_h_->object_ids_out,
		MAX_OL_CNT * neworder_size_, 0, sizeof(uint32_t) * 8, stock_stream_);

	cub::DeviceRadixSort::SortPairs(
		warehouse_sort_temp_storage_, warehouse_sort_temp_storage_bytes_,
		tbl_warehouse_access_table_h_->object_ids_out, tbl_warehouse_access_table_h_->object_ids,
		tbl_warehouse_access_table_h_->txn_ids_out, tbl_warehouse_access_table_h_->txn_ids,
		batch_size_, 0, sizeof(uint32_t) * 8, warehouse_stream_);
	cub::DeviceRadixSort::SortPairs(
		district_sort_temp_storage_, district_sort_temp_storage_bytes_,
		tbl_district_access_table_h_->object_ids_out, tbl_district_access_table_h_->object_ids,
		tbl_district_access_table_h_->txn_ids_out, tbl_district_access_table_h_->txn_ids,
		batch_size_, 0, sizeof(uint32_t) * 8, district_stream_);
	cub::DeviceRadixSort::SortPairs(
		customer_sort_temp_storage_, customer_sort_temp_storage_bytes_,
		tbl_customer_access_table_h_->object_ids_out, tbl_customer_access_table_h_->object_ids,
		tbl_customer_access_table_h_->txn_ids_out, tbl_customer_access_table_h_->txn_ids,
		batch_size_, 0, sizeof(uint32_t) * 8, customer_stream_);
	cub::DeviceRadixSort::SortPairs(
		stock_sort_temp_storage_, stock_sort_temp_storage_bytes_,
		tbl_stock_access_table_h_->object_ids_out, tbl_stock_access_table_h_->object_ids,
		tbl_stock_access_table_h_->txn_ids_out, tbl_stock_access_table_h_->txn_ids,
		MAX_OL_CNT * neworder_size_, 0, sizeof(uint32_t) * 8, stock_stream_);

	cub::DeviceScan::ExclusiveScan(
		warehouse_scan_temp_storage_, warehouse_scan_temp_storage_bytes_,
		tbl_warehouse_auxiliary_table_h_->hist, tbl_warehouse_auxiliary_table_h_->offset,
		cub::Sum(), 0, tbl_warehouse_size_, warehouse_stream_);
	cub::DeviceScan::ExclusiveScan(
		district_scan_temp_storage_, district_scan_temp_storage_bytes_,
		tbl_district_auxiliary_table_h_->hist, tbl_district_auxiliary_table_h_->offset,
		cub::Sum(), 0, tbl_district_size_, district_stream_);
	cub::DeviceScan::ExclusiveScan(
		customer_scan_temp_storage_, customer_scan_temp_storage_bytes_,
		tbl_customer_auxiliary_table_h_->hist, tbl_customer_auxiliary_table_h_->offset,
		cub::Sum(), 0, tbl_customer_size_, customer_stream_);
	cub::DeviceScan::ExclusiveScan(
		stock_scan_temp_storage_, stock_scan_temp_storage_bytes_,
		tbl_stock_auxiliary_table_h_->hist, tbl_stock_auxiliary_table_h_->offset,
		cub::Sum(), 0, tbl_stock_size_, stock_stream_);

	init_warehouse_lock<<<(tbl_warehouse_size_ + 255) / 256,256,0,warehouse_stream_>>>(
		neworder_size_, payment_size_,
		neworder_query_d_, payment_query_d_,
		neworder_results_d_, payment_results_d_,
		txn_aux_d_, tbl_warehouse_access_table_d_,
		tbl_warehouse_auxiliary_table_d_, tbl_warehouse_size_);
	init_district_lock<<<(tbl_district_size_ + 255) / 256,256,0,district_stream_>>>(
		neworder_size_, payment_size_,
		neworder_query_d_, payment_query_d_,
		neworder_results_d_, payment_results_d_,
		txn_aux_d_, tbl_district_access_table_d_,
		tbl_district_auxiliary_table_d_, tbl_district_size_);
	init_customer_lock<<<(tbl_customer_size_ + 255) / 256,256,0,customer_stream_>>>(
		neworder_size_, payment_size_,
		neworder_query_d_, payment_query_d_,
		neworder_results_d_, payment_results_d_,
		txn_aux_d_, tbl_customer_access_table_d_,
		tbl_customer_auxiliary_table_d_, tbl_customer_size_);
	init_stock_lock<<<(tbl_stock_size_ + 255) / 256,256,0,stock_stream_>>>(
		neworder_size_, payment_size_,
		neworder_query_d_, payment_query_d_,
		neworder_results_d_, payment_results_d_,
		txn_aux_d_, tbl_stock_access_table_d_,
		tbl_stock_auxiliary_table_d_, tbl_stock_size_);
	CUDA_CHECK(cudaStreamSynchronize(warehouse_stream_));
	CUDA_CHECK(cudaStreamSynchronize(district_stream_));
	CUDA_CHECK(cudaStreamSynchronize(customer_stream_));
	CUDA_CHECK(cudaStreamSynchronize(stock_stream_));
}

void GACCOHandle::prepare_payment_auxiliary() {
	cub::DeviceRadixSort::SortPairs(
		warehouse_sort_temp_storage_, warehouse_sort_temp_storage_bytes_,
		tbl_warehouse_access_table_h_->txn_ids, tbl_warehouse_access_table_h_->txn_ids_out,
		tbl_warehouse_access_table_h_->object_ids, tbl_warehouse_access_table_h_->object_ids_out,
		batch_size_, 0, sizeof(uint32_t) * 8, warehouse_stream_);
	cub::DeviceRadixSort::SortPairs(
		district_sort_temp_storage_, district_sort_temp_storage_bytes_,
		tbl_district_access_table_h_->txn_ids, tbl_district_access_table_h_->txn_ids_out,
		tbl_district_access_table_h_->object_ids, tbl_district_access_table_h_->object_ids_out,
		batch_size_, 0, sizeof(uint32_t) * 8, district_stream_);
	cub::DeviceRadixSort::SortPairs(
		customer_sort_temp_storage_, customer_sort_temp_storage_bytes_,
		tbl_customer_access_table_h_->txn_ids, tbl_customer_access_table_h_->txn_ids_out,
		tbl_customer_access_table_h_->object_ids, tbl_customer_access_table_h_->object_ids_out,
		batch_size_, 0, sizeof(uint32_t) * 8, customer_stream_);
	cub::DeviceRadixSort::SortPairs(
		stock_sort_temp_storage_, stock_sort_temp_storage_bytes_,
		tbl_stock_access_table_h_->txn_ids, tbl_stock_access_table_h_->txn_ids_out,
		tbl_stock_access_table_h_->object_ids, tbl_stock_access_table_h_->object_ids_out,
		MAX_OL_CNT * neworder_size_, 0, sizeof(uint32_t) * 8, stock_stream_);

	cub::DeviceRadixSort::SortPairs(
		warehouse_sort_temp_storage_, warehouse_sort_temp_storage_bytes_,
		tbl_warehouse_access_table_h_->object_ids_out, tbl_warehouse_access_table_h_->object_ids,
		tbl_warehouse_access_table_h_->txn_ids_out, tbl_warehouse_access_table_h_->txn_ids,
		batch_size_, 0, sizeof(uint32_t) * 8, warehouse_stream_);
	cub::DeviceRadixSort::SortPairs(
		district_sort_temp_storage_, district_sort_temp_storage_bytes_,
		tbl_district_access_table_h_->object_ids_out, tbl_district_access_table_h_->object_ids,
		tbl_district_access_table_h_->txn_ids_out, tbl_district_access_table_h_->txn_ids,
		batch_size_, 0, sizeof(uint32_t) * 8, district_stream_);
	cub::DeviceRadixSort::SortPairs(
		customer_sort_temp_storage_, customer_sort_temp_storage_bytes_,
		tbl_customer_access_table_h_->object_ids_out, tbl_customer_access_table_h_->object_ids,
		tbl_customer_access_table_h_->txn_ids_out, tbl_customer_access_table_h_->txn_ids,
		batch_size_, 0, sizeof(uint32_t) * 8, customer_stream_);
	cub::DeviceRadixSort::SortPairs(
		stock_sort_temp_storage_, stock_sort_temp_storage_bytes_,
		tbl_stock_access_table_h_->object_ids_out, tbl_stock_access_table_h_->object_ids,
		tbl_stock_access_table_h_->txn_ids_out, tbl_stock_access_table_h_->txn_ids,
		MAX_OL_CNT * neworder_size_, 0, sizeof(uint32_t) * 8, stock_stream_);

	cub::DeviceScan::ExclusiveScan(
		warehouse_scan_temp_storage_, warehouse_scan_temp_storage_bytes_,
		tbl_warehouse_auxiliary_table_h_->hist, tbl_warehouse_auxiliary_table_h_->offset,
		cub::Sum(), 0, tbl_warehouse_size_, warehouse_stream_);
	cub::DeviceScan::ExclusiveScan(
		district_scan_temp_storage_, district_scan_temp_storage_bytes_,
		tbl_district_auxiliary_table_h_->hist, tbl_district_auxiliary_table_h_->offset,
		cub::Sum(), 0, tbl_district_size_, district_stream_);
	cub::DeviceScan::ExclusiveScan(
		customer_scan_temp_storage_, customer_scan_temp_storage_bytes_,
		tbl_customer_auxiliary_table_h_->hist, tbl_customer_auxiliary_table_h_->offset,
		cub::Sum(), 0, tbl_customer_size_, customer_stream_);
	cub::DeviceScan::ExclusiveScan(
		stock_scan_temp_storage_, stock_scan_temp_storage_bytes_,
		tbl_stock_auxiliary_table_h_->hist, tbl_stock_auxiliary_table_h_->offset,
		cub::Sum(), 0, tbl_stock_size_, stock_stream_);

	init_warehouse_lock<<<(tbl_warehouse_size_ + 255) / 256,256,0,warehouse_stream_>>>(
		neworder_size_, payment_size_,
		neworder_query_d_, payment_query_d_,
		neworder_results_d_, payment_results_d_,
		txn_aux_d_, tbl_warehouse_access_table_d_,
		tbl_warehouse_auxiliary_table_d_, tbl_warehouse_size_);
	init_district_lock<<<(tbl_district_size_ + 255) / 256,256,0,district_stream_>>>(
		neworder_size_, payment_size_,
		neworder_query_d_, payment_query_d_,
		neworder_results_d_, payment_results_d_,
		txn_aux_d_, tbl_district_access_table_d_,
		tbl_district_auxiliary_table_d_, tbl_district_size_);
	init_customer_lock<<<(tbl_customer_size_ + 255) / 256,256,0,customer_stream_>>>(
		neworder_size_, payment_size_,
		neworder_query_d_, payment_query_d_,
		neworder_results_d_, payment_results_d_,
		txn_aux_d_, tbl_customer_access_table_d_,
		tbl_customer_auxiliary_table_d_, tbl_customer_size_);
	init_stock_lock<<<(tbl_stock_size_ + 255) / 256,256,0,stock_stream_>>>(
		neworder_size_, payment_size_,
		neworder_query_d_, payment_query_d_,
		neworder_results_d_, payment_results_d_,
		txn_aux_d_, tbl_stock_access_table_d_,
		tbl_stock_auxiliary_table_d_, tbl_stock_size_);
	CUDA_CHECK(cudaStreamSynchronize(warehouse_stream_));
	CUDA_CHECK(cudaStreamSynchronize(district_stream_));
	CUDA_CHECK(cudaStreamSynchronize(customer_stream_));
	CUDA_CHECK(cudaStreamSynchronize(stock_stream_));
}

void GACCOHandle::prepare_ycsb_auxiliary() {
	cub::DeviceRadixSort::SortPairs(
		ycsb_sort_temp_storage_, ycsb_sort_temp_storage_bytes_,
		tbl_ycsb_access_table_h_->txn_ids, tbl_ycsb_access_table_h_->txn_ids_out,
		tbl_ycsb_access_table_h_->object_ids, tbl_ycsb_access_table_h_->object_ids_out,
		batch_size_ * YCSB_REQ_PER_TXN, 0, sizeof(uint32_t) * 8, ycsb_stream_);
	cub::DeviceRadixSort::SortPairs(
		ycsb_sort_temp_storage_, ycsb_sort_temp_storage_bytes_,
		tbl_ycsb_access_table_h_->object_ids_out, tbl_ycsb_access_table_h_->object_ids,
		tbl_ycsb_access_table_h_->txn_ids_out, tbl_ycsb_access_table_h_->txn_ids,
		batch_size_ * YCSB_REQ_PER_TXN, 0, sizeof(uint32_t) * 8, ycsb_stream_);
	cub::DeviceScan::ExclusiveScan(
		ycsb_scan_temp_storage_, ycsb_scan_temp_storage_bytes_,
		tbl_ycsb_auxiliary_table_h_->hist, tbl_ycsb_auxiliary_table_h_->offset,
		cub::Sum(), 0, tbl_ycsb_size_, ycsb_stream_);
	init_ycsb_lock<<<(tbl_ycsb_size_ + 255) / 256,256,0,ycsb_stream_>>>(
		batch_size_ * YCSB_REQ_PER_TXN, ycsb_query_d_, ycsb_results_d_,
		txn_aux_d_, tbl_ycsb_access_table_d_,
		tbl_ycsb_auxiliary_table_d_, tbl_ycsb_size_);
	CUDA_CHECK(cudaStreamSynchronize(ycsb_stream_));
}


__global__ void prepare_neworder_kernel(
	int neworder_cnt, int payment_cnt,
	TPCC_Neworder_query *neworder_query,
	TPCC_Payment_query *payment_query,
	GACCO_neworder_result *neworder_result,
	GACCO_payment_result *payment_result,
	GACCO_Txn_Aux *txn_aux,
	GACCO_Access_Table *tbl_warehouse_record, GACCO_Access_Table *tbl_district_record,
	GACCO_Access_Table *tbl_customer_record, GACCO_Access_Table *tbl_history_record,
	GACCO_Access_Table *tbl_neworder_record, GACCO_Access_Table *tbl_order_record,
	GACCO_Access_Table *tbl_orderline_record, GACCO_Access_Table *tbl_stock_record,
	GACCO_Access_Table *tbl_item_record,
	GACCO_Auxiliary_Table *tbl_warehouse_auxiliary, GACCO_Auxiliary_Table *tbl_district_auxiliary,
	GACCO_Auxiliary_Table *tbl_customer_auxiliary, GACCO_Auxiliary_Table *tbl_history_auxiliary,
	GACCO_Auxiliary_Table *tbl_neworder_auxiliary, GACCO_Auxiliary_Table *tbl_order_auxiliary,
	GACCO_Auxiliary_Table *tbl_orderline_auxiliary, GACCO_Auxiliary_Table *tbl_stock_auxiliary,
	GACCO_Auxiliary_Table *tbl_item_auxiliary,
	const CUSTOMER_clast_index *customer_clast_index) {
	auto thID = threadIdx.x + blockIdx.x * blockDim.x;
	if (thID < neworder_cnt) {
		cooperative_groups::coalesced_group active = cooperative_groups::coalesced_threads();
		uint32_t offset = 0;
		if (active.thread_rank() == 0) {
			offset = atomicAdd(&tbl_warehouse_record->num_accesses, active.num_threads());
		}
		offset = active.shfl(offset, 0) + active.thread_rank();;
		auto w_id = neworder_query[thID].no_w_id - 1;
		auto txn_id = neworder_query[thID].txn_id;
		tbl_warehouse_record->object_ids[offset] = w_id;
		tbl_warehouse_record->txn_ids[offset] = txn_id;
		atomicAdd(&tbl_warehouse_auxiliary->hist[w_id], 1);

		if (active.thread_rank() == 0) {
			offset = atomicAdd(&tbl_district_record->num_accesses, active.num_threads());
		}
		offset = active.shfl(offset, 0) + active.thread_rank();
		auto d_id = neworder_query[thID].no_d_id - 1;
		tbl_district_record->object_ids[offset] = w_id * DIST_PER_WH + d_id;
		tbl_district_record->txn_ids[offset] = txn_id;
		atomicAdd(&tbl_district_auxiliary->hist[w_id * DIST_PER_WH + d_id], 1);

		if (active.thread_rank() == 0) {
			offset = atomicAdd(&tbl_customer_record->num_accesses, active.num_threads());
		}
		offset = active.shfl(offset, 0) + active.thread_rank();
		auto c_id = neworder_query[thID].no_c_id - 1;
		tbl_customer_record->object_ids[offset] = (w_id * DIST_PER_WH + d_id) * CUST_PER_DIST + c_id;
		tbl_customer_record->txn_ids[offset] = txn_id;
		atomicAdd(&tbl_customer_auxiliary->hist[(w_id * DIST_PER_WH + d_id) * CUST_PER_DIST + c_id], 1);

		auto no_ol_cnt = neworder_query[thID].no_ol_cnt;
		int total_no_ol_cnt = cooperative_groups::exclusive_scan(active, no_ol_cnt,
		                                                         cooperative_groups::plus<uint32_t>());
		if (active.thread_rank() == active.num_threads() - 1) {
			offset = atomicAdd(&tbl_stock_record->num_accesses, total_no_ol_cnt + no_ol_cnt);
		}
		offset = active.shfl(offset, active.num_threads() - 1) + total_no_ol_cnt;
		for (int i = 0; i < no_ol_cnt; ++i) {
			auto s_w_id = neworder_query[thID].no_s_w_id[i] - 1;
			auto s_i_id = neworder_query[thID].no_i_id[i] - 1;
			tbl_stock_record->object_ids[offset + i] = s_w_id * MAX_ITEMS + s_i_id;
			tbl_stock_record->txn_ids[offset + i] = txn_id;
			atomicAdd(&tbl_stock_auxiliary->hist[s_w_id * MAX_ITEMS + s_i_id], 1);
		}
	}
}

__global__ void prepare_payment_kernel(
	int neworder_cnt, int payment_cnt,
	TPCC_Neworder_query *neworder_query,
	TPCC_Payment_query *payment_query,
	GACCO_neworder_result *neworder_result,
	GACCO_payment_result *payment_result,
	GACCO_Txn_Aux *txn_aux,
	GACCO_Access_Table *tbl_warehouse_record, GACCO_Access_Table *tbl_district_record,
	GACCO_Access_Table *tbl_customer_record, GACCO_Access_Table *tbl_history_record,
	GACCO_Access_Table *tbl_neworder_record, GACCO_Access_Table *tbl_order_record,
	GACCO_Access_Table *tbl_orderline_record, GACCO_Access_Table *tbl_stock_record,
	GACCO_Access_Table *tbl_item_record,
	GACCO_Auxiliary_Table *tbl_warehouse_auxiliary, GACCO_Auxiliary_Table *tbl_district_auxiliary,
	GACCO_Auxiliary_Table *tbl_customer_auxiliary, GACCO_Auxiliary_Table *tbl_history_auxiliary,
	GACCO_Auxiliary_Table *tbl_neworder_auxiliary, GACCO_Auxiliary_Table *tbl_order_auxiliary,
	GACCO_Auxiliary_Table *tbl_orderline_auxiliary, GACCO_Auxiliary_Table *tbl_stock_auxiliary,
	GACCO_Auxiliary_Table *tbl_item_auxiliary,
	const CUSTOMER_clast_index *customer_clast_index) {
	auto thID = threadIdx.x + blockIdx.x * blockDim.x;
	if (thID < payment_cnt) {
		cooperative_groups::coalesced_group active = cooperative_groups::coalesced_threads();
		auto w_id = payment_query[thID].p_w_id - 1;
		auto txn_id = payment_query[thID].txn_id;
		uint32_t offset = 0;
		if (active.thread_rank() == 0) {
			offset = atomicAdd(&tbl_warehouse_record->num_accesses, active.num_threads());
		}
		offset = active.shfl(offset, 0) + active.thread_rank();
		tbl_warehouse_record->object_ids[offset] = w_id;
		tbl_warehouse_record->txn_ids[offset] = txn_id;
		atomicAdd(&tbl_warehouse_auxiliary->hist[w_id], 1);

		if (active.thread_rank() == 0) {
			offset = atomicAdd(&tbl_district_record->num_accesses, active.num_threads());
		}
		offset = active.shfl(offset, 0) + active.thread_rank();;
		auto d_id = payment_query[thID].p_d_id - 1;
		tbl_district_record->object_ids[offset] = w_id * DIST_PER_WH + d_id;
		tbl_district_record->txn_ids[offset] = txn_id;
		atomicAdd(&tbl_district_auxiliary->hist[w_id * DIST_PER_WH + d_id], 1);

		if (active.thread_rank() == 0) {
			offset = atomicAdd(&tbl_customer_record->num_accesses, active.num_threads());
		}
		offset = active.shfl(offset, 0) + active.thread_rank();
		auto c_w_id = payment_query[thID].p_c_w_id - 1;
		auto c_d_id = payment_query[thID].p_c_d_id - 1;
		uint32_t c_id = 0;
		if (payment_query[thID].p_by_last_name) {
			c_id = tpcc_payment_customer_find_id(thID, payment_query,
			                                     customer_clast_index) - 1;
		} else {
			c_id = payment_query[thID].p_c_id - 1;
		}
		payment_result[thID].c_id = c_id;
		tbl_customer_record->object_ids[offset] = (c_w_id * DIST_PER_WH + c_d_id) * CUST_PER_DIST + c_id;
		tbl_customer_record->txn_ids[offset] = txn_id;
		atomicAdd(&tbl_customer_auxiliary->hist[(c_w_id * DIST_PER_WH + c_d_id) * CUST_PER_DIST + c_id], 1);
	}
}

__global__ void init_warehouse_lock(
	int neworder_cnt, int payment_cnt,
	TPCC_Neworder_query *neworder_query,
	TPCC_Payment_query *payment_query,
	GACCO_neworder_result *neworder_result,
	GACCO_payment_result *payment_result,
	GACCO_Txn_Aux *txn_aux,
	GACCO_Access_Table *tbl_warehouse_record,
	GACCO_Auxiliary_Table *tbl_warehouse_auxiliary,
	uint32_t tbl_warehouse_size) {
	auto thID = threadIdx.x + blockIdx.x * blockDim.x;
	if (thID < tbl_warehouse_size) {
		if (tbl_warehouse_auxiliary->hist[thID] > 0) {
			auto offset = tbl_warehouse_auxiliary->offset[thID];
			tbl_warehouse_auxiliary->lock[thID] = tbl_warehouse_record->txn_ids[offset];
		} else {
			tbl_warehouse_auxiliary->lock[thID] = 0xffffffff;
		}
	}
}

__global__ void init_district_lock(
	int neworder_cnt, int payment_cnt,
	TPCC_Neworder_query *neworder_query,
	TPCC_Payment_query *payment_query,
	GACCO_neworder_result *neworder_result,
	GACCO_payment_result *payment_result,
	GACCO_Txn_Aux *txn_aux,
	GACCO_Access_Table *tbl_district_record,
	GACCO_Auxiliary_Table *tbl_district_auxiliary,
	uint32_t tbl_district_size) {
	auto thID = threadIdx.x + blockIdx.x * blockDim.x;
	if (thID < tbl_district_size) {
		if (tbl_district_auxiliary->hist[thID] > 0) {
			auto offset = tbl_district_auxiliary->offset[thID];
			tbl_district_auxiliary->lock[thID] = tbl_district_record->txn_ids[offset];
		} else {
			tbl_district_auxiliary->lock[thID] = 0xffffffff;
		}
	}
}

__global__ void init_customer_lock(
	int neworder_cnt, int payment_cnt,
	TPCC_Neworder_query *neworder_query,
	TPCC_Payment_query *payment_query,
	GACCO_neworder_result *neworder_result,
	GACCO_payment_result *payment_result,
	GACCO_Txn_Aux *txn_aux,
	GACCO_Access_Table *tbl_customer_record,
	GACCO_Auxiliary_Table *tbl_customer_auxiliary,
	uint32_t tbl_customer_size) {
	auto thID = threadIdx.x + blockIdx.x * blockDim.x;
	if (thID < tbl_customer_size) {
		if (tbl_customer_auxiliary->hist[thID] > 0) {
			auto offset = tbl_customer_auxiliary->offset[thID];
			tbl_customer_auxiliary->lock[thID] = tbl_customer_record->txn_ids[offset];
		} else {
			tbl_customer_auxiliary->lock[thID] = 0xffffffff;
		}
	}
}

__global__ void init_stock_lock(
	int neworder_cnt, int payment_cnt,
	TPCC_Neworder_query *neworder_query,
	TPCC_Payment_query *payment_query,
	GACCO_neworder_result *neworder_result,
	GACCO_payment_result *payment_result,
	GACCO_Txn_Aux *txn_aux,
	GACCO_Access_Table *tbl_stock_record,
	GACCO_Auxiliary_Table *tbl_stock_auxiliary,
	uint32_t tbl_stock_size) {
	auto thID = threadIdx.x + blockIdx.x * blockDim.x;
	if (thID < tbl_stock_size) {
		if (tbl_stock_auxiliary->hist[thID] > 0) {
			auto offset = tbl_stock_auxiliary->offset[thID];
			tbl_stock_auxiliary->lock[thID] = tbl_stock_record->txn_ids[offset];
		} else {
			tbl_stock_auxiliary->lock[thID] = 0xffffffff;
		}
	}
}

__global__ void exec_neworder_kernel(
	int neworder_cnt, int payment_cnt,
	TPCC_Neworder_query *neworder_query,
	TPCC_Payment_query *payment_query,
	GACCO_neworder_result *neworder_result,
	GACCO_payment_result *payment_result,
	GACCO_Txn_Aux *txn_aux,
	WAREHOUSE_Table *tbl_warehouse, DISTRICT_Table *tbl_district, CUSTOMER_Table *tbl_customer,
	HISTORY_Table *tbl_history, NEWORDER_Table *tbl_neworder, ORDER_Table *tbl_order,
	ORDERLINE_Table *tbl_orderline, STOCK_Table *tbl_stock, ITEM_Table *tbl_item,
	GACCO_Access_Table *tbl_warehouse_record, GACCO_Access_Table *tbl_district_record,
	GACCO_Access_Table *tbl_customer_record, GACCO_Access_Table *tbl_history_record,
	GACCO_Access_Table *tbl_neworder_record, GACCO_Access_Table *tbl_order_record,
	GACCO_Access_Table *tbl_orderline_record, GACCO_Access_Table *tbl_stock_record,
	GACCO_Access_Table *tbl_item_record,
	GACCO_Auxiliary_Table *tbl_warehouse_auxiliary, GACCO_Auxiliary_Table *tbl_district_auxiliary,
	GACCO_Auxiliary_Table *tbl_customer_auxiliary, GACCO_Auxiliary_Table *tbl_history_auxiliary,
	GACCO_Auxiliary_Table *tbl_neworder_auxiliary, GACCO_Auxiliary_Table *tbl_order_auxiliary,
	GACCO_Auxiliary_Table *tbl_orderline_auxiliary, GACCO_Auxiliary_Table *tbl_stock_auxiliary,
	GACCO_Auxiliary_Table *tbl_item_auxiliary) {
	auto thID = threadIdx.x + blockIdx.x * blockDim.x;
	auto laneID = threadIdx.x & 31;
	auto warpID = thID >> 5;
	if (warpID < neworder_cnt && laneID == 0) {
		auto txn_id = neworder_query[warpID].txn_id;
		auto w_id = neworder_query[warpID].no_w_id - 1;
		auto idx = w_id;
		bool done = false;
		int spin = 0;
		while (!done) {
			volatile uint32_t current_lock = tbl_warehouse_auxiliary->lock[idx];
			if (current_lock == txn_id) {
				auto cur = atomicAdd(&tbl_warehouse_auxiliary->offset[idx], 1);
				// A. 执行业务逻辑 (临界区)
				volatile auto w_tax = tbl_warehouse[idx].W_TAX;

				// B. 释放锁 (Advance Lock)
				auto next_offset = cur + 1;
				uint32_t next_owner = 0xFFFFFFFF;
				if (next_offset < tbl_warehouse_record->num_accesses &&
				    tbl_warehouse_record->object_ids[next_offset] == idx) {
					next_owner = tbl_warehouse_record->txn_ids[next_offset];
				}
				atomicExch(&tbl_warehouse_auxiliary->lock[idx], next_owner);
				// C. 标记完成，退出当前循环
				done = true;
			}
			if (++spin > GACCO_FALLBACK) {
				// 记录错误、标记 abort、或者直接 break
				break;
			}
		}

		done = false;
		spin = 0;
		auto d_id = neworder_query[warpID].no_d_id - 1;
		idx = w_id * DIST_PER_WH + d_id;
		while (!done) {
			volatile uint32_t current_lock = tbl_district_auxiliary->lock[idx];
			if (current_lock == txn_id) {
				auto cur = atomicAdd(&tbl_district_auxiliary->offset[idx], 1);
				// A. 执行业务逻辑 (临界区)
				volatile auto d_tax = tbl_district[idx].D_TAX;

				// B. 释放锁 (Advance Lock)
				auto next_offset = cur + 1;
				uint32_t next_owner = 0xFFFFFFFF;
				if (next_offset < tbl_district_record->num_accesses &&
				    tbl_district_record->object_ids[next_offset] == idx) {
					next_owner = tbl_district_record->txn_ids[next_offset];
				}
				atomicExch(&tbl_district_auxiliary->lock[idx], next_owner);

				// C. 标记完成，退出当前循环
				done = true;
			}
			if (++spin > GACCO_FALLBACK) {
				// 记录错误、标记 abort、或者直接 break
				break;
			}
		}

		done = false;
		spin = 0;
		auto c_id = neworder_query[warpID].no_c_id - 1;
		idx = w_id * DIST_PER_WH * CUST_PER_DIST + d_id * CUST_PER_DIST + c_id;
		while (!done) {
			volatile auto current_lock = tbl_customer_auxiliary->lock[idx];
			if (current_lock == txn_id) {
				// A. 执行业务逻辑 (临界区)
				auto cur = atomicAdd(&tbl_customer_auxiliary->offset[idx], 1);

				volatile auto c_credit = tbl_customer[idx].C_CREDIT;

				// B. 释放锁 (Advance Lock)
				auto next_offset = cur + 1;
				uint32_t next_owner = 0xFFFFFFFF;
				if (next_offset < tbl_customer_record->num_accesses &&
				    tbl_customer_record->object_ids[next_offset] == idx) {
					next_owner = tbl_customer_record->txn_ids[next_offset];
				}
				atomicExch(&tbl_customer_auxiliary->lock[idx], next_owner);

				// C. 标记完成，退出当前循环
				done = true;
			}
			if (++spin > GACCO_FALLBACK) {
				// 记录错误、标记 abort、或者直接 break
				break;
			}
		}
	}

	// warpID = thID >> 5;
	if (warpID < neworder_cnt) {
		bool done = false;
		int spin = 0;
		auto txn_id = neworder_query[warpID].txn_id;
		auto w_id = neworder_query[warpID].no_w_id - 1;
		for (int i = laneID; i < neworder_query[warpID].no_ol_cnt; i += 32) {
			done = false;
			spin = 0;
			auto s_w_id = neworder_query[warpID].no_s_w_id[i] - 1;
			auto s_i_id = neworder_query[warpID].no_i_id[i] - 1;
			auto idx = s_w_id * MAX_ITEMS + s_i_id;
			while (!done) {
				volatile auto current_lock = tbl_stock_auxiliary->lock[idx];
				if (current_lock == txn_id) {
					// A. 执行业务逻辑 (临界区)
					auto cur = atomicAdd(&tbl_stock_auxiliary->offset[idx], 1);

					tbl_stock[idx].S_QUANTITY -= neworder_query[warpID].no_qty[i];
					tbl_stock[idx].S_YTD *= tbl_item[s_i_id].I_PRICE * neworder_query[warpID].no_qty[i];
					tbl_stock[idx].S_ORDER_CNT += 1;
					tbl_stock[idx].S_REMOTE_CNT = s_w_id == w_id ? 0 : 1;

					// B. 释放锁 (Advance Lock)
					auto next_offset = cur + 1;
					uint32_t next_owner = 0xFFFFFFFF;
					if (next_offset < tbl_stock_record->num_accesses &&
					    tbl_stock_record->object_ids[next_offset] == idx) {
						next_owner = tbl_stock_record->txn_ids[next_offset];
					}
					atomicExch(&tbl_stock_auxiliary->lock[idx], next_owner);
					// C. 标记完成，退出当前循环
					done = true;
				}
				if (++spin > GACCO_FALLBACK) {
					// 记录错误、标记 abort、或者直接 break
					break;
				}
			}
		}
	}
}

__global__ void exec_neworder_warehouse_kernel(
	int neworder_cnt, int payment_cnt,
	TPCC_Neworder_query *neworder_query,
	TPCC_Payment_query *payment_query,
	GACCO_neworder_result *neworder_result,
	GACCO_payment_result *payment_result,
	GACCO_Txn_Aux *txn_aux,
	WAREHOUSE_Table *tbl_warehouse,
	GACCO_Access_Table *tbl_warehouse_record,
	GACCO_Auxiliary_Table *tbl_warehouse_auxiliary) {
}

__global__ void exec_neworder_district_kernel(
	int neworder_cnt, int payment_cnt,
	TPCC_Neworder_query *neworder_query,
	TPCC_Payment_query *payment_query,
	GACCO_neworder_result *neworder_result,
	GACCO_payment_result *payment_result,
	GACCO_Txn_Aux *txn_aux,
	DISTRICT_Table *tbl_district,
	GACCO_Access_Table *tbl_district_record,
	GACCO_Auxiliary_Table *tbl_district_auxiliary) {
}

__global__ void exec_neworder_customer_kernel(
	int neworder_cnt, int payment_cnt,
	TPCC_Neworder_query *neworder_query,
	TPCC_Payment_query *payment_query,
	GACCO_neworder_result *neworder_result,
	GACCO_payment_result *payment_result,
	GACCO_Txn_Aux *txn_aux,
	CUSTOMER_Table *tbl_customer,
	GACCO_Access_Table *tbl_customer_record,
	GACCO_Auxiliary_Table *tbl_customer_auxiliary) {
}

__global__ void exec_neworder_stock_kernel(
	int neworder_cnt, int payment_cnt,
	TPCC_Neworder_query *neworder_query,
	TPCC_Payment_query *payment_query,
	GACCO_neworder_result *neworder_result,
	GACCO_payment_result *payment_result,
	GACCO_Txn_Aux *txn_aux,
	STOCK_Table *tbl_stock, ITEM_Table *tbl_item,
	GACCO_Access_Table *tbl_stock_record, GACCO_Access_Table *tbl_item_record,
	GACCO_Auxiliary_Table *tbl_stock_auxiliary, GACCO_Auxiliary_Table *tbl_item_auxiliary) {
}


__global__ void exec_payment_kernel(
	int neworder_cnt, int payment_cnt,
	TPCC_Neworder_query *neworder_query,
	TPCC_Payment_query *payment_query,
	GACCO_neworder_result *neworder_result,
	GACCO_payment_result *payment_result,
	GACCO_Txn_Aux *txn_aux,
	WAREHOUSE_Table *tbl_warehouse, DISTRICT_Table *tbl_district, CUSTOMER_Table *tbl_customer,
	HISTORY_Table *tbl_history, NEWORDER_Table *tbl_neworder, ORDER_Table *tbl_order,
	ORDERLINE_Table *tbl_orderline, STOCK_Table *tbl_stock, ITEM_Table *tbl_item,
	GACCO_Access_Table *tbl_warehouse_record, GACCO_Access_Table *tbl_district_record,
	GACCO_Access_Table *tbl_customer_record, GACCO_Access_Table *tbl_history_record,
	GACCO_Access_Table *tbl_neworder_record, GACCO_Access_Table *tbl_order_record,
	GACCO_Access_Table *tbl_orderline_record, GACCO_Access_Table *tbl_stock_record,
	GACCO_Access_Table *tbl_item_record,
	GACCO_Auxiliary_Table *tbl_warehouse_auxiliary, GACCO_Auxiliary_Table *tbl_district_auxiliary,
	GACCO_Auxiliary_Table *tbl_customer_auxiliary, GACCO_Auxiliary_Table *tbl_history_auxiliary,
	GACCO_Auxiliary_Table *tbl_neworder_auxiliary, GACCO_Auxiliary_Table *tbl_order_auxiliary,
	GACCO_Auxiliary_Table *tbl_orderline_auxiliary, GACCO_Auxiliary_Table *tbl_stock_auxiliary,
	GACCO_Auxiliary_Table *tbl_item_auxiliary) {
	auto thID = threadIdx.x + blockIdx.x * blockDim.x;
	auto laneID = threadIdx.x & 31;
	auto warpID = thID >> 5;
	if (warpID < payment_cnt && laneID == 0) {
		// && laneID == 0
		auto txn_id = payment_query[warpID].txn_id;
		auto w_id = payment_query[warpID].p_w_id - 1;
		auto idx = w_id;
		bool done = false;
		int spin = 0;
		while (!done) {
			volatile auto current_lock = tbl_warehouse_auxiliary->lock[idx];
			if (current_lock == txn_id) {
				// A. 执行业务逻辑 (临界区)
				auto cur = atomicAdd(&tbl_warehouse_auxiliary->offset[idx], 1);

				tbl_warehouse[idx].W_YTD += payment_query[warpID].p_h_amount;

				// B. 释放锁 (Advance Lock)
				auto next_offset = cur + 1;
				uint32_t next_owner = 0xFFFFFFFF;
				if (next_offset < tbl_warehouse_record->num_accesses &&
				    tbl_warehouse_record->object_ids[next_offset] == idx) {
					next_owner = tbl_warehouse_record->txn_ids[next_offset];
				}
				atomicExch(&tbl_warehouse_auxiliary->lock[idx], next_owner);

				// C. 标记完成，退出当前循环
				done = true;
			}
			if (++spin > GACCO_FALLBACK) {
				// 记录错误、标记 abort、或者直接 break
				break;
			}
		}

		done = false;
		spin = 0;
		auto d_id = payment_query[warpID].p_d_id - 1;
		idx = w_id * DIST_PER_WH + d_id;
		while (!done) {
			volatile auto current_lock = tbl_district_auxiliary->lock[idx];
			if (current_lock == txn_id) {
				// A. 执行业务逻辑 (临界区)
				auto cur = atomicAdd(&tbl_district_auxiliary->offset[idx], 1);

				tbl_district[idx].D_YTD += payment_query[warpID].p_h_amount;

				// B. 释放锁 (Advance Lock)
				auto next_offset = cur + 1;
				uint32_t next_owner = 0xFFFFFFFF;
				if (next_offset < tbl_district_record->num_accesses &&
				    tbl_district_record->object_ids[next_offset] == idx) {
					next_owner = tbl_district_record->txn_ids[next_offset];
				}
				atomicExch(&tbl_district_auxiliary->lock[idx], next_owner);
				// C. 标记完成，退出当前循环
				done = true;
			}
			if (++spin > GACCO_FALLBACK) {
				// 记录错误、标记 abort、或者直接 break
				break;
			}
		}

		done = false;
		spin = 0;
		uint32_t c_id = 0;
		if (!payment_query[warpID].p_by_last_name) {
			c_id = payment_query[warpID].p_c_id - 1;
		} else {
			c_id = payment_result[warpID].c_id;
		}
		auto c_w_id = payment_query[warpID].p_c_w_id - 1;
		auto c_d_id = payment_query[warpID].p_c_d_id - 1;
		idx = c_w_id * DIST_PER_WH * CUST_PER_DIST + c_d_id * CUST_PER_DIST + c_id;
		while (!done) {
			volatile auto current_lock = tbl_customer_auxiliary->lock[idx];
			if (current_lock == txn_id) {
				// A. 执行业务逻辑 (临界区)
				auto cur = atomicAdd(&tbl_customer_auxiliary->offset[idx], 1);

				tbl_customer[idx].C_BALANCE -= payment_query[warpID].p_h_amount;
				tbl_customer[idx].C_YTD_PAYMENT += payment_query[warpID].p_h_amount;
				tbl_customer[idx].C_PAYMENT_CNT += 1;

				// B. 释放锁 (Advance Lock)
				auto next_offset = cur + 1;
				uint32_t next_owner = 0xFFFFFFFF;
				if (next_offset < tbl_customer_record->num_accesses &&
				    tbl_customer_record->object_ids[next_offset] == idx) {
					next_owner = tbl_customer_record->txn_ids[next_offset];
				}
				atomicExch(&tbl_customer_auxiliary->lock[idx], next_owner);
				// C. 标记完成，退出当前循环
				done = true;
			}
			if (++spin > GACCO_FALLBACK) {
				// 记录错误、标记 abort、或者直接 break
				break;
			}
		}
	}
}

__global__ void exec_payment_warehouse_kernel(
	int neworder_cnt, int payment_cnt,
	TPCC_Neworder_query *neworder_query,
	TPCC_Payment_query *payment_query,
	GACCO_neworder_result *neworder_result,
	GACCO_payment_result *payment_result,
	GACCO_Txn_Aux *txn_aux,
	WAREHOUSE_Table *tbl_warehouse,
	GACCO_Access_Table *tbl_warehouse_record,
	GACCO_Auxiliary_Table *tbl_warehouse_auxiliary) {
}

__global__ void exec_payment_district_kernel(
	int neworder_cnt, int payment_cnt,
	TPCC_Neworder_query *neworder_query,
	TPCC_Payment_query *payment_query,
	GACCO_neworder_result *neworder_result,
	GACCO_payment_result *payment_result,
	GACCO_Txn_Aux *txn_aux,
	DISTRICT_Table *tbl_district,
	GACCO_Access_Table *tbl_district_record,
	GACCO_Auxiliary_Table *tbl_district_auxiliary) {
}

__global__ void exec_payment_customer_kernel(
	int neworder_cnt, int payment_cnt,
	TPCC_Neworder_query *neworder_query,
	TPCC_Payment_query *payment_query,
	GACCO_neworder_result *neworder_result,
	GACCO_payment_result *payment_result,
	GACCO_Txn_Aux *txn_aux,
	CUSTOMER_Table *tbl_customer,
	GACCO_Access_Table *tbl_customer_record,
	GACCO_Auxiliary_Table *tbl_customer_auxiliary) {
}

__global__ void prepare_ycsb_kernel(
	uint32_t batch_size,
	YCSB_query *ycsb_query,
	GACCO_ycsb_result *ycsb_result,
	GACCO_Txn_Aux *txn_aux,
	YCSB_Table *tbl_ycsb,
	GACCO_Access_Table *tbl_ycsb_record,
	GACCO_Auxiliary_Table *tbl_ycsb_auxiliary) {
	auto thID = threadIdx.x + blockIdx.x * blockDim.x;
	if (thID < batch_size) {
		// 1. 初始化协作组，用于高效计算全局偏移量
		cooperative_groups::coalesced_group active = cooperative_groups::coalesced_threads();

		uint32_t offset = 0;

		// 2. 计算当前 warp/组 的起始偏移量
		// 只需要由 rank 0 的线程执行一次原子加，然后广播给组内其他线程
		if (active.thread_rank() == 0) {
			offset = atomicAdd(&tbl_ycsb_record->num_accesses, active.num_threads() * YCSB_REQ_PER_TXN);
		}
		// 广播基准偏移量，并加上当前线程的局部偏移
		offset = active.shfl(offset, 0) + active.thread_rank() * YCSB_REQ_PER_TXN;

		auto txn_id = ycsb_query[thID].txn_id;

		// 3. 遍历事务中的每个请求，填充访问表和辅助表
#pragma unroll
		for (int i = 0; i < YCSB_REQ_PER_TXN; ++i) {
			auto key = ycsb_query[thID].requests[i].key;

			// 填充 Access Table (用于后续排序和依赖检查)
			tbl_ycsb_record->object_ids[offset + i] = key;
			tbl_ycsb_record->txn_ids[offset + i] = txn_id;

			// 更新直方图 (Histogram)，统计每个 Key 被访问的次数
			// 这是 GACCO 算法构建依赖链的关键步骤
			atomicAdd(&tbl_ycsb_auxiliary->hist[key], 1);
		}
	}
}

__global__ void init_ycsb_lock(
	uint32_t batch_size,
	YCSB_query *ycsb_query,
	GACCO_ycsb_result *ycsb_result,
	GACCO_Txn_Aux *txn_aux,
	GACCO_Access_Table *tbl_ycsb_record,
	GACCO_Auxiliary_Table *tbl_ycsb_auxiliary,
	uint32_t tbl_ycsb_size) {
	auto thID = threadIdx.x + blockIdx.x * blockDim.x;
	// 遍历所有数据项 (Key)，初始化锁
	if (thID < tbl_ycsb_size) {
		if (tbl_ycsb_auxiliary->hist[thID] > 0) {
			// offset 数组已通过 ExclusiveScan 计算完毕，指向该 Key 在 Access Table 中的起始位置
			auto offset = tbl_ycsb_auxiliary->offset[thID];
			// 将锁的所有者初始化为第一个访问该 Key 的事务 ID
			tbl_ycsb_auxiliary->lock[thID] = tbl_ycsb_record->txn_ids[offset];
		} else {
			// 如果未被访问，将锁设置为无效值 (例如 0xFFFFFFFF)
			tbl_ycsb_auxiliary->lock[thID] = 0xFFFFFFFF;
		}
	}
}

__global__ void exec_ycsb_kernel(
	uint32_t batch_size,
	YCSB_query *ycsb_query,
	GACCO_ycsb_result *ycsb_result,
	GACCO_Txn_Aux *txn_aux,
	YCSB_Table *tbl_ycsb,
	GACCO_Access_Table *tbl_ycsb_record,
	GACCO_Auxiliary_Table *tbl_ycsb_auxiliary) {
	// [修改] 直接计算全局线程 ID，每个线程处理一个事务
	auto thID = threadIdx.x + blockIdx.x * blockDim.x;
	auto laneID = threadIdx.x & 31;
	auto warpID = thID >> 5;
	if (warpID < batch_size && laneID == 0) {
		auto txn_id = ycsb_query[warpID].txn_id;

#pragma unroll
		for (int i = 0; i < YCSB_REQ_PER_TXN; ++i) {
			auto key = ycsb_query[warpID].requests[i].key;
			auto op = ycsb_query[warpID].requests[i].op;

			bool done = false;
			// 自旋等待锁
			while (!done) {
				volatile uint32_t current_lock = tbl_ycsb_auxiliary->lock[key];
				// 检查当前锁是否属于本事务
				if (current_lock == txn_id) {
					// 1. 进入临界区，增加 Offset
					auto cur = atomicAdd(&tbl_ycsb_auxiliary->offset[key], 1);

					// // 2. 执行实际的读写操作 (模拟)
					if (op == YCSB_OP::UPDATE) {
						tbl_ycsb[key].txn_id = txn_id;
					}

					auto next_offset = cur + 1;
					uint32_t next_owner = 0xFFFFFFFF;
					if (next_offset < tbl_ycsb_record->num_accesses &&
					    tbl_ycsb_record->object_ids[next_offset] == key) {
						next_owner = tbl_ycsb_record->txn_ids[next_offset];
					}
					atomicExch(&tbl_ycsb_auxiliary->lock[key], next_owner);
					done = true;
				}
			}
		}
	}
}

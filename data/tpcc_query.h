#pragma once

#ifndef TPCC_QUERY_H
#define TPCC_QUERY_H

#include "basic_query.h"
#include "tpcc_config.h"

struct alignas(16) TPCC_Neworder_query {
	BasicInfo info;
	uint32_t no_w_id; // 仓库ID
	uint32_t no_d_id; // 区域ID
	uint32_t no_c_id; // 客户ID
	uint32_t no_o_id; // 订单ID
	uint32_t no_ol_cnt; // 订单行数
	uint32_t no_i_id[MAX_OL_CNT]; // 商品ID数组
	uint32_t no_s_w_id[MAX_OL_CNT]; // 供应仓库ID数组
	uint32_t no_qty[MAX_OL_CNT]; // 数量数组
	bool no_all_local; // 是否全部本地
	uint32_t txn_id;
};

struct alignas(16) TPCC_Payment_query {
	BasicInfo info;
	uint32_t p_w_id; // 仓库ID
	uint32_t p_d_id; // 区域ID
	uint32_t p_c_id; // 客户ID
	uint32_t p_c_w_id; // 客户仓库ID
	uint32_t p_c_d_id; // 客户区域ID
	double p_h_amount; // 支付金额
	bool p_by_last_name; // 是否通过姓名查找
	char p_c_last[16]; // 客户姓氏
	uint32_t p_c_last_int;
	uint32_t txn_id;
};

#endif //TPCC_QUERY_H

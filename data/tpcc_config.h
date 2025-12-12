#pragma once

#ifndef TPCC_CONFIG_H
#define TPCC_CONFIG_H

#include <cstdint>
#include <string>
#include "basic_config.h"

enum class TPCC_SCHEMA {
	WAREHOUSE,
	DISTRICT,
	CUSTOMER,
	HISTORY,
	NEWORDER,
	ORDER,
	ORDERLINE,
	ITEM,
	STOCK
};

enum class TPCC_OP {
	NEWORDER,
	PAYMENT,
	ORDER_STATUS,
	DELIVERY,
	STOCK_LEVEL
};

// #define NUM_WH 4 // 仓库数量
#define DIST_PER_WH 10 // 每个仓库的区域数
#define CUST_PER_DIST 3000 // 每个区域的客户数
#define OL_PER_DIST 45000 // 每个区域的订单行数
#define MAX_ITEMS 100000 // 商品总数
#define PERC_PAYMENT 0.5 // 支付比例

const int MAX_OL_CNT = 15; // 最大订单行数
const int MIN_OL_CNT = 5; // 最小订单行数

#endif //TPCC_CONFIG_H

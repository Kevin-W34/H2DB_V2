#pragma once

#ifndef TPCC_SCHEMA_H
#define TPCC_SCHEMA_H

#include "basic_schema.h"
#include "tpcc_config.h"

struct alignas(16) WAREHOUSE_Table {
	uint64_t W_ID;
	char W_NAME[10];
	char W_STREET_1[20];
	char W_STREET_2[20];
	char W_CITY[20];
	char W_STATE[2];
	char W_ZIP[9];
	double W_TAX;
	double W_YTD;
};

struct alignas(16) DISTRICT_Table {
	uint64_t D_ID;
	uint64_t D_W_ID;
	char D_NAME[10];
	char D_STREET_1[20];
	char D_STREET_2[20];
	char D_CITY[20];
	char D_STATE[2];
	char D_ZIP[9];
	double D_TAX;
	double D_YTD;
	uint64_t D_NEXT_O_ID;
};

struct alignas(16) CUSTOMER_Table {
	uint64_t C_ID;
	uint64_t C_D_ID;
	uint64_t C_W_ID;
	char C_FIRST[16];
	char C_MIDDLE[2];
	char C_LAST[16];
	int C_LAST_int;
	char C_STREET_1[20];
	char C_STREET_2[20];
	char C_CITY[20];
	char C_STATE[2];
	char C_ZIP[9];
	char C_PHONE[16];
	uint64_t C_SINCE;
	char C_CREDIT[2];
	uint64_t C_CREDIT_LIM;
	uint64_t C_DISCOUNT;
	double C_BALANCE;
	double C_YTD_PAYMENT;
	uint64_t C_PAYMENT_CNT;
	uint64_t C_DELIVERY_CNT;
	char C_DATA[500];
};

struct alignas(16) HISTORY_Table {
	uint64_t H_C_ID;
	uint64_t H_C_D_ID;
	uint64_t H_C_W_ID;
	uint64_t H_D_ID;
	uint64_t H_W_ID;
	uint64_t H_DATE;
	double H_AMOUNT;
	char H_DATA[24];
};

struct alignas(16) NEWORDER_Table {
	uint64_t NO_O_ID;
	uint64_t NO_D_ID;
	uint64_t NO_W_ID;
};

struct alignas(16) ORDER_Table {
	uint64_t O_ID;
	uint64_t O_C_ID;
	uint64_t O_D_ID;
	uint64_t O_W_ID;
	uint64_t O_ENTRY_D;
	uint64_t O_CARRIER_ID;
	uint64_t O_OL_CNT;
	uint64_t O_ALL_LOCAL;
};

struct alignas(16) ORDERLINE_Table {
	uint64_t OL_O_ID;
	uint64_t OL_D_ID;
	uint64_t OL_W_ID;
	uint64_t OL_NUMBER;
	uint64_t OL_I_ID;
	uint64_t OL_SUPPLY_W_ID;
	uint64_t OL_DELIVERY_D;
	uint64_t OL_QUANTITY;
	double OL_AMOUNT;
	uint64_t OL_DIST_INFO;
};

struct alignas(16) STOCK_Table {
	uint64_t S_I_ID;
	uint64_t S_W_ID;
	uint64_t S_QUANTITY;
	char S_DIST_01[24];
	char S_DIST_02[24];
	char S_DIST_03[24];
	char S_DIST_04[24];
	char S_DIST_05[24];
	char S_DIST_06[24];
	char S_DIST_07[24];
	char S_DIST_08[24];
	char S_DIST_09[24];
	char S_DIST_10[24];
	uint64_t S_YTD;
	uint64_t S_ORDER_CNT;
	uint64_t S_REMOTE_CNT;
	char S_DATA[50];
};

struct alignas(16) ITEM_Table {
	uint64_t I_ID;
	uint64_t I_IM_ID;
	char I_NAME[24];
	uint64_t I_PRICE;
	char I_DATA[50];
};

struct alignas(16) CUSTOMER_clast_index {
	int *c_id;
	int *c_last_int;
};

// 辅助宏：生成主键
// 注意：为了满足 GPU 隐式索引，Key 的生成逻辑必须是连续且可计算的
// 假设 Warehouse ID 从 1 开始
inline uint64_t MakeWarehouseKey(uint32_t w_id) { return w_id; }

inline uint64_t MakeDistrictKey(uint32_t w_id, uint32_t d_id) {
	return (uint64_t) w_id * DIST_PER_WH + d_id;
}

// Customer Key: (w_id * 10 + d_id) * 3000 + c_id
inline uint64_t MakeCustomerKey(uint32_t w_id, uint32_t d_id, uint32_t c_id) {
	return ((uint64_t) w_id * DIST_PER_WH + d_id) * CUST_PER_DIST + c_id;
}

inline uint64_t MakeNeworderKey(uint32_t w_id, uint32_t d_id, uint32_t o_id) {
	return ((uint64_t) w_id * DIST_PER_WH + d_id) * CUST_PER_DIST + o_id;
}

inline uint64_t MakeHistoryKey(uint32_t w_id, uint32_t d_id, uint32_t c_id, uint32_t c_d_id, uint32_t c_w_id) {
	return ((uint64_t) w_id * DIST_PER_WH + d_id) * CUST_PER_DIST + c_id;
}

inline uint64_t MakeOrderKey(uint32_t w_id, uint32_t d_id, uint32_t o_id) {
	return ((uint64_t) w_id * DIST_PER_WH + d_id) * CUST_PER_DIST + o_id;
}

inline uint64_t MakeOrderlineKey(uint32_t w_id, uint32_t d_id, uint32_t o_id, uint32_t ol_number) {
	return ((uint64_t) w_id * DIST_PER_WH + d_id) * OL_PER_DIST + o_id * 15 + ol_number;
}

// Stock Key: w_id * 100000 + i_id
inline uint64_t MakeStockKey(uint32_t w_id, uint32_t i_id) {
	return (uint64_t) w_id * MAX_ITEMS + i_id;
}

// Item Key: i_id
inline uint64_t MakeItemKey(uint32_t i_id) { return i_id; }

#endif //TPCC_SCHEMA_H

#pragma once

#ifndef YCSB_SCHEMA_H
#define YCSB_SCHEMA_H

#include "basic_schema.h"
#include "ycsb_config.h"

struct alignas(16) YCSB_Table {
	uint32_t Y_KEY; // 主键 (通常是 uint64_t)
	uint32_t txn_id;
	// 10 个字符型字段，每个大小为 YCSB_FIELD_SIZE (100 bytes)
	char Y_FIELD0[YCSB_FIELD_SIZE];
	char Y_FIELD1[YCSB_FIELD_SIZE];
	char Y_FIELD2[YCSB_FIELD_SIZE];
	char Y_FIELD3[YCSB_FIELD_SIZE];
	char Y_FIELD4[YCSB_FIELD_SIZE];
	char Y_FIELD5[YCSB_FIELD_SIZE];
	char Y_FIELD6[YCSB_FIELD_SIZE];
	char Y_FIELD7[YCSB_FIELD_SIZE];
	char Y_FIELD8[YCSB_FIELD_SIZE];
	char Y_FIELD9[YCSB_FIELD_SIZE];
};

// ==========================================
// Helper Functions (辅助函数)
// ==========================================

// 生成 Key 的辅助函数
inline uint32_t MakeYCSBKey(uint32_t key) {
	return key;
}

#endif //YCSB_SCHEMA_H

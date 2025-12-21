#pragma once

#ifndef YCSB_QUERY_H
#define YCSB_QUERY_H

#include "basic_query.h"
#include "ycsb_config.h"

// 操作类型
enum class YCSB_OP {
	READ,
	UPDATE
};

// 单个操作请求
struct alignas(16) YCSB_Request {
	uint64_t key; // 操作的主键
	YCSB_OP op; // 操作类型 (Read/Update)
	uint32_t field_id; // 操作的字段 ID (通常 YCSB 读写所有字段或特定字段)
};

// 整个事务查询对象
struct alignas(16) YCSB_query {
	// 一个事务包含固定数量的操作
	YCSB_Request requests[YCSB_REQ_PER_TXN];

	// 事务 ID 或其他元数据
	uint32_t txn_id;
};

#endif //YCSB_QUERY_H

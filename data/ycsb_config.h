#pragma once

#ifndef YCSB_CONFIG_H
#define YCSB_CONFIG_H

#include <cstdint>
#include <string>
#include "basic_config.h"

enum class YCSB_SCHEMA {
	USER
};

// ==========================================
// YCSB Constants & Defaults
// ==========================================

// 1. Table Structure
constexpr int YCSB_FIELD_COUNT = 10; // 默认 10 个字段 (FIELD0 ... FIELD9)
constexpr int YCSB_FIELD_SIZE = 50; // 每个字段 100 字节
// 行总大小大约是 1KB + Key Overhead

// 2. Workload Types (作为注释参考或枚举)
// Workload A: 50% Read, 50% Update
// Workload B: 95% Read, 5% Update
// Workload C: 100% Read
// Workload D: 95% Read, 5% Insert (Latest distribution)
// Workload E: 95% Scan, 5% Insert
// Workload F: 50% Read, 50% Read-Modify-Write
constexpr int YCSB_REQ_PER_TXN = 10;

#endif //YCSB_CONFIG_H

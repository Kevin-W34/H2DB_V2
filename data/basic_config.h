#pragma once

#ifndef BASIC_CONFIG_H
#define BASIC_CONFIG_H

#include <cstdint>
#include <string>

constexpr int MAX_GPU_SIZE = 8;

enum BENCHMARK {
	TPCC,
	YCSB
};

constexpr uint32_t YCSB_SF_UNIT_SIZE = 1'000'000;


#endif //BASIC_CONFIG_H

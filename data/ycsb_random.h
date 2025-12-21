#pragma once

#ifndef H2DB_V2_YCSB_RANDOM_H
#define H2DB_V2_YCSB_RANDOM_H

#include <random>
#include <string>
#include <algorithm>
#include <vector>
#include <ctime>
#include <cstdint>

class YCSBRandom {
public:
	// 构造函数：传入种子
	explicit YCSBRandom(uint64_t seed = 0) : rng_(seed == 0 ? std::random_device{}() : seed) {
	}

	// 禁止拷贝，允许移动（虽然通常每个线程一个实例不需要移动）
	YCSBRandom(const YCSBRandom &) = delete;

	YCSBRandom &operator=(const YCSBRandom &) = delete;

	YCSBRandom(YCSBRandom &&) = default;

	YCSBRandom &operator=(YCSBRandom &&) = default;

private:
	std::mt19937 rng_; // Mersenne Twister 引擎
};

#endif //H2DB_V2_YCSB_RANDOM_H

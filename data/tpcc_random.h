#pragma once

#ifndef TPCC_RANDOM_H
#define TPCC_RANDOM_H

#include <random>
#include <string>
#include <algorithm>
#include <vector>
#include <ctime>
#include <cstdint>

class TPCCRandom {
public:
	// 构造函数：传入种子
	explicit TPCCRandom(uint64_t seed = 0) : rng_(seed == 0 ? std::random_device{}() : seed) {
		// 初始化 TPC-C 规定的 C 值 (NURand constants)
		// 规范要求：
		// C_C_LAST: random within [0, 255]
		// C_C_ID:   random within [0, 1023]
		// C_OL_I_ID: random within [0, 8191]
		c_c_last_ = Uniform(0, 255);
		c_c_id_ = Uniform(0, 1023);
		c_ol_i_id_ = Uniform(0, 8191);
	}

	// 禁止拷贝，允许移动（虽然通常每个线程一个实例不需要移动）
	TPCCRandom(const TPCCRandom &) = delete;

	TPCCRandom &operator=(const TPCCRandom &) = delete;

	TPCCRandom(TPCCRandom &&) = default;

	TPCCRandom &operator=(TPCCRandom &&) = default;

	// ==========================================
	// 基础随机函数
	// ==========================================
	/**
	 * @brief 生成 [min, max] 范围内的均匀分布整数 (闭区间)
	 */
	int Uniform(int min, int max) {
		if (min > max) return min;
		std::uniform_int_distribution<int> dist(min, max);
		return dist(rng_);
	}

	bool Chance(float probability) {
		return std::uniform_real_distribution<float>(0.0f, 1.0f)(rng_) < probability;
	}

	/**
	 * @brief TPC-C 规定的非均匀随机数生成器 (NURand)
	 * 公式: NURand(A, x, y) = (((random(0, A) | random(x, y)) + C) % (y - x + 1)) + x
	 *
	 * @param A 常数，取决于字段 (255 for C_LAST, 1023 for C_ID, 8191 for OL_I_ID)
	 * @param x 最小值
	 * @param y 最大值
	 */
	int NURand(int A, int x, int y) {
		int C = 0;
		switch (A) {
			case 255: C = c_c_last_;
				break;
			case 1023: C = c_c_id_;
				break;
			case 8191: C = c_ol_i_id_;
				break;
			default: C = 0;
				break; // Should not happen in TPC-C
		}

		int part1 = Uniform(0, A);
		int part2 = Uniform(x, y);
		return (((part1 | part2) + C) % (y - x + 1)) + x;
	}

	// ==========================================
	// 字符串生成函数
	// ==========================================
	/**
	 * @brief 生成指定长度的随机字母数字字符串
	 */
	std::string RandomString(int min_len, int max_len) {
		static const char charset[] =
				"0123456789"
				"ABCDEFGHIJKLMNOPQRSTUVWXYZ"
				"abcdefghijklmnopqrstuvwxyz";

		int len = Uniform(min_len, max_len);
		std::string result;
		result.reserve(len);

		std::uniform_int_distribution<int> dist(0, sizeof(charset) - 2);
		for (int i = 0; i < len; ++i) {
			result += charset[dist(rng_)];
		}
		return result;
	}

	/**
	 * @brief 生成随机数字字符串 (用于 zip, phone 等)
	 */
	std::string RandomNStr(int len) {
		static const char charset[] = "0123456789";
		std::string result;
		result.reserve(len);
		std::uniform_int_distribution<int> dist(0, 9);
		for (int i = 0; i < len; ++i) {
			result += charset[dist(rng_)];
		}
		return result;
	}

	/**
	 * @brief 生成 TPC-C 规定的 Last Name
	 * 用于 Customer 表的 C_LAST 字段
	 * 范围 0-999，由三个音节组成
	 */
	std::string GetLastName(int num) {
		static const char *syllables[] = {
			"BAR", "OUGHT", "ABLE", "PRI", "PRES",
			"ESE", "ANTI", "CALLY", "ATION", "EING"
		};
		// num 必须在 [0, 999] 之间
		int i1 = num / 100;
		int i2 = (num / 10) % 10;
		int i3 = num % 10;

		return std::string(syllables[i1]) + syllables[i2] + syllables[i3];
	}

	/**
	 * @brief 随机生成一个非均匀分布的 Last Name
	 */
	std::string RandomLastName(int max_cid = CUST_PER_DIST) {
		// TPC-C 4.3.2.3: NURand(255, 0, 999)
		int num = NURand(255, 0, 999);
		return GetLastName(num);
	}

	// ==========================================
	// 辅助函数：生成排列 (用于 NewOrder 的 Item 乱序)
	// ==========================================
	std::vector<int> Permutation(int min, int max) {
		std::vector<int> v;
		v.reserve(max - min + 1);
		for (int i = min; i <= max; ++i) v.push_back(i);
		std::shuffle(v.begin(), v.end(), rng_);
		return v;
	}

	// 允许外部重置 C 值 (通常在 Load 阶段结束后，Run 阶段开始前可能需要调整，或者保持一致)
	void SetCValues(int c_last, int c_id, int c_ol_i_id) {
		c_c_last_ = c_last;
		c_c_id_ = c_id;
		c_ol_i_id_ = c_ol_i_id;
	}

	// 获取当前的 C 值 (用于在多线程间同步，保证 NURand 一致性)
	int GetCLast() const { return c_c_last_; }
	int GetCId() const { return c_c_id_; }
	int GetCOlIId() const { return c_ol_i_id_; }

private:
	std::mt19937 rng_; // Mersenne Twister 引擎

	// NURand Constants
	int c_c_last_;
	int c_c_id_;
	int c_ol_i_id_;
};

#endif //TPCC_RANDOM_H

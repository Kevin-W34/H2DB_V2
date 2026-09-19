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

	// ==========================================
	// 基础随机函数
	// ==========================================
	/**
	 * @brief 生成 [min, max] 范围内的均匀分布整数 (闭区间)
	 */
	int Uniform(int min, int max) {
		if (min >= max) return min;
		std::uniform_int_distribution<int> dist(min, max);
		return dist(rng_);
	}

	/**
	 * @brief 生成 [min, max] 范围内的均匀分布 uint64_t (闭区间)
	 * 用于生成的 key 范围可能很大的情况
	 */
	uint64_t UniformDist(uint64_t min, uint64_t max) {
		if (min >= max) return min;
		std::uniform_int_distribution<uint64_t> dist(min, max);
		return dist(rng_);
	}

	/**
	 * @brief 生成 [0.0, 1.0) 范围内的浮点数
	 * 用于按概率决定操作类型 (例如: if (rnd.RandomDouble() < 0.5) Read else Update)
	 */
	double RandomDouble() {
		std::uniform_real_distribution<double> dist(0.0, 1.0);
		return dist(rng_);
	}

	// ==========================================
	// 字符串生成函数 (YCSB 核心需求)
	// ==========================================

	/**
	 * @brief 生成指定长度的随机字母数字字符串
	 * YCSB 的字段通常填充随机 ASCII 字符
	 */
	std::string RandomString(int len) {
		static const char charset[] =
				"0123456789"
				"ABCDEFGHIJKLMNOPQRSTUVWXYZ"
				"abcdefghijklmnopqrstuvwxyz";

		std::string result;
		result.resize(len);

		// 优化：一次性生成所需的随机数，或者逐个生成
		std::uniform_int_distribution<int> dist(0, sizeof(charset) - 2);
		for (int i = 0; i < len; ++i) {
			result[i] = charset[dist(rng_)];
		}
		return result;
	}

	/**
	 * @brief 生成用于 Key 的随机数字字符串 (如果 Key 是数字类型的字符串)
	 */
	std::string RandomNStr(int len) {
		static const char charset[] = "0123456789";
		std::string result;
		result.resize(len);
		std::uniform_int_distribution<int> dist(0, 9);
		for (int i = 0; i < len; ++i) {
			result[i] = charset[dist(rng_)];
		}
		return result;
	}

	/**
	 * @brief 生成随机字节流 (如果需要模拟二进制数据)
	 */
	std::string RandomByteString(int len) {
		std::string result;
		result.resize(len);
		std::uniform_int_distribution<int> dist(0, 255);
		for (int i = 0; i < len; ++i) {
			result[i] = static_cast<char>(dist(rng_));
		}
		return result;
	}

	// ==========================================
	// 辅助工具
	// ==========================================

	/**
	 * @brief 获取底层的随机引擎，用于传递给其他标准库分布函数
	 */
	std::mt19937 &GetEngine() {
		return rng_;
	}

private:
	std::mt19937 rng_; // Mersenne Twister 引擎
};

// ==========================================
// Zipfian 生成器
// ==========================================
class ZipfianGenerator {
public:
	// 构造函数：生成 [min, max] 范围内的 Zipfian 分布
	ZipfianGenerator(uint64_t min, uint64_t max, double zipfian_constant)
		: min_(min), max_(max), items_(max - min + 1), zipfian_constant_(zipfian_constant) {
		theta_ = zipfian_constant_;
		zeta_2_theta_ = Zeta(2, theta_); // Zeta(2, theta)

		// Zeta(n, theta)
		zetan_ = Zeta(items_, theta_);

		alpha_ = 1.0 / (1.0 - theta_);

		// eta = (1 - (2/n)^(1-theta)) / (1 - zeta(2)/zeta(n))
		eta_ = (1.0 - std::pow(2.0 / items_, 1.0 - theta_)) /
		       (1.0 - zeta_2_theta_ / zetan_);
	}

	// 获取下一个 Zipfian 随机数
	// 注意：需要传入线程局部的 YCSBRandom 实例以保证线程安全和随机性
	uint64_t Next(YCSBRandom &rng) {
		double u = rng.RandomDouble();
		double uz = u * zetan_;

		if (uz < 1.0) return min_;
		if (uz < 1.0 + std::pow(0.5, theta_)) return min_ + 1;

		// inverse transform sampling
		// ret = min + items * ((eta * u - eta + 1) ^ alpha)
		double x = eta_ * u - eta_ + 1.0;
		// 避免精度问题导致负数
		if (x < 0) x = 0;

		uint64_t ret = min_ + (uint64_t) (items_ * std::pow(x, alpha_));

		if (ret > max_) return max_;
		return ret;
	}

	// 用于重新设置范围 (例如数据量增长后)
	// 注意：Zeta 计算比较昂贵，频繁调用需谨慎
	void Reconfigure(uint64_t min, uint64_t max) {
		if (min == min_ && max == max_) return;
		*this = ZipfianGenerator(min, max, zipfian_constant_);
	}

private:
	// 计算 Zeta(n, theta) = sum(1/i^theta) from 1 to n
	// 对于大 n 使用近似算法以提高性能
	double Zeta(uint64_t n, double theta) {
		const uint64_t zeta_compute_limit = 20; // 前 20 项精确计算

		if (n < zeta_compute_limit) {
			double sum = 0;
			for (uint64_t i = 1; i <= n; i++) {
				sum += 1.0 / std::pow(i, theta);
			}
			return sum;
		}

		// 1. 计算前 20 项
		double sum = 0;
		for (uint64_t i = 1; i < zeta_compute_limit; i++) {
			sum += 1.0 / std::pow(i, theta);
		}

		// 2. 使用积分近似剩余部分: integral(x^-theta) = x^(1-theta)/(1-theta)
		// 范围从 zeta_compute_limit 到 n
		double val_k = std::pow(zeta_compute_limit, 1.0 - theta);
		double val_n = std::pow(n, 1.0 - theta);

		sum += (val_n - val_k) / (1.0 - theta);
		return sum;
	}

	uint64_t min_;
	uint64_t max_;
	uint64_t items_;
	double zipfian_constant_;
	double theta_;
	double alpha_;
	double zetan_;
	double eta_;
	double zeta_2_theta_;
};

// ==========================================
// 辅助哈希函数 (用于 Scrambled Zipfian)
// ==========================================
inline uint64_t FNVHash64(uint64_t val) {
	uint64_t hash = 14695981039346656037ULL;
	uint64_t prime = 1099511628211ULL;
	// 简单的 64 位整数哈希
	for (int i = 0; i < 8; ++i) {
		uint8_t octet = val & 0xff;
		val = val >> 8;
		hash = hash ^ octet;
		hash = hash * prime;
	}
	return hash;
}

inline void PrintTopHotKeys(uint64_t table_size, int top_k) {
	std::cout << "--- Predicted Top " << top_k << " Hot Keys ---" << std::endl;

	// YCSB Workload 中 base 通常为 0
	uint64_t base = 0;
	uint64_t items = table_size;

	for (int i = 0; i < top_k; ++i) {
		// Zipfian 分布中，0 是概率最高的原始值，1 是其次，以此类推
		uint64_t raw_zipf_val = i;

		// 模拟 ScrambledZipfianGenerator 的逻辑
		uint64_t hashed = FNVHash64(raw_zipf_val); // 注意命名空间 h2db
		uint64_t hot_key = base + hashed % items;

		std::cout << "Rank " << (i + 1) << " (Raw: " << i << ") -> Key: " << hot_key << std::endl;
	}
	std::cout << "-----------------------------------" << std::endl;
}

class ScrambledZipfianGenerator {
public:
	ScrambledZipfianGenerator(uint64_t min, uint64_t max, double zipfian_constant)
		: base_(min), items_(max - min + 1), gen_(min, max, zipfian_constant) {
		// PrintTopHotKeys(max - min + 1, 100);
	}

	uint64_t Next(YCSBRandom &rng) {
		// 1. 获取一个 Zipfian 分布的数 (偏向 min)
		uint64_t zipf_val = gen_.Next(rng);

		// 2. 将其作为哈希输入，映射到 [0, items_ - 1]
		// FNVHash 保证了相同的 zipf_val 总是映射到同一个 hashed_val
		// 从而保留了 Zipfian 的频率分布特性，但是打乱了位置
		uint64_t hashed = FNVHash64(zipf_val);

		// 3. 映射回 [min, max]
		return base_ + hashed % items_;
	}

	// Experiment-only caller chooses scrambling and a circular spatial shift.
	uint64_t NextShifted(YCSBRandom &rng, uint64_t offset, bool scramble) {
		uint64_t rank = gen_.Next(rng);
		uint64_t key = scramble ? FNVHash64(rank) % items_ : rank - base_;
		return base_ + (key + offset % items_) % items_;
	}

private:
	uint64_t base_;
	uint64_t items_;
	ZipfianGenerator gen_;
};

#endif //H2DB_V2_YCSB_RANDOM_H

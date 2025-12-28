#pragma once

#ifndef CC_HEADERS_H
#define CC_HEADERS_H

#include <atomic>
#include <cstdint>

// ==========================================
// 基础 Header
// ==========================================
struct alignas(16) BasicHeader {
	// 使用 atomic 保证标记操作的线程可见性
	std::atomic<bool> tombstone_{false};

	void reset() {
		tombstone_.store(false, std::memory_order_relaxed);
	}

	void lock() {
	}

	void unlock() {
	}

	// 统一接口：标记删除
	void mark_deleted() {
		tombstone_.store(true, std::memory_order_release);
	}

	// 统一接口：检查是否已删除
	bool is_deleted() const {
		return tombstone_.load(std::memory_order_acquire);
	}
};

// ==========================================
// SILO Header (乐观并发控制)
// ==========================================
struct alignas(16) SILOHeader {
	std::atomic<uint64_t> tid_word_{0};
	std::atomic<bool> tombstone_{false};

	static constexpr uint64_t LOCK_BIT = 1ULL << 63;
	static constexpr uint64_t INITIAL_TID = 100;

	SILOHeader() : tid_word_(INITIAL_TID) {
	}

	void reset() {
		// 1. 重置 TID Word
		// 恢复到初始状态：无锁，且版本号为一个安全的初始值。
		// 使用 relaxed 内存序即可，因为 reset 通常发生在对象对其他线程可见之前。
		tid_word_.store(INITIAL_TID, std::memory_order_relaxed);
		// 2. 重置 Tombstone
		// 确保新分配的行默认是“存活”状态。
		tombstone_.store(false, std::memory_order_relaxed);
	}

	// 获取原始字（包含锁位）- 用于读操作的原子快照
	uint64_t get_raw_word() const {
		return tid_word_.load(std::memory_order_acquire);
	}

	// 从原始字中提取 TID
	static uint64_t extract_tid(uint64_t raw_word) {
		return raw_word & (~LOCK_BIT);
	}

	uint64_t get_tid() const {
		return extract_tid(get_raw_word());
	}

	// 尝试加锁
	bool try_lock() {
		uint64_t old_val = tid_word_.load(std::memory_order_relaxed);
		if (old_val & LOCK_BIT) return false;
		// 使用 acquire_release 确保锁临界区内的操作不溢出
		return tid_word_.compare_exchange_strong(old_val, old_val | LOCK_BIT,
		                                         std::memory_order_acq_rel);
	}

	void unlock() {
		tid_word_.fetch_and(~LOCK_BIT, std::memory_order_release);
	}

	void unlock_with_new_tid(uint64_t new_tid) {
		tid_word_.store(new_tid, std::memory_order_release);
	}

	// Tombstone 操作
	void mark_deleted() { tombstone_.store(true, std::memory_order_release); }
	void unmark_deleted() { tombstone_.store(false, std::memory_order_release); }
	bool is_deleted() const { return tombstone_.load(std::memory_order_acquire); }
};

struct alignas(16) ARIAHeader {
	// 将元数据改为原子类型，保证线程安全
	std::atomic<uint64_t> _metadata{0};

	// 定义 Delete Bit 的位置
	static constexpr uint64_t DELETE_BIT = 1ull << 0;

	// ARIA 协议通常不需要 TID 或 Lock Bit，因为冲突检测是在 Reservation/Check 阶段完成的。
	// 但如果有其他元数据（如保留位、epoch等），可以继续利用 _metadata 的高位。

	// 构造函数
	ARIAHeader() : _metadata(0) {
	}

	// ==========================
	// 初始化与重置
	// ==========================
	void init() {
		// 使用 relaxed，因为初始化通常发生在发布给其他线程之前
		_metadata.store(0, std::memory_order_relaxed);
	}

	void reset() {
		// 重置时清除所有状态
		_metadata.store(0, std::memory_order_relaxed);
	}

	// ==========================
	// Tombstone 接口 (并发安全版)
	// ==========================

	// 检查是否被标记为逻辑删除
	bool is_deleted() const { return (_metadata.load(std::memory_order_acquire) & DELETE_BIT) != 0; }

	// 标记为删除 (在 Commit 阶段写入时调用)
	void mark_deleted() { _metadata.fetch_or(DELETE_BIT, std::memory_order_release); }

	// 取消删除标记 (用于 Insert 复用旧槽位时)
	void unmark_deleted() { _metadata.fetch_and(~DELETE_BIT, std::memory_order_release); }


	uint64_t get_raw() const { return _metadata.load(std::memory_order_acquire); }

	void set_raw(uint64_t new_val) { _metadata.store(new_val, std::memory_order_release); }
};

struct BambooHeader {
	// 布局: [Writer(1b) | Retired(1b) | TxnID(62b)]
	std::atomic<uint64_t> lock_info{0};
	std::atomic<bool> tombstone_{false};
	void reset() { tombstone_.store(false, std::memory_order_relaxed); }
	bool is_deleted() const { return tombstone_.load(std::memory_order_acquire); }
	void mark_deleted() { tombstone_.store(true, std::memory_order_release); }
	void unmark_deleted() { tombstone_.store(false, std::memory_order_release); }
};

// ==========================================
// 2PL Header (悲观锁)
// ==========================================
struct alignas(16) NOWAITHeader {
	std::atomic<uint32_t> latch_word{0};

	// 压缩空间：我们可以利用 padding，或者单独开一个 bool
	// 这里为了简单直观，单独定义 atomic<bool>
	std::atomic<bool> tombstone_{false};

	// 逻辑锁信息
	std::atomic<uint64_t> lock_info{0};

	void reset() {
		latch_word.store(0, std::memory_order_relaxed);
		tombstone_.store(false, std::memory_order_relaxed);
		lock_info.store(0, std::memory_order_relaxed);
	}

	void mark_deleted() {
		tombstone_.store(true, std::memory_order_release);
	}

	bool is_deleted() const {
		return tombstone_.load(std::memory_order_acquire);
	}
};

// ==========================================
// TICTOC Header
// ==========================================
struct alignas(16) TICTOCHeader {
	// wts_ 包含 Lock Bit (最高位) 和 Write Timestamp
	std::atomic<uint64_t> wts_{0};
	// rts_ 存储 Read Timestamp
	std::atomic<uint64_t> rts_{0};
	std::atomic<bool> tombstone_{false};

	static constexpr uint64_t LOCK_BIT = 1ULL << 63;
	static constexpr uint64_t INITIAL_WTS = 0;

	TICTOCHeader() : wts_(INITIAL_WTS), rts_(INITIAL_WTS) {}

	void reset() {
		wts_.store(INITIAL_WTS, std::memory_order_relaxed);
		rts_.store(INITIAL_WTS, std::memory_order_relaxed);
		tombstone_.store(false, std::memory_order_relaxed);
	}

	// === WTS & Lock 操作 ===
	uint64_t get_raw_wts() const {
		return wts_.load(std::memory_order_acquire);
	}

	static uint64_t extract_wts(uint64_t raw) {
		return raw & (~LOCK_BIT);
	}

	uint64_t get_wts() const {
		return extract_wts(get_raw_wts());
	}

	bool try_lock() {
		uint64_t old_v = wts_.load(std::memory_order_relaxed);
		if (old_v & LOCK_BIT) return false;
		return wts_.compare_exchange_strong(old_v, old_v | LOCK_BIT, std::memory_order_acq_rel);
	}

	void unlock(uint64_t new_wts) {
		// 解锁并更新 WTS
		wts_.store(new_wts, std::memory_order_release);
	}

	// === RTS 操作 ===
	uint64_t get_rts() const {
		return rts_.load(std::memory_order_acquire);
	}

	void update_rts(uint64_t new_rts) {
		uint64_t old_rts = rts_.load(std::memory_order_relaxed);
		while (old_rts < new_rts) {
			if (rts_.compare_exchange_weak(old_rts, new_rts, std::memory_order_release, std::memory_order_relaxed)) {
				break;
			}
			// CAS 失败会自动更新 old_rts
		}
	}

	// === Tombstone 操作 ===
	void mark_deleted() { tombstone_.store(true, std::memory_order_release); }
	void unmark_deleted() { tombstone_.store(false, std::memory_order_release); }
	bool is_deleted() const { return tombstone_.load(std::memory_order_acquire); }
};

struct alignas(16) LTPGHeader {
	// 使用 atomic 保证标记操作的线程可见性
	std::atomic<bool> tombstone_{false};

	void reset() {
		tombstone_.store(false, std::memory_order_relaxed);
	}

	void lock() {
	}

	void unlock() {
	}

	// 统一接口：标记删除
	void mark_deleted() {
		tombstone_.store(true, std::memory_order_release);
	}

	// 统一接口：检查是否已删除
	bool is_deleted() const {
		return tombstone_.load(std::memory_order_acquire);
	}
};

struct alignas(16) GACCOHeader {
	// 使用 atomic 保证标记操作的线程可见性
	std::atomic<bool> tombstone_{false};

	void reset() {
		tombstone_.store(false, std::memory_order_relaxed);
	}

	void lock() {
	}

	void unlock() {
	}

	// 统一接口：标记删除
	void mark_deleted() {
		tombstone_.store(true, std::memory_order_release);
	}

	// 统一接口：检查是否已删除
	bool is_deleted() const {
		return tombstone_.load(std::memory_order_acquire);
	}
};

struct alignas(16) SUBHeader {
	// 使用 atomic 保证标记操作的线程可见性
	std::atomic<bool> tombstone_{false};

	void reset() {
		tombstone_.store(false, std::memory_order_relaxed);
	}

	void lock() {
	}

	void unlock() {
	}

	// 统一接口：标记删除
	void mark_deleted() {
		tombstone_.store(true, std::memory_order_release);
	}

	// 统一接口：检查是否已删除
	bool is_deleted() const {
		return tombstone_.load(std::memory_order_acquire);
	}
};

struct alignas(16) SUBStreamHeader {
	// 使用 atomic 保证标记操作的线程可见性
	std::atomic<bool> tombstone_{false};

	void reset() {
		tombstone_.store(false, std::memory_order_relaxed);
	}

	void lock() {
	}

	void unlock() {
	}

	// 统一接口：标记删除
	void mark_deleted() {
		tombstone_.store(true, std::memory_order_release);
	}

	// 统一接口：检查是否已删除
	bool is_deleted() const {
		return tombstone_.load(std::memory_order_acquire);
	}
};

struct alignas(16) EPICHeader {
	// 使用 atomic 保证标记操作的线程可见性
	std::atomic<bool> tombstone_{false};

	void reset() {
		tombstone_.store(false, std::memory_order_relaxed);
	}

	void lock() {
	}

	void unlock() {
	}

	// 统一接口：标记删除
	void mark_deleted() {
		tombstone_.store(true, std::memory_order_release);
	}

	// 统一接口：检查是否已删除
	bool is_deleted() const {
		return tombstone_.load(std::memory_order_acquire);
	}
};

struct alignas(16) THEOHeader {
	// 使用 atomic 保证标记操作的线程可见性
	std::atomic<bool> tombstone_{false};

	void reset() {
		tombstone_.store(false, std::memory_order_relaxed);
	}

	void lock() {
	}

	void unlock() {
	}

	// 统一接口：标记删除
	void mark_deleted() {
		tombstone_.store(true, std::memory_order_release);
	}

	// 统一接口：检查是否已删除
	bool is_deleted() const {
		return tombstone_.load(std::memory_order_acquire);
	}
};

#endif //CC_HEADERS_H

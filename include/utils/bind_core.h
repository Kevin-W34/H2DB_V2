#pragma once

#ifndef BIND_CORE_H
#define BIND_CORE_H
#include <iostream>
#include <thread>
#include <cstdint>

#if defined(_WIN32) || defined(_WIN64)
#include <windows.h>
#elif defined(__linux__)
#include <pthread.h>
#include <sched.h>
#endif

inline bool bind_core(uint32_t core_id) {
	// 1. 获取并发数
	unsigned int num_cores = std::thread::hardware_concurrency();
	if (num_cores == 0) num_cores = 1;

	// 2. 基础范围检测
	if (core_id >= num_cores) {
		std::cerr << "[bind_core] Error: Core ID " << core_id
				<< " is out of range (Total: " << num_cores << ")." << std::endl;
		return false;
	}

#if defined(_WIN32) || defined(_WIN64)
    // --- Windows 实现 ---
    HANDLE thread_handle = GetCurrentThread();

    // 修正：动态计算当前编译环境下掩码的最大位数 (32位或64位)
    const size_t max_mask_bits = sizeof(DWORD_PTR) * 8;

    if (core_id >= max_mask_bits) {
        std::cerr << "[bind_core] Error: Core ID " << core_id
                  << " exceeds the maximum supported by current build architecture ("
                  << max_mask_bits << ")." << std::endl;
        return false;
    }

    // 此时位移是安全的
    DWORD_PTR mask = (static_cast<DWORD_PTR>(1) << core_id);

    DWORD_PTR result = SetThreadAffinityMask(thread_handle, mask);
    if (result == 0) {
        std::cerr << "[bind_core] Windows SetThreadAffinityMask failed. Error: "
                  << GetLastError() << std::endl;
        return false;
    }
    return true;

#elif defined(__linux__)
	// --- Linux 实现 ---
	// 检查核心 ID 是否超过了 cpu_set_t 能容纳的最大值 (通常是 1024)
	if (core_id >= CPU_SETSIZE) {
		std::cerr << "[bind_core] Error: Core ID " << core_id
				<< " exceeds Linux CPU_SETSIZE limit." << std::endl;
		return false;
	}

	cpu_set_t cpuset;
	CPU_ZERO(&cpuset);
	CPU_SET(core_id, &cpuset);

	pthread_t current_thread = pthread_self();
	int result = pthread_setaffinity_np(current_thread, sizeof(cpu_set_t), &cpuset);

	if (result != 0) {
		std::cerr << "[bind_core] Linux pthread_setaffinity_np failed. Error: "
				<< result << std::endl;
		return false;
	}
	return true;

#else
    // --- 其他平台 ---
    // 静默失败或打印警告
    return false;
#endif
}

#endif //BIND_CORE_H

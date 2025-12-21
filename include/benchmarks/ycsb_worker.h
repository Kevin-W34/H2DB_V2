#pragma once

#ifndef YCSB_WORKER_H
#define YCSB_WORKER_H


#include "cc_factory.h"
#include "worker.h"
#include "ycsb_database.h"
#include "ycsb_query.h"
#include "ycsb_random.h"
#include "gpu_interface.h"

template<typename HeaderPolicy>
class YCSBCpuWorker : public Worker {
	YCSBCpuWorker(uint32_t id, Workload *workload, Database *db)
		: Worker(id, workload, db) {
	}

	void Init() override {
	}

	void clear() override {
	}

	void PrintStats() const override {
		auto total_txns = stats_.commits + stats_.aborts;
		std::cout << "  Worker " << GetThreadId() << ":" << std::endl;
		std::cout << "    total txns: " << total_txns
				<< ", commits: " << stats_.commits
				<< ", aborts: " << stats_.aborts << std::endl;
		std::cout << "    avg gen time    : " << stats_.gen_time / total_txns << "ns" << std::endl;
		std::cout << "    avg exec time   : " << stats_.exec_time / total_txns << "μs" << std::endl;
	}

protected:
	YCSB_query
};

#endif //YCSB_WORKER_H

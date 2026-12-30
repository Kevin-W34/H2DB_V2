#include "parse_config.h"

#include <cstdlib>
#include <iostream>

#include "cc_config.h"
#include "workload_config.h"

void print_help() {
	std::cout << "Usage: ./tpcc_test [options]" << std::endl
			<< "Options:" << std::endl
			<< "  --cc                    Set concurrency control method (default: 0)" << std::endl
			<< "  --scale-factor <int>    Set TPC-C Scale Factor (default: 4) or YCSB Scale Factor (default: 1)"
			<< std::endl
			<< "  --threads <int>         Set number of worker threads (default: 4)" << std::endl
			<< "  --duration <int>        Set benchmark duration in seconds (default: 10)" << std::endl
			<< "  --benchmark <int>       Set benchmark TPCC: 0, YCSB, 1 (default: 0)" << std::endl
			<< "  --use-gpu <0|1>         Enable GPU (default: 1)" << std::endl
			<< "  --gpu-device <int>      Set CUDA device id in [0, n-1] (default: 0)" << std::endl
			<< "  --batch-size <int>      Set GPU batch size (default: 8192)" << std::endl
			<< "  --txn-rate <float>      TPC-C NewOrder fraction in [0,1] (default: 0.5)" << std::endl
			<< "  --txn-dist <float>      Set distribution of transactions (default: 0.5)" << std::endl
			<< "  --read-ratio <float>    Set read ratio (default: 0.1)" << std::endl
			<< "  --ycsb-seed <uint>      YCSB worker seed base (0: random)" << std::endl
			<< "  --help                  Show this help message" << std::endl;
}

WorkloadConfig parse_config(int argc, char **argv) {
	// 1. 设置默认配置
	WorkloadConfig config{};
	config.selected_cc = SUBSTREAM;
	config.scale_factor = 8;
	config.num_threads = 8;
	config.duration_seconds = 10;
	config.benchmark = TPCC;
	config.use_gpu = true;
	config.batch_size = 8192;
	config.txn_rate = 0.5;
	config.txn_dist = 0.9;
	config.read_ratio = 0.1;
	config.gpu_device_cnt = 1;
	config.gpu_device_id[0] = 4;
	// 2. 解析命令行参数
	for (int i = 1; i < argc; ++i) {
		std::string arg = argv[i];
		if (arg == "--help") {
			print_help();
		} else if (arg == "--cc") {
			if (i + 1 < argc) config.selected_cc = std::stoi(argv[++i]);
		} else if (arg == "--scale-factor") {
			if (i + 1 < argc) config.scale_factor = std::stoi(argv[++i]);
		} else if (arg == "--threads") {
			if (i + 1 < argc) config.num_threads = std::stoi(argv[++i]);
		} else if (arg == "--duration") {
			if (i + 1 < argc) config.duration_seconds = std::stoi(argv[++i]);
		} else if (arg == "--benchmark") {
			if (i + 1 < argc) config.benchmark = std::stoi(argv[++i]);
		} else if (arg == "--use-gpu") {
			if (i + 1 < argc) config.use_gpu = (std::stoi(argv[++i]) != 0);
		} else if (arg == "--gpu-device") {
			if (i + 1 < argc) {
				config.gpu_device_cnt = 1;
				config.gpu_device_id[0] = std::stoi(argv[++i]);
			}
		} else if (arg == "--batch-size") {
			if (i + 1 < argc) config.batch_size = std::stoi(argv[++i]);
		} else if (arg == "--txn-rate") {
			if (i + 1 == argc) {
				std::cerr << "Missing --txn-rate value" << std::endl;
				std::exit(EXIT_FAILURE);
			}
			config.txn_rate = std::stof(argv[++i]);
			if (!(0.0f <= config.txn_rate && config.txn_rate <= 1.0f)) {
				std::cerr << "--txn-rate must be in [0,1]" << std::endl;
				std::exit(EXIT_FAILURE);
			}
		} else if (arg == "--ycsb-seed") {
			if (++i == argc) {
				std::cerr << "Missing --ycsb-seed value" << std::endl;
				std::exit(EXIT_FAILURE);
			}
			config.ycsb_seed = std::stoul(argv[i]);
		} else if (arg == "--txn-dist") {
			if (i + 1 < argc) config.txn_dist = std::stof(argv[++i]);
		} else if (arg == "--read-ratio") {
			if (i + 1 < argc) config.read_ratio = std::stof(argv[++i]);
		} else {
			std::cerr << "Unknown argument: " << arg << std::endl;
		}
	}
	return config;
}

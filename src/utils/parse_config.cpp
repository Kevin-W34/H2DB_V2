#include "parse_config.h"

#include <cstdlib>
#include <iostream>
#include <stdexcept>

#include "cc_config.h"
#include "workload_config.h"

void print_help() {
	std::cout << "Usage: ./H2DB [options]" << std::endl
			<< "Options:" << std::endl
			<< "  --cc <int>               Set concurrency control method (default: 11)" << std::endl
			<< "  --scale-factor <int>    Warehouse count or YCSB size in millions (default: 8)"
			<< std::endl
			<< "  --threads <int>         Set number of worker threads (default: 8)" << std::endl
			<< "  --duration <int>        Set benchmark duration in seconds (default: 10)" << std::endl
			<< "  --benchmark <int>       0: TPC-C (default), 1: YCSB" << std::endl
			<< "  --tpcc-full <0|1>       0: simplified (default), 1: full NewOrder + Payment (reserved)" << std::endl
			<< "  --use-gpu <0|1>         Enable GPU (default: 1)" << std::endl
			<< "  --gpu-device <int>      Set CUDA device id in [0, n-1] (default: 4)" << std::endl
			<< "  --batch-size <int>      Set GPU batch size (default: 8192)" << std::endl
			<< "  --txn-rate <float>      TPC-C NewOrder fraction in [0,1] (default: 0.5)" << std::endl
			<< "  --txn-dist <float>      YCSB Zipf parameter (default: 0.9)" << std::endl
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
			std::exit(EXIT_SUCCESS);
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
		} else if (arg == "--tpcc-full") {
			if (++i == argc) throw std::invalid_argument("--tpcc-full requires 0 or 1");
			const std::string value = argv[i];
			if (value != "0" && value != "1")
				throw std::invalid_argument("--tpcc-full requires 0 or 1");
			config.tpcc_full = value == "1";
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
			throw std::invalid_argument("Unknown argument: " + arg);
		}
	}
	if (config.tpcc_full && config.benchmark != TPCC)
		throw std::invalid_argument("--tpcc-full 1 requires --benchmark 0 (TPC-C)");
	return config;
}

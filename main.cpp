#include "parse_config.h"
#include "test_tpcc.h"
#include "test_ycsb.h"
#include "data/workload_config.h"
#include <cstdlib>
#include <exception>
#include <iostream>

int main(int argc, char **argv) {
	try {
		const auto config = parse_config(argc, argv);
		test_tpcc(config);
		test_ycsb(config);
		return EXIT_SUCCESS;
	} catch (const std::exception &e) {
		std::cerr << "[Main] " << e.what() << std::endl;
		return EXIT_FAILURE;
	}
}

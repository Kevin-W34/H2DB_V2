#include "parse_config.h"
#include "test_table_and_row.h"
#include "test_gpu_interface.h"
#include "test_tpcc.h"
#include "test_ycsb.h"
#include "data/workload_config.h"

int main(int argc, char **argv) {
	test_tpcc(parse_config(argc, argv));

	test_ycsb(parse_config(argc, argv));

	return 0;
}

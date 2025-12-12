#include "test_table_and_row.h"

/**
 * @brief 主测试函数，分别对两种 Table 实现进行基准测试。
 * 
 * 这个函数现在是一个包装器，调用在 test_table_and_row.h 中定义的
 * 具体的测试套件。
 */
void test_table_and_row() {
    // 运行对基于 std::unordered_map 的 Table 的基准测试
    run_std_map_table_tests();

    // 运行对基于 tbb::concurrent_hash_map 的 Table 的基准测试
    run_tbb_chm_table_tests();
}

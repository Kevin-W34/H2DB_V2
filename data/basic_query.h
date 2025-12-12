#pragma once

#ifndef BASIC_QUERY_H
#define BASIC_QUERY_H
#include <cstdint>

struct alignas(16) BasicInfo {
	uint32_t txn_id{0};
	uint32_t ext_1{0};
	uint32_t ext_2{0};
	uint32_t ext_3{0};
};

#endif //BASIC_QUERY_H

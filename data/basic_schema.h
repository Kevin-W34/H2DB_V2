#pragma once

#ifndef BASIC_SCHEMA_H
#define BASIC_SCHEMA_H

#include <cstdint>
#include <string>

enum class TxnType:uint32_t {
    TPCC,
    YCSB,
    TPCC_MIXED,
    YCSB_MIXED,
};

#endif //BASIC_SCHEMA_H

#pragma once

#ifndef CC_GACCO_H
#define CC_GACCO_H

#include <vector>
#include <algorithm>
#include "cc_config.h"
#include "cc_headers.h"
#include "cc_manager.h"
#include "row.h" // 包含 RowHandle

class CC_GACCO : public CCManager {
public:
	CC_GACCO() : CCManager() {
	}

	void begin() override {
	}

	void abort() override {
	}

	bool commit() override { return true; }

	RC read_impl(void *header_ptr, void *data_ptr,
	             size_t data_size, void *out_buffer) override { return RC::OK; }

	RC insert_impl(void *header_ptr, void *data_ptr,
	               size_t data_size, const void *in_buffer) override { return RC::OK; }

	RC update_impl(void *header_ptr, void *data_ptr,
	               size_t data_size, const void *in_buffer) override { return RC::OK; }

	RC delete_impl(void *header_ptr) override { return RC::OK; }

private:
};

#endif //CC_GACCO_H

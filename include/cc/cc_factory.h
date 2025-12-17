#pragma once

#ifndef CC_FACTORY_H
#define CC_FACTORY_H
#include "cc_config.h"
#include "cc_headers.h"
#include "cc_ltpg.h"
#include "cc_gacco.h"
#include "cc_manager.h"
#include "cc_silo.h"
#include "cc_sub.h"
#include "cc_substream.h"
#include "cc_epic.h"
#include "cc_theo.h"
#include "workload_config.h"

inline void register_cc(const WorkloadConfig &config, CCManager *&cc) {
	if (!config.use_gpu) {
		if (config.selected_cc == SILO) {
			cc = new CC_SILO();
		} else if (config.selected_cc == TWO_PL) {
			std::cout << "TWO_PL not supported yet" << std::endl;
		} else if (config.selected_cc == HSTORE) {
			std::cout << "HSTORE not supported yet" << std::endl;
		} else if (config.selected_cc == TICTOC) {
			std::cout << "TICTOC not supported yet" << std::endl;
		} else if (config.selected_cc == WAIT_DIE) {
			std::cout << "WAIT_DIE not supported yet" << std::endl;
		} else if (config.selected_cc == NO_WAIT) {
			std::cout << "NO_WAIT not supported yet" << std::endl;
		} else if (config.selected_cc == WOUND_WAIT) {
			std::cout << "WOUND_WAIT not supported yet" << std::endl;
		} else {
			std::cerr << "Unknown CPU CC Mode!" << std::endl;
		}
	} else {
		if (config.selected_cc == LTPG) {
			cc = new CC_LTPG();
		} else if (config.selected_cc == GACCO) {
			cc == new CC_GACCO();
		} else if (config.selected_cc == SUB) {
			cc = new CC_SUB();
		} else if (config.selected_cc == SUBSTREAM) {
			cc = new CC_SUBSTREAM();
		} else if (config.selected_cc == EPIC) {
			cc = new CC_EPIC();
		} else if (config.selected_cc == THEO) {
			cc = new CC_THEO();
		} else {
			std::cerr << "Unknown GPU CC Mode!" << std::endl;
		}
	}
}

#endif //CC_FACTORY_H

#pragma once

#ifndef CC_CONFIG_H
#define CC_CONFIG_H

// 事务的执行结果
enum class RC {
	OK,
	ABORT
};

enum CCProtocol {
	SILO,
	TWO_PL,
	HSTORE,
	TICTOC,
	WAIT_DIE,
	NO_WAIT,
	WOUND_WAIT,
	LTPG,
	GACCO,
	EPIC,
	SUB,
	SUBSTREAM,
	THEO,
};

#endif //CC_CONFIG_H

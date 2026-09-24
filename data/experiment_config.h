#pragma once

#ifndef H2DB_V2_EXPERIMENT_CONFIG_H
#define H2DB_V2_EXPERIMENT_CONFIG_H

// =========================================================
// Experiment switches. CMake options override the guarded defaults below.
// For non-CMake builds, pass the same numeric definitions to C++ and CUDA.
// =========================================================

#ifndef H2DB_ENABLE_LATENCY_STATS
#define H2DB_ENABLE_LATENCY_STATS 1
#endif

#ifndef H2DB_ENABLE_PREFETCH
#define H2DB_ENABLE_PREFETCH 1
#endif

// Optional TPCC Payment balance validation and transaction-wide write filtering.
#ifndef H2DB_SUBSTREAM_ENABLE_CUSTOMER_VALIDATION
#define H2DB_SUBSTREAM_ENABLE_CUSTOMER_VALIDATION 0
#endif
#if H2DB_SUBSTREAM_ENABLE_CUSTOMER_VALIDATION != 0 && H2DB_SUBSTREAM_ENABLE_CUSTOMER_VALIDATION != 1
#error "H2DB_SUBSTREAM_ENABLE_CUSTOMER_VALIDATION must be 0 or 1"
#endif
// Permissive experimental bound: retain validation without rejecting generated
// TPCC Payments (amounts 1..5, initially zero balances). Tighten only for abort tests.
#ifndef H2DB_SUBSTREAM_CUSTOMER_BALANCE_MIN
#define H2DB_SUBSTREAM_CUSTOMER_BALANCE_MIN -1.0e30
#endif

#ifndef H2DB_SUBSTREAM_ENABLE_CPU_ASSIST
#define H2DB_SUBSTREAM_ENABLE_CPU_ASSIST 1
#endif

#ifndef H2DB_SUBSTREAM_ENABLE_OVERLAP
#define H2DB_SUBSTREAM_ENABLE_OVERLAP 1
#endif

#ifndef H2DB_SUBSTREAM_ENABLE_EVENT_STATS
#define H2DB_SUBSTREAM_ENABLE_EVENT_STATS 1
#endif

#ifndef H2DB_SUBSTREAM_ENABLE_SERIALIZATION
#define H2DB_SUBSTREAM_ENABLE_SERIALIZATION 1
#endif

#if H2DB_ENABLE_LATENCY_STATS != 0 && H2DB_ENABLE_LATENCY_STATS != 1
#error "H2DB_ENABLE_LATENCY_STATS must be 0 or 1"
#endif
#if H2DB_SUBSTREAM_ENABLE_EVENT_STATS != 0 && H2DB_SUBSTREAM_ENABLE_EVENT_STATS != 1
#error "H2DB_SUBSTREAM_ENABLE_EVENT_STATS must be 0 or 1"
#endif
#if H2DB_SUBSTREAM_ENABLE_SERIALIZATION != 0 && H2DB_SUBSTREAM_ENABLE_SERIALIZATION != 1
#error "H2DB_SUBSTREAM_ENABLE_SERIALIZATION must be 0 or 1"
#endif

#ifndef H2DB_SUBSTREAM_ENABLE_YCSB_BREAKDOWN
// #define H2DB_SUBSTREAM_ENABLE_YCSB_BREAKDOWN 1
#endif

// Record every completed SUBStream YCSB batch; export after workers join.
// Independent of shard migration, hotspot shifting and aggregate statistics.
#ifndef H2DB_YCSB_ENABLE_BATCH_TIMELINE
#define H2DB_YCSB_ENABLE_BATCH_TIMELINE 0
#endif
#if H2DB_YCSB_ENABLE_BATCH_TIMELINE != 0 && H2DB_YCSB_ENABLE_BATCH_TIMELINE != 1
#error "H2DB_YCSB_ENABLE_BATCH_TIMELINE must be 0 or 1"
#endif

#ifndef H2DB_YCSB_ENABLE_HOTSPOT
#define H2DB_YCSB_ENABLE_HOTSPOT 0
#endif

#ifndef H2DB_YCSB_HOTSPOT_HOTSET_PERCENT
#define H2DB_YCSB_HOTSPOT_HOTSET_PERCENT 1
#endif

#ifndef H2DB_YCSB_HOTSPOT_ACCESS_PERCENT
#define H2DB_YCSB_HOTSPOT_ACCESS_PERCENT 80
#endif

#ifndef H2DB_YCSB_ENABLE_CONTENTION_STATS
// #define H2DB_YCSB_ENABLE_CONTENTION_STATS 1
#endif

#ifndef H2DB_YCSB_PRINT_EXPERIMENT_CONFIG
// #define H2DB_YCSB_PRINT_EXPERIMENT_CONFIG 1
#endif

#ifndef H2DB_YCSB_ENABLE_CONTENTION_SWEEP
// #define H2DB_YCSB_ENABLE_CONTENTION_SWEEP 1
#endif

#ifndef H2DB_YCSB_CONTENTION_SWEEP_BATCHES_PER_PHASE
#define H2DB_YCSB_CONTENTION_SWEEP_BATCHES_PER_PHASE 256
#endif

#ifndef H2DB_YCSB_CONTENTION_SWEEP_TXN_DIST_LOW
#define H2DB_YCSB_CONTENTION_SWEEP_TXN_DIST_LOW 0.1
#endif

#ifndef H2DB_YCSB_CONTENTION_SWEEP_TXN_DIST_MID
#define H2DB_YCSB_CONTENTION_SWEEP_TXN_DIST_MID 0.5
#endif

#ifndef H2DB_YCSB_CONTENTION_SWEEP_TXN_DIST_HIGH
#define H2DB_YCSB_CONTENTION_SWEEP_TXN_DIST_HIGH 0.9
#endif

#ifndef H2DB_SUBSTREAM_POPULAR_KEY_THRESHOLD
#define H2DB_SUBSTREAM_POPULAR_KEY_THRESHOLD 32
#endif

// Out-of-core YCSB experiment. Budget covers resident table rows, not query/CUB
// buffers. Leave headroom below physical VRAM for those allocations.
#ifndef H2DB_YCSB_ENABLE_OOC_EXPERIMENT
#define H2DB_YCSB_ENABLE_OOC_EXPERIMENT 0
#endif
#ifndef H2DB_YCSB_GPU_TABLE_LIMIT_MB
#define H2DB_YCSB_GPU_TABLE_LIMIT_MB 4096ULL
#endif
#if H2DB_YCSB_ENABLE_OOC_EXPERIMENT != 0 && H2DB_YCSB_ENABLE_OOC_EXPERIMENT != 1
#error "H2DB_YCSB_ENABLE_OOC_EXPERIMENT must be 0 or 1"
#endif
#if H2DB_YCSB_GPU_TABLE_LIMIT_MB <= 0
#error "H2DB_YCSB_GPU_TABLE_LIMIT_MB must be positive"
#endif
// One switch selects shard classification and disables synthetic hotspot motion.
#if H2DB_YCSB_ENABLE_OOC_EXPERIMENT
#undef H2DB_YCSB_ENABLE_SHARD_MIGRATION_EXPERIMENT
#define H2DB_YCSB_ENABLE_SHARD_MIGRATION_EXPERIMENT 1
#undef H2DB_YCSB_MIGRATION_SHIFT_WORKLOAD
#define H2DB_YCSB_MIGRATION_SHIFT_WORKLOAD 0
#undef H2DB_YCSB_ENABLE_HOTSPOT
#define H2DB_YCSB_ENABLE_HOTSPOT 0
#undef H2DB_YCSB_ENABLE_CONTENTION_SWEEP
#define H2DB_YCSB_ENABLE_CONTENTION_SWEEP 0
#endif

// Entire SUBStream YCSB shard migration experiment (0 preserves legacy paths).
#ifndef H2DB_YCSB_ENABLE_SHARD_MIGRATION_EXPERIMENT
#define H2DB_YCSB_ENABLE_SHARD_MIGRATION_EXPERIMENT 1
#endif
#ifndef H2DB_YCSB_MIGRATION_SCRAMBLE_KEYS
#define H2DB_YCSB_MIGRATION_SCRAMBLE_KEYS 0
#endif
#ifndef H2DB_YCSB_MIGRATION_BATCHES_PER_PHASE
#define H2DB_YCSB_MIGRATION_BATCHES_PER_PHASE 256
#endif
#ifndef H2DB_YCSB_MIGRATION_STEP_SHARDS
#define H2DB_YCSB_MIGRATION_STEP_SHARDS 1
#endif
#ifndef H2DB_YCSB_MIGRATION_ACCESS_THRESHOLD
// Per-key UPDATE frequency in one batch; READs never contribute to hotness.
// Any key strictly above this makes its whole shard hot.
#define H2DB_YCSB_MIGRATION_ACCESS_THRESHOLD H2DB_SUBSTREAM_POPULAR_KEY_THRESHOLD
#endif
#ifndef H2DB_YCSB_MIGRATION_FULL_ROWS
// 0: mirror txn_id from accepted results; migrate only mutable shard state.
// 1: copy complete rows directly to/from the CPU table, including payload fields.
#define H2DB_YCSB_MIGRATION_FULL_ROWS 0
#endif
#ifndef H2DB_YCSB_MIGRATION_LOG
#define H2DB_YCSB_MIGRATION_LOG 0
#endif
#ifndef H2DB_YCSB_MIGRATION_SHIFT_WORKLOAD
#define H2DB_YCSB_MIGRATION_SHIFT_WORKLOAD 0
#endif
// Fixed decimal 1k rows, including a possibly shorter final shard.
#define H2DB_YCSB_MIGRATION_SHARD_ROWS 1000ULL
#if H2DB_YCSB_ENABLE_SHARD_MIGRATION_EXPERIMENT != 0 && H2DB_YCSB_ENABLE_SHARD_MIGRATION_EXPERIMENT != 1
#error "H2DB_YCSB_ENABLE_SHARD_MIGRATION_EXPERIMENT must be 0 or 1"
#endif
#if H2DB_YCSB_ENABLE_SHARD_MIGRATION_EXPERIMENT
#if !H2DB_SUBSTREAM_ENABLE_CPU_ASSIST
#error "YCSB shard migration requires CPU assist"
#endif
#if H2DB_YCSB_MIGRATION_BATCHES_PER_PHASE <= 0 || H2DB_YCSB_MIGRATION_STEP_SHARDS < 0 || H2DB_YCSB_MIGRATION_ACCESS_THRESHOLD < 0
#error "Invalid YCSB migration parameters"
#endif
#if (H2DB_YCSB_MIGRATION_FULL_ROWS != 0 && H2DB_YCSB_MIGRATION_FULL_ROWS != 1) || (H2DB_YCSB_MIGRATION_SHIFT_WORKLOAD != 0 && H2DB_YCSB_MIGRATION_SHIFT_WORKLOAD != 1)
#error "YCSB migration mode switches must be 0 or 1"
#endif
#if H2DB_YCSB_MIGRATION_SCRAMBLE_KEYS != 0 && H2DB_YCSB_MIGRATION_SCRAMBLE_KEYS != 1
#error "H2DB_YCSB_MIGRATION_SCRAMBLE_KEYS must be 0 or 1"
#endif
#endif

// =========================================================
// Backward-compatible macro aliases
// Keep legacy #ifdef sites working while moving all knobs here.
// =========================================================

#if H2DB_ENABLE_PREFETCH
#define ENABLE_PREFETCH 1
#endif

#if H2DB_SUBSTREAM_ENABLE_CPU_ASSIST
#define ENABLE_CPU 1
#endif

#if H2DB_SUBSTREAM_ENABLE_OVERLAP
#define ENABLE_OVERLAP 1
#endif

#if H2DB_SUBSTREAM_ENABLE_YCSB_BREAKDOWN
#define SUBSTREAM_YCSB_BREAKDOWN 1
#endif

#define SUBSTREAM_POPULAR_KEY_THRESHOLD H2DB_SUBSTREAM_POPULAR_KEY_THRESHOLD

#endif // H2DB_V2_EXPERIMENT_CONFIG_H

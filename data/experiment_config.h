#pragma once

#ifndef H2DB_V2_EXPERIMENT_CONFIG_H
#define H2DB_V2_EXPERIMENT_CONFIG_H

// =========================================================
// Manual Experiment Switches
// Edit these macros directly to switch experiment behavior.
// =========================================================

#ifndef H2DB_ENABLE_LATENCY_STATS
#define H2DB_ENABLE_LATENCY_STATS 1
#endif

#ifndef H2DB_ENABLE_PREFETCH
#define H2DB_ENABLE_PREFETCH 1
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

#ifndef H2DB_SUBSTREAM_ENABLE_YCSB_BREAKDOWN
// #define H2DB_SUBSTREAM_ENABLE_YCSB_BREAKDOWN 1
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

#ifndef H2DB_SUBSTREAM_POPULAR_KEY_THRESHOLD
#define H2DB_SUBSTREAM_POPULAR_KEY_THRESHOLD 8
#endif

// =========================================================
// Backward-compatible macro aliases
// Keep legacy #ifdef sites working while moving all knobs here.
// =========================================================

#if H2DB_ENABLE_LATENCY_STATS
// #define LATENCY_STATISTICS 1
#endif

#if H2DB_ENABLE_PREFETCH
#define ENABLE_PREFETCH 1
#endif

#if H2DB_SUBSTREAM_ENABLE_CPU_ASSIST
#define ENABLE_CPU 1
#endif

#if H2DB_SUBSTREAM_ENABLE_OVERLAP
// #define ENABLE_OVERLAP 1
#endif

#ifndef H2DB_SUBSTREAM_ENABLE_SERIALIZATION
// #define H2DB_SUBSTREAM_ENABLE_SERIALIZATION 1
#endif

#if H2DB_SUBSTREAM_ENABLE_EVENT_STATS
// #define EVENT_STATISTICS 1
#endif

#if H2DB_SUBSTREAM_ENABLE_YCSB_BREAKDOWN
#define SUBSTREAM_YCSB_BREAKDOWN 1
#endif

#define SUBSTREAM_POPULAR_KEY_THRESHOLD H2DB_SUBSTREAM_POPULAR_KEY_THRESHOLD

#endif // H2DB_V2_EXPERIMENT_CONFIG_H

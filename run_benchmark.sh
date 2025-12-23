#!/bin/bash

# ==============================================================================
# Script Name: run_benchmarks.sh
# Description: Automated benchmark suite for H2DB (TPC-C & YCSB)
# Author:      DevOps Engineer
# Created:     $(date +%Y-%m-%d)
# ==============================================================================

# 1. 严格模式 (Strict Mode)
set -euo pipefail

# 2. 全局常量配置 (Configuration)
readonly EXECUTABLE="./cmake-build-release/H2DB"
readonly OUTPUT_DIR="results"
readonly TIMESTAMP=$(date +%Y%m%d_%H%M%S)
readonly LOG_FILE="${OUTPUT_DIR}/benchmark_${TIMESTAMP}.log"

# 颜色定义
readonly COLOR_RESET="\033[0m"
readonly COLOR_INFO="\033[32m"    # Green
readonly COLOR_WARN="\033[33m"    # Yellow
readonly COLOR_ERR="\033[31m"     # Red

# 硬件与默认参数限制
readonly MAX_THREADS=12
readonly DURATION=10

# 协议定义 (CC IDs)
# CPU Group: use-gpu=0
readonly CPU_CC_IDS=(0 5)
readonly CPU_CC_NAMES=("SILO" "NO_WAIT")

# GPU Group: use-gpu=1
readonly GPU_CC_IDS=(7 8 9 11)
readonly GPU_CC_NAMES=("LTPG" "GACCO" "EPIC" "SUBSTREAM")

# 3. 辅助函数 (Helper Functions)

log_info() {
    local msg="[INFO] $(date +'%Y-%m-%d %H:%M:%S') - $1"
    echo -e "${COLOR_INFO}${msg}${COLOR_RESET}"
    echo "$msg" >> "$LOG_FILE"
}

log_warn() {
    local msg="[WARN] $(date +'%Y-%m-%d %H:%M:%S') - $1"
    echo -e "${COLOR_WARN}${msg}${COLOR_RESET}"
    echo "$msg" >> "$LOG_FILE"
}

log_error() {
    local msg="[ERROR] $(date +'%Y-%m-%d %H:%M:%S') - $1"
    echo -e "${COLOR_ERR}${msg}${COLOR_RESET}" >&2
    echo "$msg" >> "$LOG_FILE"
}

cleanup() {
    # 脚本退出时的清理工作
    if [ $? -ne 0 ]; then
        log_warn "Script interrupted or failed. Check logs at $LOG_FILE"
    else
        log_info "Script finished successfully."
    fi
}
trap cleanup EXIT

check_prerequisites() {
    mkdir -p "$OUTPUT_DIR"
    if [ ! -f "$EXECUTABLE" ]; then
        log_error "Executable not found at: $EXECUTABLE"
        log_error "Please build the project first."
        exit 1
    fi
}

usage() {
    cat <<EOF
Usage: $(basename "$0") [OPTIONS]

Run comprehensive H2DB benchmarks for TPC-C and YCSB.

Options:
  -h, --help      Show this help message and exit
  -d, --dry-run   Print commands without executing them

Examples:
  ./$(basename "$0")            # Run full benchmark suite
  ./$(basename "$0") --dry-run  # Preview execution plan
EOF
}

# 4. 核心执行逻辑 (Core Logic)

# 参数: benchmark_type, cc, use_gpu, threads, scale_factor, batch_size, txn_rate, txn_dist, read_ratio
run_test() {
    local bench_type=$1
    local cc=$2
    local gpu=$3
    local thd=$4
    local sf=$5
    local batch=$6
    local t_rate=$7
    local t_dist=$8
    local r_ratio=$9

    local bench_name=""
    if [ "$bench_type" -eq 0 ]; then bench_name="TPCC"; else bench_name="YCSB"; fi

    log_info "Running: $bench_name | CC=$cc | GPU=$gpu | Thd=$thd | SF=$sf | Batch=$batch | Rate=$t_rate | Dist=$t_dist | Read=$r_ratio"

    if [ "${DRY_RUN:-0}" -eq 1 ]; then
        return
    fi

    set +e # 允许单个测试失败而不中断整个脚本
    $EXECUTABLE \
        --benchmark "$bench_type" \
        --cc "$cc" \
        --use-gpu "$gpu" \
        --threads "$thd" \
        --scale-factor "$sf" \
        --batch-size "$batch" \
        --txn-rate "$t_rate" \
        --txn-dist "$t_dist" \
        --read-ratio "$r_ratio" \
        --duration "$DURATION" \
        >> "$LOG_FILE" 2>&1

    local status=$?
    set -e

    if [ $status -ne 0 ]; then
        log_error "Test failed with exit code $status. See log for details."
    fi
}

# 5. 实验编排 (Experiment Orchestration)

run_ycsb_experiments() {
    log_info "=== Starting YCSB Experiments ==="

    # YCSB 参数空间
    local bench_type=1
    local sf=4                  # 4M rows
    local batch_sizes=(1024)    # 默认 Batch
    local threads=(12)          # 默认跑满

    # YCSB 特有变量排列
    # Read Ratio: 0.5 (默认), 0.9 (读多), 0.0 (全写)
    local read_ratios=(0.5 0.9 0.0)
    # Txn Dist (Zipfian): 0.5 (默认), 0.9 (高竞争), 0.0 (Uniform)
    local txn_dists=(0.5 0.9 0.0)

    # 循环逻辑
    # 1. 遍历 CPU 协议 (GPU=0)
    for cc in "${CPU_CC_IDS[@]}"; do
        for rr in "${read_ratios[@]}"; do
            for dist in "${txn_dists[@]}"; do
                # CPU 忽略 batch-size，这里传默认值或0
                run_test "$bench_type" "$cc" 0 "$MAX_THREADS" "$sf" 0 0.5 "$dist" "$rr"
            done
        done
    done

    # 2. 遍历 GPU 协议 (GPU=1)
    # 增加 Batch Size 维度测试
    local gpu_batches=(512 1024 2048 4096 8192 16384)

    for cc in "${GPU_CC_IDS[@]}"; do
        # 维度 A: 标准参数下的 Batch Size 敏感度
        for batch in "${gpu_batches[@]}"; do
             run_test "$bench_type" "$cc" 1 "$MAX_THREADS" "$sf" "$batch" 0.5 0.5 0.5
        done

        # 维度 B: 固定 Batch=1024，测试 Read Ratio 和 Skew
        for rr in "${read_ratios[@]}"; do
            for dist in "${txn_dists[@]}"; do
                # 避免重复跑默认情况 (0.5/0.5 在上面Batch循环里跑过了，这里可以根据需要去重，或者全跑)
                run_test "$bench_type" "$cc" 1 "$MAX_THREADS" "$sf" 1024 0.5 "$dist" "$rr"
            done
        done

        # 维度 C: 线程扩展性 (Scaling Threads)
        local scaling_threads=(1 4 8 12)
        for thd in "${scaling_threads[@]}"; do
             run_test "$bench_type" "$cc" 1 "$thd" "$sf" 1024 0.5 0.5 0.5
        done
    done
}

run_tpcc_experiments() {
    log_info "=== Starting TPC-C Experiments ==="

    # TPCC 参数空间
    local bench_type=0
    local sf=16                 # 16 Warehouses
    local batch=1024            # 固定 Batch
    local threads=12            # 固定 Threads

    # TPCC 特有变量: NewOrder Rate (--txn-rate)
    local txn_rates=(0.5 0.8 1.0) # 50%, 80%, 100% NewOrder

    # 1. 遍历 CPU 协议
    for cc in "${CPU_CC_IDS[@]}"; do
        for rate in "${txn_rates[@]}"; do
            # TPCC 不使用 txn-dist 和 read-ratio，传默认值
            run_test "$bench_type" "$cc" 0 "$threads" "$sf" 0 "$rate" 0.5 0.5
        done
    done

    # 2. 遍历 GPU 协议
    for cc in "${GPU_CC_IDS[@]}"; do
        for rate in "${txn_rates[@]}"; do
            run_test "$bench_type" "$cc" 1 "$threads" "$sf" "$batch" "$rate" 0.5 0.5
        done
    done
}

# 6. 主程序入口 (Main)

main() {
    # 解析命令行参数
    while [[ $# -gt 0 ]]; do
        case $1 in
            -h|--help)
                usage
                exit 0
                ;;
            -d|--dry-run)
                export DRY_RUN=1
                log_warn "Dry-run mode enabled. No commands will be executed."
                shift
                ;;
            *)
                log_error "Unknown option: $1"
                usage
                exit 1
                ;;
        esac
    done

    check_prerequisites

    log_info "Starting Benchmark Suite..."
    log_info "Logs will be saved to: $LOG_FILE"

    # 执行实验
    run_ycsb_experiments
    run_tpcc_experiments

    log_info "All benchmarks completed."
}

main "$@"

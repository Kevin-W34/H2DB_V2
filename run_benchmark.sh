#!/bin/bash

# ==============================================================================
# Script Name: run_benchmarks.sh
# Description: Automated benchmark suite for H2DB (TPC-C & YCSB)
#              Outputs each test to a separate file.
# Author:      DevOps Engineer
# Created:     $(date +%Y-%m-%d)
# ==============================================================================

# 1. 严格模式 (Strict Mode)
set -euo pipefail

# 2. 全局常量配置 (Configuration)
readonly EXECUTABLE="./cmake-build-release/H2DB"
readonly OUTPUT_DIR="results/$(date +%Y%m%d_%H%M%S)" # 为每次运行创建一个带时间戳的子目录
readonly MASTER_LOG="${OUTPUT_DIR}/master_execution.log"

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
readonly CPU_CC_NAMES=("SILO" "NO_WAIT") # 仅用于日志显示，逻辑中用ID

# GPU Group: use-gpu=1
readonly GPU_CC_IDS=(7 8 9 11)
readonly GPU_CC_NAMES=("LTPG" "GACCO" "EPIC" "SUBSTREAM")

# 3. 辅助函数 (Helper Functions)

log_info() {
    local msg="[INFO] $(date +'%Y-%m-%d %H:%M:%S') - $1"
    echo -e "${COLOR_INFO}${msg}${COLOR_RESET}"
    echo "$msg" >> "$MASTER_LOG"
}

log_warn() {
    local msg="[WARN] $(date +'%Y-%m-%d %H:%M:%S') - $1"
    echo -e "${COLOR_WARN}${msg}${COLOR_RESET}"
    echo "$msg" >> "$MASTER_LOG"
}

log_error() {
    local msg="[ERROR] $(date +'%Y-%m-%d %H:%M:%S') - $1"
    echo -e "${COLOR_ERR}${msg}${COLOR_RESET}" >&2
    echo "$msg" >> "$MASTER_LOG"
}

cleanup() {
    # 脚本退出时的清理工作
    if [ $? -ne 0 ]; then
        log_warn "Script interrupted or failed. Check logs in $OUTPUT_DIR"
    else
        log_info "Script finished successfully."
    fi
}
trap cleanup EXIT

check_prerequisites() {
    # 创建带时间戳的目录
    mkdir -p "$OUTPUT_DIR"
    touch "$MASTER_LOG"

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
Each test result is saved to a separate file in $OUTPUT_DIR.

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

    # --- 文件名生成逻辑 ---
    # 格式: Bench_CC_GPU_Thd_SF_Batch_Rate_Dist_Read.txt
    # 示例: YCSB_CC7_GPU1_Thd12_SF4_Batch1024_Rate0.5_Dist0.9_Read0.5.txt
    local filename="${bench_name}_CC${cc}_GPU${gpu}_Thd${thd}_SF${sf}"

    # 根据不同 Benchmark 添加特定后缀，保持文件名整洁
    if [ "$bench_type" -eq 0 ]; then
        # TPCC 关注 txn-rate
        filename="${filename}_Batch${batch}_Rate${t_rate}.txt"
    else
        # YCSB 关注 dist 和 read-ratio
        filename="${filename}_Batch${batch}_Dist${t_dist}_Read${r_ratio}.txt"
    fi

    local filepath="${OUTPUT_DIR}/${filename}"

    log_info "Running: $bench_name | CC=$cc | GPU=$gpu => $filename"

    if [ "${DRY_RUN:-0}" -eq 1 ]; then
        return
    fi

    # 记录该文件的元数据头部
    echo "Command: $EXECUTABLE --benchmark $bench_type --cc $cc --use-gpu $gpu --threads $thd --scale-factor $sf --batch-size $batch --txn-rate $t_rate --txn-dist $t_dist --read-ratio $r_ratio --duration $DURATION" > "$filepath"
    echo "Start Time: $(date)" >> "$filepath"
    echo "---------------------------------------------------" >> "$filepath"

    set +e # 允许单个测试失败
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
        >> "$filepath" 2>&1

    local status=$?
    set -e

    if [ $status -ne 0 ]; then
        log_error "Test failed: $filename (Exit Code: $status)"
        echo "!!! TEST FAILED (Exit Code: $status) !!!" >> "$filepath"
    else
        echo "---------------------------------------------------" >> "$filepath"
        echo "End Time: $(date)" >> "$filepath"
    fi
}

# 5. 实验编排 (Experiment Orchestration)

run_ycsb_experiments() {
    log_info "=== Starting YCSB Experiments ==="

    # YCSB 参数空间
    local bench_type=1
    local sf=4                  # 4M rows
    local threads=(12)          # 默认跑满

    # YCSB 特有变量排列
    local read_ratios=(0.5 0.9 0.0)
    local txn_dists=(0.5 0.9 0.0)

    # 1. 遍历 CPU 协议 (GPU=0)
    for cc in "${CPU_CC_IDS[@]}"; do
        for rr in "${read_ratios[@]}"; do
            for dist in "${txn_dists[@]}"; do
                # CPU Batch 设为 0 以示区别
                run_test "$bench_type" "$cc" 0 "$MAX_THREADS" "$sf" 0 0.5 "$dist" "$rr"
            done
        done
    done

    # 2. 遍历 GPU 协议 (GPU=1)
    local gpu_batches=(512 1024 2048 4096 8192 16384)

    for cc in "${GPU_CC_IDS[@]}"; do
        # 维度 A: Batch Size 敏感度 (固定 Read=0.5, Dist=0.5)
        for batch in "${gpu_batches[@]}"; do
             run_test "$bench_type" "$cc" 1 "$MAX_THREADS" "$sf" "$batch" 0.5 0.5 0.5
        done

        # 维度 B: Read Ratio 和 Skew (固定 Batch=1024)
        for rr in "${read_ratios[@]}"; do
            for dist in "${txn_dists[@]}"; do
                # 去重检查：如果上面循环已经跑过 Batch=1024, Read=0.5, Dist=0.5，这里其实可以跳过
                # 但为了逻辑简单，这里保留全跑，或者你可以手动加 if 判断
                if [[ "$rr" == "0.5" && "$dist" == "0.5" ]]; then
                    continue # 已经在维度A里跑过了
                fi
                run_test "$bench_type" "$cc" 1 "$MAX_THREADS" "$sf" 1024 0.5 "$dist" "$rr"
            done
        done

        # 维度 C: 线程扩展性 (固定 Batch=1024, Read=0.5, Dist=0.5)
        local scaling_threads=(1 4 8) # 12 已经在维度A里跑过了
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
    local txn_rates=(0.5 0.8 1.0) # 50%, 80%, 100% NewOrder

    # 1. 遍历 CPU 协议
    for cc in "${CPU_CC_IDS[@]}"; do
        for rate in "${txn_rates[@]}"; do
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
    log_info "Results will be saved to directory: $OUTPUT_DIR"

    # 执行实验
    run_ycsb_experiments
    run_tpcc_experiments

    log_info "All benchmarks completed. Check $OUTPUT_DIR for results."
}

main "$@"

#!/bin/bash

# ==============================================================================
# Script Name: run_benchmarks.sh
# Description: H2DB 自动化基准测试套件 (TPC-C & YCSB)
# Author:      DevOps Engineer
# ==============================================================================

set -euo pipefail

# === 全局变量初始化 ===
# 必须放在最前面，防止未定义错误
DRY_RUN=0

readonly EXECUTABLE="./cmake-build-release/H2DB"
readonly BASE_OUTPUT_DIR="results"
readonly TIMESTAMP=$(date +%Y%m%d_%H%M%S)
readonly OUTPUT_DIR="${BASE_OUTPUT_DIR}/${TIMESTAMP}"
readonly MASTER_LOG="${OUTPUT_DIR}/master_execution.log"

# 颜色定义
readonly COLOR_RESET="\033[0m"
readonly COLOR_INFO="\033[32m"    # Green
readonly COLOR_WARN="\033[33m"    # Yellow
readonly COLOR_ERR="\033[31m"     # Red

# === 核心测试参数 ===
readonly DURATION=10
readonly THREAD_LIST=(1 4 8 16 32)
readonly CPU_CC_IDS=() # 0 3 5
readonly GPU_CC_IDS=(7 9 11) # 7 8 9 11

# === 3. 辅助函数 (Helper Functions) ===

# [修复点 1] 安全的日志函数
# 逻辑：总是输出到屏幕。只有当 OUTPUT_DIR 存在时，才写入文件。
log_info() {
    local msg="[INFO] $(date +'%Y-%m-%d %H:%M:%S') - $1"
    echo -e "${COLOR_INFO}${msg}${COLOR_RESET}"
    if [ -d "$OUTPUT_DIR" ]; then
        echo "$msg" >> "$MASTER_LOG"
    fi
}

log_warn() {
    local msg="[WARN] $(date +'%Y-%m-%d %H:%M:%S') - $1"
    echo -e "${COLOR_WARN}${msg}${COLOR_RESET}"
    if [ -d "$OUTPUT_DIR" ]; then
        echo "$msg" >> "$MASTER_LOG"
    fi
}

log_error() {
    local msg="[ERROR] $(date +'%Y-%m-%d %H:%M:%S') - $1"
    echo -e "${COLOR_ERR}${msg}${COLOR_RESET}" >&2
    if [ -d "$OUTPUT_DIR" ]; then
        echo "$msg" >> "$MASTER_LOG"
    fi
}

# [修复点 2] 清理函数防报错
cleanup() {
    local exit_code=$?
    if [ $exit_code -ne 0 ]; then
        # 只有在非 Dry-run 且目录存在时才提示检查日志
        if [ "$DRY_RUN" -eq 0 ] && [ -d "$OUTPUT_DIR" ]; then
            log_warn "Script interrupted or failed with code $exit_code."
            log_warn "Check logs in: $OUTPUT_DIR"
        fi
    else
        if [ "$DRY_RUN" -eq 0 ]; then
            log_info "Script finished successfully."
        fi
    fi
}
trap cleanup EXIT

check_prerequisites() {
    if [ "$DRY_RUN" -eq 0 ]; then
        mkdir -p "$OUTPUT_DIR"
        touch "$MASTER_LOG"

        if [ ! -f "$EXECUTABLE" ]; then
            log_error "Executable not found at: $EXECUTABLE"
            exit 1
        fi
    else
        # Dry Run 模式下不创建目录，仅打印提示
        log_info "Dry Run Mode: Skipping directory creation."
    fi
}

usage() {
    cat <<EOF
Usage: $(basename "$0") [OPTIONS]
Options:
  -h, --help      Show this help message
  -d, --dry-run   Print commands without executing
EOF
}

# === 4. 核心执行逻辑 ===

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

    local filename="${bench_name}_CC${cc}_GPU${gpu}_Thd${thd}_SF${sf}"
    if [ "$bench_type" -eq 0 ]; then
        filename="${filename}_Batch${batch}_Rate${t_rate}.txt"
    else
        filename="${filename}_Batch${batch}_Dist${t_dist}_Read${r_ratio}.txt"
    fi

    local filepath="${OUTPUT_DIR}/${filename}"

    # [修改点] Running 日志现在包含完整参数列表
    log_info "Running: $bench_name | CC=$cc | GPU=$gpu | Thd=$thd | SF=$sf | Batch=$batch | Rate=$t_rate | Dist=$t_dist | Read=$r_ratio | Dur=$DURATION"

    # [修改点] Dry Run 打印完整的参数列表
    if [ "$DRY_RUN" -eq 1 ]; then
        echo "  [DRY-RUN CMD] $EXECUTABLE --benchmark $bench_type --cc $cc --use-gpu $gpu --threads $thd --scale-factor $sf --batch-size $batch --txn-rate $t_rate --txn-dist $t_dist --read-ratio $r_ratio --duration $DURATION"
        return
    fi

    # 正常执行逻辑
    {
        echo "Command: $EXECUTABLE --benchmark $bench_type --cc $cc --use-gpu $gpu --threads $thd --scale-factor $sf --batch-size $batch --txn-rate $t_rate --txn-dist $t_dist --read-ratio $r_ratio --duration $DURATION"
        echo "Start Time: $(date)"
        echo "---------------------------------------------------"
    } > "$filepath"

    set +e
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

# === 5. 实验编排 ===

run_ycsb_experiments() {
    log_info "=== Starting YCSB Experiments ==="
    local bench_type=1
    local sfs=(1)
    local read_ratios=(0.0 0.5 0.9)
    local txn_dists=(0.0 0.5 0.9)

    # CPU
    for cc in "${CPU_CC_IDS[@]}"; do
        for thd in "${THREAD_LIST[@]}"; do
            for sf in "${sfs[@]}"; do
                for rr in "${read_ratios[@]}"; do
                    for dist in "${txn_dists[@]}"; do
                        run_test "$bench_type" "$cc" 0 "$thd" "$sf" 0 0.5 "$dist" "$rr"
                      done
                done
            done
        done
    done

    # GPU
    local gpu_batches=(512 1024 2048 4096 8192)
    for cc in "${GPU_CC_IDS[@]}"; do
        for thd in "${THREAD_LIST[@]}"; do
            for sf in "${sfs[@]}"; do
                for rr in "${read_ratios[@]}"; do
                    for dist in "${txn_dists[@]}"; do
                        for batch in "${gpu_batches[@]}"; do
                            run_test "$bench_type" "$cc" 1 "$thd" "$sf" "$batch" 0.5 "$dist" "$rr"
                        done
                    done
                done
            done
        done
    done
}

run_tpcc_experiments() {
    log_info "=== Starting TPC-C Experiments ==="
    local bench_type=0
    local txn_rates=(0 0.5 1.0)
    local tpcc_sfs=(8 16 32 64)
    local gpu_batches=(512 1024 2048 4096 8192 16384 32768 65536)

    # CPU
    for cc in "${CPU_CC_IDS[@]}"; do
        for thd in "${THREAD_LIST[@]}"; do
            for sf in "${tpcc_sfs[@]}"; do
                for rate in "${txn_rates[@]}"; do
                    run_test "$bench_type" "$cc" 0 "$thd" "$sf" 0 "$rate" 0.5 0.5
                done
            done
        done
    done

    # GPU
    for cc in "${GPU_CC_IDS[@]}"; do
        for thd in "${THREAD_LIST[@]}"; do
            for sf in "${tpcc_sfs[@]}"; do
                for batch in "${gpu_batches[@]}"; do
                    for rate in "${txn_rates[@]}"; do
                        run_test "$bench_type" "$cc" 1 "$thd" "$sf" "$batch" "$rate" 0.5 0.5
                    done
                done
            done
        done
    done
}

# === 6. 主程序入口 ===

main() {
    while [[ $# -gt 0 ]]; do
        case $1 in
            -h|--help) usage; exit 0 ;;
            -d|--dry-run) DRY_RUN=1; log_warn "Dry-run mode enabled."; shift ;;
            *) log_error "Unknown option: $1"; usage; exit 1 ;;
        esac
    done

    check_prerequisites

    log_info "Starting Benchmark Suite..."
#    run_ycsb_experiments
    run_tpcc_experiments
    log_info "All benchmarks completed."
}

main "$@"

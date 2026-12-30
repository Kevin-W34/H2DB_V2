#!/bin/bash

# ==============================================================================
# Script Name: run_benchmarks.sh
# Description: H2DB 自动化基准测试套件 - 支持单独运行 TPC-C 或 YCSB 并包含 ETA
# Author:      DevOps Engineer
# ==============================================================================

set -euo pipefail

# === 全局变量初始化 ===
DRY_RUN=0
# 默认不单独选中，如果都为0，则代表全跑
ENABLE_TPCC=0
ENABLE_YCSB=0
TPCC_FULL=0

readonly EXECUTABLE="${H2DB_EXECUTABLE:-./cmake-build-release/H2DB}"
readonly BASE_OUTPUT_DIR="results"
readonly TIMESTAMP=$(date +%Y%m%d_%H%M%S)
readonly OUTPUT_DIR="${BASE_OUTPUT_DIR}/${TIMESTAMP}"
readonly MASTER_LOG="${OUTPUT_DIR}/master_execution.log"

# 颜色定义
readonly COLOR_RESET="\033[0m"
readonly COLOR_INFO="\033[32m"    # Green
readonly COLOR_WARN="\033[33m"    # Yellow
readonly COLOR_ERR="\033[31m"     # Red
readonly COLOR_TIME="\033[36m"    # Cyan (用于时间显示)

# === 核心测试参数 ===
readonly DURATION=10
# [修改] 将预估开销改为 2秒 (1秒系统开销 + 1秒 sleep) 以保证初始 ETA 准确
readonly OVERHEAD=5

readonly THREAD_LIST=(1 4 8 16 32) # 1 4 8 16 32
readonly CPU_CC_IDS=(0 3 5)  # 0 3 5
readonly GPU_CC_IDS=(7 8 9 11) # 7 8 9 11

# === 进度统计变量 ===
TOTAL_TESTS=0
CURRENT_TEST_INDEX=0
COUNT_MODE=0
# === 新增：精准计时变量 ===
REAL_START_TIME=0
# === 3. 辅助函数 ===

format_time() {
    local T=$1
    local H=$((T/3600))
    local M=$(( (T%3600)/60 ))
    local S=$((T%60))
    printf "%02dh:%02dm:%02ds" $H $M $S
}

log_info() {
    if [ "$COUNT_MODE" -eq 1 ]; then return; fi
    local msg="[INFO] $(date +'%Y-%m-%d %H:%M:%S') - $1"
    echo -e "${COLOR_INFO}${msg}${COLOR_RESET}"
    if [ -d "$OUTPUT_DIR" ]; then echo "$msg" >> "$MASTER_LOG"; fi
}

log_time() {
    local msg="$1"
    echo -e "${COLOR_TIME}${msg}${COLOR_RESET}"
}

log_warn() {
    if [ "$COUNT_MODE" -eq 1 ]; then return; fi
    local msg="[WARN] $(date +'%Y-%m-%d %H:%M:%S') - $1"
    echo -e "${COLOR_WARN}${msg}${COLOR_RESET}"
    if [ -d "$OUTPUT_DIR" ]; then echo "$msg" >> "$MASTER_LOG"; fi
}

log_error() {
    local msg="[ERROR] $(date +'%Y-%m-%d %H:%M:%S') - $1"
    echo -e "${COLOR_ERR}${msg}${COLOR_RESET}" >&2
    if [ -d "$OUTPUT_DIR" ]; then echo "$msg" >> "$MASTER_LOG"; fi
}

cleanup() {
    local exit_code=$?

    # 修改：如果是正常退出(0)且在计数模式，才静默返回
    if [ "$COUNT_MODE" -eq 1 ] && [ $exit_code -eq 0 ]; then return; fi

    if [ $exit_code -ne 0 ]; then
        if [ "$DRY_RUN" -eq 0 ] && [ -d "$OUTPUT_DIR" ]; then
            log_warn "Script interrupted or failed with code $exit_code."
            log_warn "Check logs in: $OUTPUT_DIR"
        else
            # 即使是 Dry Run 或者 计数模式崩溃，也要打印错误到屏幕
            echo -e "${COLOR_ERR}[ERROR] Script failed with exit code $exit_code${COLOR_RESET}" >&2
        fi
    else
        if [ "$DRY_RUN" -eq 0 ]; then log_info "Script finished successfully."; fi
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
        log_info "Dry Run Mode: Skipping directory creation."
    fi
}

usage() {
    cat <<EOF
Usage: $(basename "$0") [OPTIONS]
Options:
  -h, --help      Show this help message
  --tpcc          Run only TPC-C benchmarks
  --tpcc-full 0|1 TPC-C mode (0: simplified, default; 1: reserved full NewOrder + Payment)
  --ycsb          Run only YCSB benchmarks
  -d, --dry-run   Print commands without executing

Examples:
  bash run_benchmark.sh --tpcc --tpcc-full 1 --dry-run
  bash run_benchmark.sh --tpcc          # Run only TPC-C
  bash run_benchmark.sh --ycsb --dry-run # Dry run YCSB only
  bash run_benchmark.sh                 # Run both (Default)
EOF
}

# === 4. 核心执行逻辑 ===

run_test() {
    # 统计模式：只计数
    if [ "$COUNT_MODE" -eq 1 ]; then
        ((TOTAL_TESTS+=1))
        return
    fi

    # 2. 运行模式：计算更精准的 ETA
    ((CURRENT_TEST_INDEX+=1))

    local tests_left=$((TOTAL_TESTS - CURRENT_TEST_INDEX + 1)) # +1 包含当前正在准备运行的这一项
    local current_time=$(date +%s)
    local elapsed_seconds=$((current_time - REAL_START_TIME))

    local avg_time_per_test=0
    local estimated_seconds_left=0

    # 策略：如果是第一个测试，还没历史数据，用预估值；否则用历史平均值
    if [ "$CURRENT_TEST_INDEX" -le 1 ]; then
        # 初始猜测：用户设定的 Duration + 预估 5秒的数据加载/初始化 OverHead
        local initial_overhead=5
        estimated_seconds_left=$((tests_left * (DURATION + initial_overhead)))
    else
        # 核心逻辑：(已过去的总时间 / 已完成的测试数) * 剩余测试数
        avg_time_per_test=$(( elapsed_seconds / (CURRENT_TEST_INDEX - 1) ))

        # 为了防止 avg 为 0 (极快的情况)，设置最小兜底
        if [ "$avg_time_per_test" -le 0 ]; then avg_time_per_test=1; fi

        estimated_seconds_left=$((tests_left * avg_time_per_test))
    fi

    local eta_str=$(format_time "$estimated_seconds_left")
    local percent=$(( (CURRENT_TEST_INDEX * 100) / TOTAL_TESTS ))

    # 额外显示一个 AVG 指标，让你知道当前平均每个跑多久
    local avg_display=""
    if [ "$CURRENT_TEST_INDEX" -gt 1 ]; then
        avg_display="| Avg: ${avg_time_per_test}s/test"
    fi

    log_time ">>> Progress: [${CURRENT_TEST_INDEX}/${TOTAL_TESTS}] (${percent}%) | ETA: ${eta_str} ${avg_display}"

    local bench_type=$1
    local cc=$2
    local gpu=$3
    local thd=$4
    local sf=$5
    local batch=$6
    local t_rate=$7
    local t_dist=$8
    local r_ratio=$9

    local bench_name="YCSB"
    local -a cmd=("$EXECUTABLE" --benchmark "$bench_type" --cc "$cc" --use-gpu "$gpu"
        --threads "$thd" --scale-factor "$sf" --batch-size "$batch" --txn-rate "$t_rate"
        --txn-dist "$t_dist" --read-ratio "$r_ratio" --duration "$DURATION")
    if [ "$bench_type" -eq 0 ]; then
        bench_name="TPCC"
        if [ "$TPCC_FULL" -eq 1 ]; then bench_name="TPCC_FULL"; fi
        cmd+=(--tpcc-full "$TPCC_FULL")
    fi

    local filename="${bench_name}_CC${cc}_GPU${gpu}_Thd${thd}_SF${sf}_Batch${batch}"
    if [ "$bench_type" -eq 0 ]; then
        filename="${filename}_Rate${t_rate}.txt"
    else
        filename="${filename}_Dist${t_dist}_Read${r_ratio}.txt"
    fi

    local filepath="${OUTPUT_DIR}/${filename}"
    log_info "Running: $bench_name | CC=$cc | GPU=$gpu | Thd=$thd | SF=$sf | Dur=$DURATION"

    local command_line
    printf -v command_line '%q ' "${cmd[@]}"
    if [ "$DRY_RUN" -eq 1 ]; then
        echo "  [DRY-RUN CMD] $command_line"
        return
    fi

    {
        echo "Command: $command_line"
        echo "Start Time: $(date)"
        echo "---------------------------------------------------"
    } > "$filepath"

    local status=0
    "${cmd[@]}" >> "$filepath" 2>&1 || status=$?
    if [ "$bench_name" = "TPCC_FULL" ] && [ "$status" -eq 0 ] &&
        ! grep -Eq '^TPC-C Mode:[[:space:]]+full([[:space:]]|$)' "$filepath"; then
        log_error "Executable did not confirm full TPC-C mode. Rebuild H2DB."
        status=1
    fi
    if [ "$status" -ne 0 ]; then
        log_error "Test failed: $filename (Exit Code: $status)"
        echo "!!! TEST FAILED (Exit Code: $status) !!!" >> "$filepath"
        if [ "$bench_name" = "TPCC_FULL" ]; then
            tail -n 2 "$filepath" >&2
            return "$status"
        fi
    else
        echo "---------------------------------------------------" >> "$filepath"
        echo "End Time: $(date)" >> "$filepath"
    fi

    # === [修改] 强制休眠 1 秒 (Dry Run 除外) ===
    if [ "$DRY_RUN" -eq 0 ]; then
        sleep 1
    fi
}

# === 5. 实验定义 ===

run_ycsb_experiments() {
    if [ "$COUNT_MODE" -eq 0 ]; then log_info "=== Starting YCSB Experiments ==="; fi
    local bench_type=1
    local sfs=(1)
    local read_ratios=(0.1 0.5 0.9)
    local txn_dists=(0.1 0.5 0.9)

    # CPU
    if [ ${#CPU_CC_IDS[@]} -gt 0 ]; then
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
    fi

    # GPU
    local gpu_batches=(512 1024 2048 4096 8192 16384 32768 65536)
    if [ ${#GPU_CC_IDS[@]} -gt 0 ]; then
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
    fi
}

run_tpcc_experiments() {
    if [ "$COUNT_MODE" -eq 0 ]; then log_info "=== Starting TPC-C Experiments ==="; fi
    local bench_type=0
    local txn_rates=(0 0.5 1.0) # 0 0.5 1.0
    local tpcc_sfs=(8 16 32 64)  # 8 16 32 64
    local tpcc_gpu_batches=(512 1024 2048 4096 8192 16384 32768 65536)

    # CPU
    if [ ${#CPU_CC_IDS[@]} -gt 0 ]; then
        for cc in "${CPU_CC_IDS[@]}"; do
            for thd in "${THREAD_LIST[@]}"; do
                for sf in "${tpcc_sfs[@]}"; do
                    for rate in "${txn_rates[@]}"; do
                        run_test "$bench_type" "$cc" 0 "$thd" "$sf" 0 "$rate" 0.5 0.5
                    done
                done
            done
        done
    fi

    # GPU
    if [ ${#GPU_CC_IDS[@]} -gt 0 ]; then
        for cc in "${GPU_CC_IDS[@]}"; do
            for thd in "${THREAD_LIST[@]}"; do
                for sf in "${tpcc_sfs[@]}"; do
                    for batch in "${tpcc_gpu_batches[@]}"; do
                        for rate in "${txn_rates[@]}"; do
                            run_test "$bench_type" "$cc" 1 "$thd" "$sf" "$batch" "$rate" 0.5 0.5
                        done
                    done
                done
            done
        done
    fi
}

# 调度器：根据 flags 决定跑哪个
run_scheduler() {
    if [ "$ENABLE_TPCC" -eq 1 ] && [ "$TPCC_FULL" -eq 1 ]; then
        run_tpcc_experiments
    fi
    if [ "$ENABLE_YCSB" -eq 1 ]; then
        run_ycsb_experiments
    fi
    if [ "$ENABLE_TPCC" -eq 1 ] && [ "$TPCC_FULL" -eq 0 ]; then
        run_tpcc_experiments
    fi
}

# === 6. 主程序入口 ===

main() {
    # 参数解析
    while [[ $# -gt 0 ]]; do
        case $1 in
            -h|--help) usage; exit 0 ;;
            --tpcc) ENABLE_TPCC=1; shift ;;
            --tpcc-full)
                case "${2-}" in
                    0|1) TPCC_FULL="$2"; shift 2 ;;
                    *) log_error "--tpcc-full requires 0 or 1"; exit 1 ;;
                esac ;;
            --ycsb) ENABLE_YCSB=1; shift ;;
            -d|--dry-run) DRY_RUN=1; log_warn "Dry-run mode enabled."; shift ;;
            *) log_error "Unknown option: $1"; usage; exit 1 ;;
        esac
    done

    if [ "$TPCC_FULL" -eq 1 ] && [ "$ENABLE_TPCC" -eq 0 ]; then
        if [ "$ENABLE_YCSB" -eq 1 ]; then
            log_error "--tpcc-full 1 requires TPC-C"
            exit 1
        fi
        ENABLE_TPCC=1
    fi

    # 默认逻辑：如果都没选，就全选
    if [ "$ENABLE_TPCC" -eq 0 ] && [ "$ENABLE_YCSB" -eq 0 ]; then
        ENABLE_TPCC=1
        ENABLE_YCSB=1
        log_info "No specific benchmark selected. Running ALL."
    fi

    check_prerequisites

    # Step 1: 统计模式 (只计算用户选择的 workloads)
    log_info "Calculating workload..."
    COUNT_MODE=1
    run_scheduler

    local total_seconds=$((TOTAL_TESTS * (DURATION + OVERHEAD)))
    local total_time_str=$(format_time "$total_seconds")

    # Step 2: 正常运行模式
    COUNT_MODE=0
    # === 新增：初始化真实开始时间 ===
    REAL_START_TIME=$(date +%s)
    # 打印执行计划摘要
    local plan_msg=""
    if [ "$ENABLE_TPCC" -eq 1 ] && [ "$ENABLE_YCSB" -eq 1 ]; then plan_msg="TPC-C & YCSB";
    elif [ "$ENABLE_TPCC" -eq 1 ]; then plan_msg="TPC-C ONLY";
    elif [ "$ENABLE_YCSB" -eq 1 ]; then plan_msg="YCSB ONLY"; fi

    echo ""
    log_info "================================================"
    log_info "Execution Plan: $plan_msg"
    log_info "Total Tests:    $TOTAL_TESTS"
    log_info "Starting Execution..."
    log_info "================================================"
    echo ""

    run_scheduler

    log_info "Benchmarks completed."
}

main "$@"
#!/bin/bash

# ==========================================
# 配置区域 & 全局参数
# ==========================================

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
OUTPUT_DIR="results"
OUTPUT_FILE="${OUTPUT_DIR}/h2db_${TIMESTAMP}.txt"
EXECUTABLE="./cmake-build-release/H2DB"

mkdir -p $OUTPUT_DIR

if [ ! -f "$EXECUTABLE" ]; then
    echo "Error: Executable $EXECUTABLE not found!"
    exit 1
fi

# ------------------------------------------
# 协议定义
# ------------------------------------------
# CPU Baseline (GPU=0)
CPU_BASELINE_IDS=(0 5)
CPU_BASELINE_NAMES=("SILO" "NO_WAIT")

# GPU Targets (GPU=1) - 重点测试对象
GPU_TARGET_IDS=(7 8 9 11)
GPU_TARGET_NAMES=("LTPG" "GACCO" "EPIC" "SUBSTREAM")

# ------------------------------------------
# 默认运行参数
# ------------------------------------------
DURATION=10
MAX_THREADS=12        # 硬件限制最大线程数

# Benchmark 类型定义
BENCH_TPCC=0
BENCH_YCSB=1

# Scale Factor 定义
# YCSB: SF=4 -> 4,000,000 rows
SF_YCSB=4
# TPCC: SF=10 -> 10 Warehouses (GPU通常需要更多数据来掩盖延迟，可根据显存调整)
SF_TPCC=10

# GPU 默认配置
DEFAULT_BATCH=1024    # 2的幂次方
DEFAULT_GPU_THREADS=12 # 跑满 CPU 核心

echo "============================================" | tee $OUTPUT_FILE
echo "H2DB Benchmark Suite (Integrated Parameters)" | tee -a $OUTPUT_FILE
echo "Targets: ${GPU_TARGET_NAMES[*]}" | tee -a $OUTPUT_FILE
echo "Max Threads: $MAX_THREADS" | tee -a $OUTPUT_FILE
echo "============================================" | tee -a $OUTPUT_FILE
echo "" >> $OUTPUT_FILE

# ==========================================
# 实验 1: YCSB 基准概览 (Baseline Comparison)
# ------------------------------------------
# 目的: 在标准 YCSB 负载下对比 CPU 和 GPU 协议
# 参数: YCSB (1), Read50%, Skew0.9
# ==========================================
echo ">>> [Experiment 1] YCSB Baseline (CPU vs GPU)" | tee -a $OUTPUT_FILE

# 1.1 CPU Baseline
echo "--- Part A: CPU Baselines (YCSB) ---" | tee -a $OUTPUT_FILE
for i in "${!CPU_BASELINE_IDS[@]}"; do
    cc=${CPU_BASELINE_IDS[$i]}
    name=${CPU_BASELINE_NAMES[$i]}

    echo "Running: $name (CPU), Threads=$MAX_THREADS" | tee -a $OUTPUT_FILE
    $EXECUTABLE \
        --benchmark $BENCH_YCSB \
        --cc $cc \
        --threads $MAX_THREADS \
        --scale-factor $SF_YCSB \
        --duration $DURATION \
        --use-gpu 0 \
        --read-ratio 0.5 \
        --txn-dist 0.9 \
        >> $OUTPUT_FILE 2>&1
done

# 1.2 GPU Targets Baseline
echo "--- Part B: GPU Targets (YCSB) ---" | tee -a $OUTPUT_FILE
for i in "${!GPU_TARGET_IDS[@]}"; do
    cc=${GPU_TARGET_IDS[$i]}
    name=${GPU_TARGET_NAMES[$i]}

    echo "Running: $name (GPU), Threads=$DEFAULT_GPU_THREADS, Batch=$DEFAULT_BATCH" | tee -a $OUTPUT_FILE
    $EXECUTABLE \
        --benchmark $BENCH_YCSB \
        --cc $cc \
        --threads $DEFAULT_GPU_THREADS \
        --scale-factor $SF_YCSB \
        --duration $DURATION \
        --use-gpu 1 \
        --batch-size $DEFAULT_BATCH \
        --read-ratio 0.5 \
        --txn-dist 0.9 \
        >> $OUTPUT_FILE 2>&1
done
echo "Experiment 1 Finished." | tee -a $OUTPUT_FILE
echo "" >> $OUTPUT_FILE


# ==========================================
# 实验 2: 线程扩展性 (Thread Scaling)
# ------------------------------------------
# 目的: 在 1 到 MAX(12) 线程范围内，观察吞吐量变化
# ==========================================
THREAD_SCALING=(1 4 8 12)

echo ">>> [Experiment 2] Thread Scaling (YCSB, Max 12)" | tee -a $OUTPUT_FILE

for i in "${!GPU_TARGET_IDS[@]}"; do
    cc=${GPU_TARGET_IDS[$i]}
    name=${GPU_TARGET_NAMES[$i]}

    echo "=== Testing Protocol: $name ===" | tee -a $OUTPUT_FILE

    for threads in "${THREAD_SCALING[@]}"; do
        echo "Running: $name, Threads=$threads" | tee -a $OUTPUT_FILE
        $EXECUTABLE \
            --benchmark $BENCH_YCSB \
            --cc $cc \
            --threads $threads \
            --scale-factor $SF_YCSB \
            --duration $DURATION \
            --use-gpu 1 \
            --batch-size $DEFAULT_BATCH \
            --read-ratio 0.5 \
            --txn-dist 0.9 \
            >> $OUTPUT_FILE 2>&1
    done
done
echo "Experiment 2 Finished." | tee -a $OUTPUT_FILE
echo "" >> $OUTPUT_FILE


# ==========================================
# 实验 3: Batch Size 敏感度 (Powers of 2)
# ------------------------------------------
# 目的: 测试 GPU 批处理效率，寻找 Sweet Spot
# ==========================================
BATCH_SIZES=(512 1024 2048 4096 8192)

echo ">>> [Experiment 3] Batch Size Sensitivity" | tee -a $OUTPUT_FILE

for i in "${!GPU_TARGET_IDS[@]}"; do
    cc=${GPU_TARGET_IDS[$i]}
    name=${GPU_TARGET_NAMES[$i]}

    echo "=== Testing Protocol: $name ===" | tee -a $OUTPUT_FILE

    for batch in "${BATCH_SIZES[@]}"; do
        echo "Running: $name, Batch=$batch" | tee -a $OUTPUT_FILE
        $EXECUTABLE \
            --benchmark $BENCH_YCSB \
            --cc $cc \
            --threads $DEFAULT_GPU_THREADS \
            --scale-factor $SF_YCSB \
            --duration $DURATION \
            --use-gpu 1 \
            --batch-size $batch \
            --read-ratio 0.5 \
            --txn-dist 0.9 \
            >> $OUTPUT_FILE 2>&1
    done
done
echo "Experiment 3 Finished." | tee -a $OUTPUT_FILE
echo "" >> $OUTPUT_FILE


# ==========================================
# 实验 4: YCSB 工作负载特性 (Deep Dive)
# ------------------------------------------
# 4.1: Read Ratio (读写比)
# 4.2: Txn Dist (Zipfian Skew, 数据倾斜)
# ==========================================
echo ">>> [Experiment 4] YCSB Workload Sensitivity" | tee -a $OUTPUT_FILE

READ_RATIOS=(0.0 0.5 0.9 1.0) # 0=全写, 1=全读
TXN_DISTS=(0.0 0.6 0.9 0.99)  # 0=Uniform, 0.99=High Contention

for i in "${!GPU_TARGET_IDS[@]}"; do
    cc=${GPU_TARGET_IDS[$i]}
    name=${GPU_TARGET_NAMES[$i]}

    echo "=== Deep Dive: $name ===" | tee -a $OUTPUT_FILE

    # 4.1 读写比例
    echo "--- 4.1 Varying Read Ratio (Fix Skew=0.9) ---" | tee -a $OUTPUT_FILE
    for rr in "${READ_RATIOS[@]}"; do
        echo "Running: $name, ReadRatio=$rr" | tee -a $OUTPUT_FILE
        $EXECUTABLE \
            --benchmark $BENCH_YCSB \
            --cc $cc \
            --threads $DEFAULT_GPU_THREADS \
            --scale-factor $SF_YCSB \
            --duration $DURATION \
            --use-gpu 1 \
            --batch-size $DEFAULT_BATCH \
            --read-ratio $rr \
            --txn-dist 0.9 \
            >> $OUTPUT_FILE 2>&1
    done

    # 4.2 数据倾斜 (Zipfian)
    echo "--- 4.2 Varying Skew/TxnDist (Fix ReadRatio=0.5) ---" | tee -a $OUTPUT_FILE
    for dist in "${TXN_DISTS[@]}"; do
        echo "Running: $name, TxnDist/Zipf=$dist" | tee -a $OUTPUT_FILE
        $EXECUTABLE \
            --benchmark $BENCH_YCSB \
            --cc $cc \
            --threads $DEFAULT_GPU_THREADS \
            --scale-factor $SF_YCSB \
            --duration $DURATION \
            --use-gpu 1 \
            --batch-size $DEFAULT_BATCH \
            --read-ratio 0.5 \
            --txn-dist $dist \
            >> $OUTPUT_FILE 2>&1
    done
    echo "" >> $OUTPUT_FILE
done
echo "Experiment 4 Finished." | tee -a $OUTPUT_FILE
echo "" >> $OUTPUT_FILE


# ==========================================
# 实验 5: TPC-C 性能测试 (New!)
# ------------------------------------------
# 目的: 测试 TPC-C 场景下的性能
# 参数: --benchmark 0
# 变量: --txn-rate (NewOrder 比例)
# ==========================================
echo ">>> [Experiment 5] TPC-C Performance (Varying NewOrder %)" | tee -a $OUTPUT_FILE

# NewOrder 比例: 0.5(50%), 0.8(80%), 1.0(100% NewOrder)
NEW_ORDER_RATES=(0.5 0.8 1.0)

for i in "${!GPU_TARGET_IDS[@]}"; do
    cc=${GPU_TARGET_IDS[$i]}
    name=${GPU_TARGET_NAMES[$i]}

    echo "=== TPC-C Protocol: $name ===" | tee -a $OUTPUT_FILE

    for rate in "${NEW_ORDER_RATES[@]}"; do
        echo "Running: $name, TPC-C, Warehouses=$SF_TPCC, NewOrderRate=$rate" | tee -a $OUTPUT_FILE
        $EXECUTABLE \
            --benchmark $BENCH_TPCC \
            --cc $cc \
            --threads $DEFAULT_GPU_THREADS \
            --scale-factor $SF_TPCC \
            --duration $DURATION \
            --use-gpu 1 \
            --batch-size $DEFAULT_BATCH \
            --txn-rate $rate \
            >> $OUTPUT_FILE 2>&1
    done
done

echo "============================================" | tee -a $OUTPUT_FILE
echo "All Experiments Completed." | tee -a $OUTPUT_FILE
echo "Results saved to: $OUTPUT_FILE" | tee -a $OUTPUT_FILE
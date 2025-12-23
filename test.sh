#!/bin/bash

# ==========================================
# 配置区域
# ==========================================

# 获取当前时间戳作为文件名后缀
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
OUTPUT_DIR="results"
OUTPUT_FILE="${OUTPUT_DIR}/benchmark_${TIMESTAMP}.txt"
EXECUTABLE="./cmake-build-release/H2DB" # 请确保路径正确

# 确保输出目录存在
mkdir -p $OUTPUT_DIR

# 检查可执行文件
if [ ! -f "$EXECUTABLE" ]; then
    echo "Error: Executable $EXECUTABLE not found!"
    echo "Please build the project first (e.g., cmake -DCMAKE_BUILD_TYPE=Release .. && make)."
    exit 1
fi

# 基础参数设置 (根据 parse_config.cpp 的默认值调整)
DEFAULT_DURATION=10
DEFAULT_SF=4
DEFAULT_THREADS=12 # 设置一个合理的默认线程数用于非扩展性测试

echo "============================================" | tee $OUTPUT_FILE
echo "Starting H2DB Benchmark Suite" | tee -a $OUTPUT_FILE
echo "Target Executable: $EXECUTABLE" | tee -a $OUTPUT_FILE
echo "Output File: $OUTPUT_FILE" | tee -a $OUTPUT_FILE
echo "============================================" | tee -a $OUTPUT_FILE
echo "" >> $OUTPUT_FILE

# ==========================================
# 实验 1: 并发控制 (CC) 策略对比
# ==========================================
# 假设 cc=0 是默认, cc=1, cc=2... 代表不同的算法(Silo, NOWAIT等)
# 你需要根据 cc_factory.h 里的 enum 确认具体数字对应的算法
CC_LIST=(0 1 2)

echo ">>> [Experiment 1] Concurrency Control Methods Comparison" | tee -a $OUTPUT_FILE
echo "Fixed: Threads=$DEFAULT_THREADS, GPU=Off, ReadRatio=0.5" | tee -a $OUTPUT_FILE

for cc in "${CC_LIST[@]}"; do
    echo "------------------------------------------------" | tee -a $OUTPUT_FILE
    echo "Running: CC_Method=$cc" | tee -a $OUTPUT_FILE

    $EXECUTABLE \
        --cc $cc \
        --threads $DEFAULT_THREADS \
        --scale-factor $DEFAULT_SF \
        --duration $DEFAULT_DURATION \
        --use-gpu 0 \
        --read-ratio 0.5 \
        --txn-dist 0.9 \
        >> $OUTPUT_FILE 2>&1
done
echo "Experiment 1 Finished." | tee -a $OUTPUT_FILE
echo "" >> $OUTPUT_FILE


# ==========================================
# 实验 2: CPU 扩展性 (线程数)
# ==========================================
# 固定使用一种 CC (例如 0) 和关闭 GPU
THREADS_LIST=(1 4 8 16 24 32)
TARGET_CC=0

echo ">>> [Experiment 2] CPU Scalability" | tee -a $OUTPUT_FILE
echo "Fixed: CC=$TARGET_CC, GPU=Off" | tee -a $OUTPUT_FILE

for threads in "${THREADS_LIST[@]}"; do
    echo "------------------------------------------------" | tee -a $OUTPUT_FILE
    echo "Running: Threads=$threads" | tee -a $OUTPUT_FILE

    $EXECUTABLE \
        --cc $TARGET_CC \
        --threads $threads \
        --scale-factor $DEFAULT_SF \
        --duration $DEFAULT_DURATION \
        --use-gpu 0 \
        >> $OUTPUT_FILE 2>&1
done
echo "Experiment 2 Finished." | tee -a $OUTPUT_FILE
echo "" >> $OUTPUT_FILE


# ==========================================
# 实验 3: GPU 加速与 Batch Size 影响
# ==========================================
# 对比 GPU 开启后的性能，并改变 batch-size
BATCH_SIZES=(512 1024 2048 4096)
GPU_THREADS=24 # GPU 模式下通常需要较高的线程负载来打满 Pipeline

echo ">>> [Experiment 3] GPU & Batch Size Impact" | tee -a $OUTPUT_FILE
echo "Fixed: Threads=$GPU_THREADS, CC=$TARGET_CC" | tee -a $OUTPUT_FILE

# 3.1 基准：GPU 关闭 (作为对比)
echo "--- Baseline (GPU Off) ---" | tee -a $OUTPUT_FILE
$EXECUTABLE \
    --cc $TARGET_CC \
    --threads $GPU_THREADS \
    --scale-factor $DEFAULT_SF \
    --duration $DEFAULT_DURATION \
    --use-gpu 0 \
    >> $OUTPUT_FILE 2>&1

# 3.2 测试：GPU 开启 + 不同 Batch Size
for batch in "${BATCH_SIZES[@]}"; do
    echo "------------------------------------------------" | tee -a $OUTPUT_FILE
    echo "Running: GPU=On, BatchSize=$batch" | tee -a $OUTPUT_FILE

    $EXECUTABLE \
        --cc $TARGET_CC \
        --threads $GPU_THREADS \
        --scale-factor $DEFAULT_SF \
        --duration $DEFAULT_DURATION \
        --use-gpu 1 \
        --batch-size $batch \
        >> $OUTPUT_FILE 2>&1
done
echo "Experiment 3 Finished." | tee -a $OUTPUT_FILE
echo "" >> $OUTPUT_FILE


# ==========================================
# 实验 4: YCSB 工作负载敏感度 (读写比与倾斜度)
# ==========================================
# 这里的参数主要影响 YCSB 测试部分
READ_RATIOS=(0.1 0.5 0.9 1.0) # 写密集 -> 读密集
TXN_DISTS=(0.0 0.6 0.9 0.99)  # 均匀分布 -> 高度倾斜(冲突高)

echo ">>> [Experiment 4] Workload Sensitivity (YCSB Focus)" | tee -a $OUTPUT_FILE
echo "Fixed: Threads=$DEFAULT_THREADS, GPU=Off" | tee -a $OUTPUT_FILE

# 4.1 测试读写比例的影响
echo "--- Varying Read Ratio (Fix Dist=0.9) ---" | tee -a $OUTPUT_FILE
for rr in "${READ_RATIOS[@]}"; do
    echo "Running: ReadRatio=$rr" | tee -a $OUTPUT_FILE
    $EXECUTABLE \
        --threads $DEFAULT_THREADS \
        --duration $DEFAULT_DURATION \
        --read-ratio $rr \
        --txn-dist 0.9 \
        --use-gpu 0 \
        >> $OUTPUT_FILE 2>&1
done

# 4.2 测试数据倾斜度的影响 (固定读写比 0.5)
echo "--- Varying Data Skew (Fix ReadRatio=0.5) ---" | tee -a $OUTPUT_FILE
for dist in "${TXN_DISTS[@]}"; do
    echo "Running: TxnDist=$dist (Zipfian skew)" | tee -a $OUTPUT_FILE
    $EXECUTABLE \
        --threads $DEFAULT_THREADS \
        --duration $DEFAULT_DURATION \
        --read-ratio 0.5 \
        --txn-dist $dist \
        --use-gpu 0 \
        >> $OUTPUT_FILE 2>&1
done

echo "Experiment 4 Finished." | tee -a $OUTPUT_FILE
echo "" >> $OUTPUT_FILE

# 结束
echo "============================================" | tee -a $OUTPUT_FILE
echo "All Benchmark Experiments Completed Successfully." | tee -a $OUTPUT_FILE
echo "Results saved to: $OUTPUT_FILE" | tee -a $OUTPUT_FILE
echo "============================================" | tee -a $OUTPUT_FILE
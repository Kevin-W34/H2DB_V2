#!/bin/bash

# 定义输出文件
OUTPUT_FILE="tpcc_results_$(date +%Y%m%d_%H%M%S).txt"
EXECUTABLE="./cmake-build-release/H2DB" # 你的编译后的可执行文件名

# 检查可执行文件是否存在
if [ ! -f "$EXECUTABLE" ]; then
    echo "Error: Executable $EXECUTABLE not found!"
    echo "Please compile your project first."
    exit 1
fi

echo "============================================" | tee $OUTPUT_FILE
echo "Starting TPC-C Benchmark Experiment Suite" | tee -a $OUTPUT_FILE
echo "Results will be saved to: $OUTPUT_FILE" | tee -a $OUTPUT_FILE
echo "============================================" | tee -a $OUTPUT_FILE
echo "" >> $OUTPUT_FILE

# ==========================================
# 定义实验参数
# ==========================================

# 实验 1: 不同线程数对 CPU 性能的影响 (GPU 关闭)
THREADS_LIST=(1 2 4)
DURATION=10
SCALE_FACTOR=4

echo ">>> Experiment 1: CPU Scaling (Threads)" | tee -a $OUTPUT_FILE

for threads in "${THREADS_LIST[@]}"; do
    echo "------------------------------------------------" | tee -a $OUTPUT_FILE
    echo "Running: Threads=$threads, GPU=Off, SF=$SCALE_FACTOR" | tee -a $OUTPUT_FILE

    # 运行程序并将 stdout 和 stderr 追加到文件
    $EXECUTABLE \
        --threads $threads \
        --scale-factor $SCALE_FACTOR \
        --duration $DURATION \
        --use-gpu 0 \
        >> $OUTPUT_FILE 2>&1

    echo "Finished." | tee -a $OUTPUT_FILE
    sleep 1 # 稍微暂停，让系统资源冷却一下
done

# ==========================================
# 实验 2: GPU 开启 vs 关闭 (固定线程数)
# ==========================================
GPU_MODES=(0 1) # 0=Off, 1=On
FIXED_THREADS=4
BATCH_SIZES=(512 1024 2048)

echo "" >> $OUTPUT_FILE
echo ">>> Experiment 2: GPU Impact & Batch Size" | tee -a $OUTPUT_FILE

for gpu in "${GPU_MODES[@]}"; do
    if [ "$gpu" -eq 0 ]; then
        # GPU 关闭时，跑一次即可，Batch Size 无意义
        echo "------------------------------------------------" | tee -a $OUTPUT_FILE
        echo "Running: Threads=$FIXED_THREADS, GPU=Off" | tee -a $OUTPUT_FILE
        $EXECUTABLE --threads $FIXED_THREADS --use-gpu 0 --duration $DURATION >> $OUTPUT_FILE 2>&1
    else
        # GPU 开启时，测试不同的 Batch Size
        for batch in "${BATCH_SIZES[@]}"; do
            echo "------------------------------------------------" | tee -a $OUTPUT_FILE
            echo "Running: Threads=$FIXED_THREADS, GPU=On, Batch=$batch" | tee -a $OUTPUT_FILE
            $EXECUTABLE \
                --threads $FIXED_THREADS \
                --use-gpu 1 \
                --batch-size $batch \
                --duration $DURATION \
                >> $OUTPUT_FILE 2>&1
        done
    fi
done

echo "" | tee -a $OUTPUT_FILE
echo "============================================" | tee -a $OUTPUT_FILE
echo "All Experiments Completed." | tee -a $OUTPUT_FILE

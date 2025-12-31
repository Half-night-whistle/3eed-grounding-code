#!/bin/bash
set -e

# ================= 配置区域 =================
# 设置显卡数量和ID
export CUDA_VISIBLE_DEVICES=2,3,4
NUM_GPUS=3

# 训练参数
BATCH_SIZE_PER_GPU=4  # 单卡 Batch Size
EPOCHS=50               # 训练轮数
CFG_FILE="cfgs/dataset_configs/3eed/pvrcnn_3eed.yaml"
TAG="official_split_run"

# 计算总 Batch Size (关键修改！)
TOTAL_BATCH_SIZE=$((NUM_GPUS * BATCH_SIZE_PER_GPU))

# 路径设置
TOOLS_DIR="tools"
# ==========================================

echo "=========================================================="
echo "🚀 准备开始训练 (使用 splits/ 文件夹定义的官方划分)"
echo "   GPUs: ${NUM_GPUS}"
echo "   Per GPU Batch Size: ${BATCH_SIZE_PER_GPU}"
echo "   Total Batch Size: ${TOTAL_BATCH_SIZE}"  # 这里应该是 32
echo "   Config: ${CFG_FILE}"
echo "=========================================================="

# 进入 tools 目录
cd ${TOOLS_DIR}

# 启动分布式训练
# 注意：这里传入的是 TOTAL_BATCH_SIZE (32)，而不是单卡 BS (4)
bash scripts/dist_train.sh ${NUM_GPUS} \
    --cfg_file ${CFG_FILE} \
    --batch_size ${TOTAL_BATCH_SIZE} \
    --epochs ${EPOCHS} \
    --extra_tag ${TAG} \
    --merge_all_iters_to_one_epoch
#train_3eed.sh
#!/bin/bash
set -e

# ================= 配置区域 =================
export CUDA_VISIBLE_DEVICES=4,5,6,7
NUM_GPUS=4

# 单卡 Batch Size (8卡 x 4 = 32 总BS)
BATCH_SIZE_PER_GPU=4
EPOCHS=5
CFG_FILE="cfgs/dataset_configs/3eed/pvrcnn_3eed.yaml"
TAG="drone_only2" 
# 计算总 Batch Size
TOTAL_BATCH_SIZE=$((NUM_GPUS * BATCH_SIZE_PER_GPU))
# ==========================================

echo "=========================================================="
echo "Start Training 3EED (Quad)"
echo "   GPUs: ${NUM_GPUS}"
echo "   Total Batch Size: ${TOTAL_BATCH_SIZE}"
echo "   Tag: ${TAG}"
echo "=========================================================="

# cd tools

bash scripts/dist_train.sh ${NUM_GPUS} \
    --cfg_file ${CFG_FILE} \
    --batch_size ${TOTAL_BATCH_SIZE} \
    --epochs ${EPOCHS} \
    --extra_tag ${TAG}

!/bin/bash
set -e


#!/bin/bash
set -e

# ================= 配置区域 =================
export CUDA_VISIBLE_DEVICES=7

CFG_FILE="cfgs/dataset_configs/3eed/pvrcnn_3eed.yaml"

TAG="quad_only"

echo "=========================================================="
echo "🚀 开始批量评估所有权重 (Evaluating ALL checkpoints)"
echo "   Config: ${CFG_FILE}"
echo "   Tag: ${TAG}"
echo "=========================================================="

python test.py \
    --cfg_file ${CFG_FILE} \
    --batch_size 4 \
    --extra_tag ${TAG} \
    --eval_all
    --max_eval_steps 150
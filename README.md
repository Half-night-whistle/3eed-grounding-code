3D Visual Grounding

本项目实现了一套基于 解耦式后融合 架构的 3D 视觉定位系统。项目利用纯 3D 检测器（PVRCNN）与 2D 多模态大模型（Qwen3-VL + SAM3）分别独立提取特征，最终通过几何投影与几何匹配实现高精度的 3D 目标定位。



1. 核心配置文件与数据 
本项目严格依赖以下两份核心配置文件：

1.1 数据集配置
文件路径: tools/cfgs/dataset_configs/3eed/da_3eed_dataset.yaml
作用: 定义了数据集路径、点云范围和增强策略。

1.2 模型配置
文件路径: tools/cfgs/dataset_configs/3eed/pvrcnn_3eed.yaml
作用: 定义 PVRCNN 3D 检测器的结构。



2.运行流程

第一阶段：3D 检测器训练 
脚本: tools/train_3eed.sh
输入: 3EED 数据集 (Train Split)
输出: 3D 检测模型权重 (.pth)

第二阶段：2D 语义生成
Step 2.1: VLM 粗定位 使用 Qwen-VL-8B 模型，根据文本描述生成初始 2D 框。（tools/sam3/step1_llm8b.py）
Step 2.2: SAM 精细化 使用 SAM3 模型生成更精细更准确的 2D 框。（tools/sam3/step2_sam8b.py）

第三阶段：几何投影与匹配 
系统加载 第一阶段训练好的 3D 模型 和 第二阶段生成的 2D 结果，通过几何投影进行 IoU 匹配。
Quad数据集：tools/test_fusion_quad.py
Waymo 数据集：tools/test_fusion_waymo.py

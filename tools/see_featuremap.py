"""
综合特征提取方案评估脚本 (多卡并行版)
目标：找到最适合 3D 点云特征融合 + Caption-Conditioned Detection 的配置
运行模式：在 GPU 1, 3, 5 上并行评估
"""

import os
import json
import torch
import numpy as np
import math
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw
from transformers import AutoProcessor, AutoModelForVision2Seq
from scipy.ndimage import zoom
from scipy.stats import entropy
from sklearn.decomposition import PCA
import warnings
import types
import torch.multiprocessing as mp  # 引入多进程

warnings.filterwarnings("ignore")

# ================= 配置 =================
MODEL_PATH = "Qwen/Qwen3-VL-8B-Thinking"
TEST_IMAGE = "/data1/fxy/track5/3eed_dataset/waymo/17065833287841703_2980_000_3000_000/0025_0/image.jpg"
TEST_META = "/data1/fxy/track5/3eed_dataset/waymo/17065833287841703_2980_000_3000_000/0025_0/meta_info.json"
OUTPUT_DIR = "./feature_evaluation_results"

# 指定使用的 GPU 列表
TARGET_GPUS = [1, 3, 5]

# 要测试的配置方案
TEST_CONFIGS = {
    "baseline_L2": {
        "hidden_layer": -2,
        "use_attention": False,
        "fusion": None
    },
    "baseline_L3": {
        "hidden_layer": -3,
        "use_attention": False,
        "fusion": None
    },
    "baseline_L5": {
        "hidden_layer": -5,
        "use_attention": False,
        "fusion": None
    },
    "L8_AttnL1_multiply": {
        "hidden_layer": -8,
        "attention_layer": -1,
        "use_attention": True,
        "fusion": "multiply"
    },
    "L8_AttnL1_weighted": {
        "hidden_layer": -8,
        "attention_layer": -1,
        "use_attention": True,
        "fusion": "weighted_sum"
    },
    "L3_AttnL3_multiply": {
        "hidden_layer": -3,
        "attention_layer": -3,
        "use_attention": True,
        "fusion": "multiply"
    },
    "L5_AttnL5_gate": {
        "hidden_layer": -5,
        "attention_layer": -5,
        "use_attention": True,
        "fusion": "attention_gate"
    }
}
# ========================================

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ==================== 工具函数 (保持不变) ====================

def process_vision_info(messages):
    image_inputs, video_inputs = [], []
    for message in messages:
        for content in message["content"]:
            if content["type"] == "image":
                image_inputs.append(content["image"])
            elif content["type"] == "video":
                video_inputs.append(content["video"])
    return image_inputs, video_inputs

def normalize_map(map_2d):
    map_2d = np.nan_to_num(map_2d.astype(np.float32), nan=0.0)
    m_min, m_max = map_2d.min(), map_2d.max()
    if m_max - m_min > 1e-8:
        return (map_2d - m_min) / (m_max - m_min)
    return np.zeros_like(map_2d)

def bbox_2d_to_mask(bbox_2d, img_width, img_height):
    x1, y1, x2, y2 = bbox_2d
    mask = np.zeros((img_height, img_width), dtype=np.float32)
    x1_px = int(x1 * img_width) if x1 <= 1 else int(x1)
    y1_px = int(y1 * img_height) if y1 <= 1 else int(y1)
    x2_px = int(x2 * img_width) if x2 <= 1 else int(x2)
    y2_px = int(y2 * img_height) if y2 <= 1 else int(y2)
    
    x1_px, x2_px = max(0, x1_px), min(img_width, x2_px)
    y1_px, y2_px = max(0, y1_px), min(img_height, y2_px)
    
    if x2_px > x1_px and y2_px > y1_px:
        mask[y1_px:y2_px, x1_px:x2_px] = 1.0
    return mask

# ==================== 特征提取核心逻辑 ====================

def extract_features_with_config(model, processor, image, caption, class_name, config, device):
    # 构建 Prompt
    prompt = f"Find the {class_name} described as: {caption}. Focus on its location."
    messages = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": prompt}]}]
    
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)
    
    # ================= 关键修改开始 =================
    # 修复 IndexError: 如果没有视频，必须传 None，不能传空列表 []
    if not video_inputs:
        video_inputs = None
    # ================= 关键修改结束 =================
    
    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    ).to(device)

    # Hook 逻辑
    captured_attention = {"weights": None}
    hooked_layer = None
    original_forward = None
    
    if config.get("use_attention", False):
        attn_layer_idx = config.get("attention_layer", -1)
        
        if hasattr(model, "model") and hasattr(model.model, "layers"):
            hooked_layer = model.model.layers[attn_layer_idx].self_attn
        elif hasattr(model, "layers"):
            hooked_layer = model.layers[attn_layer_idx].self_attn
        
        if hooked_layer:
            original_forward = hooked_layer.forward
            
            def hooked_forward(self, *args, **kwargs):
                kwargs['output_attentions'] = True
                outputs = original_forward(*args, **kwargs)
                if len(outputs) > 1 and outputs[1] is not None:
                    captured_attention["weights"] = outputs[1].detach().cpu().float()
                return outputs
            
            hooked_layer.forward = types.MethodType(hooked_forward, hooked_layer)

    try:
        with torch.no_grad():
            # 注意：某些模型配置可能需要 pixel_values_videos=None 显式传入，
            # 但通常上面的 videos=None 已经足够让 processor 处理了
            outputs = model(**inputs, output_hidden_states=True, output_attentions=False)
    finally:
        if hooked_layer and original_forward:
            hooked_layer.forward = original_forward

    # Hidden States 提取
    hidden_layer_idx = config.get("hidden_layer", -2)
    hidden_state = outputs.hidden_states[hidden_layer_idx]
    
    image_pad_id = 151655
    if hasattr(model.config, 'image_token_id'):
        image_pad_id = model.config.image_token_id
    elif "<|image_pad|>" in processor.tokenizer.get_vocab():
        image_pad_id = processor.tokenizer.convert_tokens_to_ids("<|image_pad|>")
        
    input_ids = inputs["input_ids"][0]
    is_img_token = (input_ids == image_pad_id)
    
    img_features = hidden_state[0][is_img_token].float().cpu().numpy()
    
    text_mask = ~is_img_token
    text_features = hidden_state[0][text_mask].float().cpu()
    text_embedding = text_features.mean(dim=0).numpy() if text_features.shape[0] > 0 else None
    
    # 恢复 Grid
    feat_h, feat_w = 0, 0
    if "image_grid_thw" in inputs:
        grid_thw = inputs["image_grid_thw"]
        if isinstance(grid_thw, torch.Tensor):
            h_raw, w_raw = int(grid_thw[0, -2]), int(grid_thw[0, -1])
            if h_raw * w_raw == img_features.shape[0]:
                feat_h, feat_w = h_raw, w_raw
            else:
                feat_h, feat_w = h_raw // 2, w_raw // 2
                
    if feat_h * feat_w != img_features.shape[0]:
        side = int(math.sqrt(img_features.shape[0]))
        feat_h, feat_w = side, img_features.shape[0] // side

    # Attention 处理
    attn_2d = None
    if config.get("use_attention", False) and captured_attention["weights"] is not None:
        full_attn = captured_attention["weights"]
        img_indices = torch.where(is_img_token.cpu())[0]
        
        if len(img_indices) > 0:
            attn_crop = full_attn[0, :, img_indices[:, None], img_indices]
            attn_saliency = attn_crop.mean(dim=(0, 1)).numpy()
            
            if attn_saliency.size == feat_h * feat_w:
                attn_2d = attn_saliency.reshape(feat_h, feat_w)
            else:
                attn_2d = np.resize(attn_saliency, (feat_h, feat_w))
            
            attn_2d = normalize_map(attn_2d)

    hidden_2d = visualize_hidden_state(img_features, feat_h, feat_w)
    
    final_map = hidden_2d
    if attn_2d is not None:
        fusion_method = config.get("fusion", "multiply")
        final_map = apply_fusion(hidden_2d, attn_2d, fusion_method)
    
    return final_map, img_features, text_embedding, feat_h, feat_w

def visualize_hidden_state(features, feat_h, feat_w):
    features = np.nan_to_num(features.astype(np.float32), nan=0.0)
    if features.shape[0] != feat_h * feat_w:
        if features.shape[0] > feat_h * feat_w:
            features = features[:feat_h * feat_w]
        else:
            pad = feat_h * feat_w - features.shape[0]
            features = np.vstack([features, np.zeros((pad, features.shape[1]))])
    
    variances = np.var(features, axis=0)
    if variances.sum() < 1e-10:
        channel = features.mean(axis=1)
    else:
        k = max(16, min(128, features.shape[1] // 64))
        top_k_idx = np.argsort(variances)[-k:]
        weights = variances[top_k_idx]
        weights /= (weights.sum() + 1e-8)
        channel = (features[:, top_k_idx] * weights).sum(axis=1)
    
    return normalize_map(channel.reshape(feat_h, feat_w))

def apply_fusion(hidden_map, attn_map, method):
    if method == "multiply":
        return normalize_map(hidden_map * (attn_map + 0.2))
    elif method == "weighted_sum":
        return normalize_map(0.7 * hidden_map + 0.3 * attn_map)
    elif method == "attention_gate":
        gate = 1 / (1 + np.exp(-5 * (attn_map - 0.5)))
        return normalize_map(hidden_map * gate)
    else:
        return normalize_map(0.5 * hidden_map + 0.5 * attn_map)

# ==================== 评估指标 (保持不变) ====================

def evaluate_spatial_localization(feature_map, bbox_mask, img_width, img_height):
    feat_resized = zoom(feature_map, 
                        (img_height / feature_map.shape[0], 
                         img_width / feature_map.shape[1]), 
                        order=1)
    threshold = np.percentile(feat_resized, 80)
    pred_mask = (feat_resized >= threshold).astype(float)
    
    intersection = (pred_mask * bbox_mask).sum()
    union = pred_mask.sum() + bbox_mask.sum() - intersection
    iou = intersection / (union + 1e-8)
    
    if pred_mask.sum() > 0:
        precision = intersection / pred_mask.sum()
    else:
        precision = 0
    if bbox_mask.sum() > 0:
        recall = intersection / bbox_mask.sum()
    else:
        recall = 0
    
    peak_y, peak_x = np.unravel_index(feat_resized.argmax(), feat_resized.shape)
    peak_in_bbox = bbox_mask[peak_y, peak_x] > 0.5
    
    energy_in_bbox = (feat_resized * bbox_mask).sum()
    energy_total = feat_resized.sum()
    energy_ratio = energy_in_bbox / (energy_total + 1e-8)
    
    return {
        "iou": float(iou),
        "precision": float(precision),
        "recall": float(recall),
        "peak_in_bbox": bool(peak_in_bbox),
        "energy_ratio_in_bbox": float(energy_ratio)
    }

def evaluate_semantic_discrimination(raw_features):
    features = np.nan_to_num(raw_features.astype(np.float32))
    n_components = min(50, features.shape[1])
    pca = PCA(n_components=n_components)
    pca.fit(features)
    variance_ratio = pca.explained_variance_ratio_
    cumsum_variance = np.cumsum(variance_ratio)
    effective_dims = int(np.argmax(cumsum_variance >= 0.9) + 1)
    var_entropy = entropy(variance_ratio + 1e-10)
    return {
        "pca_variance_top10": float(cumsum_variance[min(9, len(cumsum_variance)-1)]),
        "effective_dims": int(effective_dims),
        "variance_entropy": float(var_entropy)
    }

def evaluate_caption_alignment(text_embedding):
    if text_embedding is None:
        return {"has_text_embedding": False}
    return {
        "has_text_embedding": True,
        "text_norm": float(np.linalg.norm(text_embedding))
    }

def evaluate_feature_quality(feature_map):
    flat = feature_map.flatten()
    hist, _ = np.histogram(flat, bins=50, density=True)
    feat_entropy = entropy(hist + 1e-10)
    peak = feature_map.max()
    noise = feature_map[feature_map < np.percentile(feature_map, 50)].std()
    psnr = peak / (noise + 1e-8)
    sparsity = (feature_map > 0.5).sum() / feature_map.size
    threshold = np.percentile(feature_map, 90)
    top10_energy = feature_map[feature_map >= threshold].sum() / (feature_map.sum() + 1e-8)
    return {
        "spatial_entropy": float(feat_entropy),
        "psnr": float(psnr),
        "sparsity": float(sparsity),
        "top10_energy_ratio": float(top10_energy)
    }

# ==================== 并行工作进程 ====================

def worker_process(gpu_id, config_subset, shared_results):
    """
    运行在单个 GPU 上的工作进程
    """
    try:
        print(f"🚀 [GPU {gpu_id}] Process started. Assigned {len(config_subset)} configs.")
        
        # 1. 独立加载模型到指定 GPU
        device = torch.device(f"cuda:{gpu_id}")
        print(f"📥 [GPU {gpu_id}] Loading model...")
        processor = AutoProcessor.from_pretrained(MODEL_PATH, trust_remote_code=True)
        model = AutoModelForVision2Seq.from_pretrained(
            MODEL_PATH,
            torch_dtype=torch.float16,
            trust_remote_code=True,
            attn_implementation="eager"
        ).to(device)
        model.eval()
        
        # 2. 加载数据 (每个进程独立加载，避免 pickle 问题)
        image = Image.open(TEST_IMAGE).convert("RGB")
        img_width, img_height = image.size
        with open(TEST_META, 'r') as f:
            meta = json.load(f)
        target = meta['ground_info'][0]
        class_name = target.get('class', 'object')
        caption = target.get('caption', '')
        bbox_2d = target.get('bbox_2d_proj', None)
        bbox_mask = None
        if bbox_2d and len(bbox_2d) == 4:
            bbox_mask = bbox_2d_to_mask(bbox_2d, img_width, img_height)

        # 3. 遍历分配的配置
        for config_name, config in config_subset.items():
            print(f"🧪 [GPU {gpu_id}] Testing: {config_name}")
            try:
                feature_map, raw_features, text_emb, feat_h, feat_w = extract_features_with_config(
                    model, processor, image, caption, class_name, config, device
                )
                
                # 评估逻辑
                scores = {}
                if bbox_mask is not None:
                    scores["spatial"] = evaluate_spatial_localization(feature_map, bbox_mask, img_width, img_height)
                scores["semantic"] = evaluate_semantic_discrimination(raw_features)
                scores["caption"] = evaluate_caption_alignment(text_emb)
                scores["quality"] = evaluate_feature_quality(feature_map)
                
                # 计算总分
                total_score = 0
                if "spatial" in scores:
                    total_score += scores["spatial"]["iou"] * 0.4
                    total_score += scores["spatial"]["energy_ratio_in_bbox"] * 0.1
                total_score += (scores["semantic"]["pca_variance_top10"]) * 0.2
                total_score += (1 / (scores["quality"]["spatial_entropy"] + 1)) * 0.15
                total_score += scores["quality"]["top10_energy_ratio"] * 0.15
                scores["total_score"] = float(total_score)
                
                # 将结果存入共享字典
                shared_results[config_name] = {
                    "scores": scores,
                    "feature_map": feature_map, # Numpy array is picklable
                    "feat_h": feat_h,
                    "feat_w": feat_w
                }
                print(f"✅ [GPU {gpu_id}] Finished {config_name}. Score: {total_score:.4f}")
                
            except Exception as e:
                print(f"❌ [GPU {gpu_id}] Error in {config_name}: {e}")
                import traceback
                traceback.print_exc()

        # 清理显存
        del model
        del processor
        torch.cuda.empty_cache()
        print(f"🏁 [GPU {gpu_id}] Task completed.")
        
    except Exception as e:
        print(f"💀 [GPU {gpu_id}] Critical Process Failure: {e}")

# ==================== 主控流程 ====================

def create_comparison_plot(image, results, bbox_2d, class_name):
    # (此函数逻辑保持不变，只做展示用)
    n_configs = len(results)
    fig, axes = plt.subplots(3, n_configs, figsize=(4*n_configs, 12))
    
    if n_configs == 1:
        axes = axes.reshape(-1, 1)
        
    img_with_bbox = image.copy()
    if bbox_2d:
        draw = ImageDraw.Draw(img_with_bbox)
        draw.rectangle(bbox_2d, outline='red', width=3)
    
    # 按照配置名排序，保证显示顺序稳定
    sorted_keys = sorted(results.keys())
    
    for idx, config_name in enumerate(sorted_keys):
        data = results[config_name]
        feature_map = data["feature_map"]
        scores = data["scores"]
        
        # Row 1
        ax = axes[0, idx] if n_configs > 1 else axes[0]
        ax.imshow(img_with_bbox)
        ax.set_title(f"{config_name}\nScore: {scores['total_score']:.3f}", fontsize=10)
        ax.axis('off')
        
        # Row 2
        ax = axes[1, idx] if n_configs > 1 else axes[1]
        im = ax.imshow(feature_map, cmap='jet')
        ax.axis('off')
        plt.colorbar(im, ax=ax, fraction=0.046)
        
        # Row 3
        ax = axes[2, idx] if n_configs > 1 else axes[2]
        img_np = np.array(image).astype(float) / 255.0
        heatmap_resized = zoom(feature_map,
                              (img_np.shape[0] / feature_map.shape[0],
                               img_np.shape[1] / feature_map.shape[1]),
                              order=1)
        heatmap_rgb = plt.cm.jet(heatmap_resized)[:, :, :3]
        blended = 0.6 * img_np + 0.4 * heatmap_rgb
        ax.imshow(np.clip(blended, 0, 1))
        ax.axis('off')
        
        if "spatial" in scores:
            text = f"IoU: {scores['spatial']['iou']:.3f}\n"
            text += f"PCA: {scores['semantic']['pca_variance_top10']:.3f}"
            ax.text(10, 30, text, color='white', fontsize=9,
                    bbox=dict(boxstyle='round', facecolor='black', alpha=0.6))
    
    plt.tight_layout()
    save_path = os.path.join(OUTPUT_DIR, "comparison_all_configs.png")
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"💾 Saved plot: {save_path}")
    plt.close()

def save_evaluation_report(results, class_name, caption):
    report = {
        "target": {"class": class_name, "caption": caption},
        "configs": {}
    }
    for k, v in results.items():
        report["configs"][k] = v["scores"]
        
    sorted_configs = sorted(results.items(), key=lambda x: x[1]["scores"]["total_score"], reverse=True)
    report["ranking"] = [name for name, _ in sorted_configs]
    
    json_path = os.path.join(OUTPUT_DIR, "evaluation_report.json")
    with open(json_path, 'w') as f:
        json.dump(report, f, indent=2)
    
    print(f"\n{'='*60}")
    print("🏆 RANKING:")
    print(f"{'='*60}")
    for rank, (name, data) in enumerate(sorted_configs, 1):
        print(f"{rank}. {name:30s} Score: {data['scores']['total_score']:.4f}")

if __name__ == "__main__":
    # 重要：设置启动方式为 spawn (CUDA 多进程必须)
    mp.set_start_method('spawn', force=True)
    
    print(f"🔥 Starting Parallel Evaluation on GPUs: {TARGET_GPUS}")
    
    # 1. 任务分发
    config_names = list(TEST_CONFIGS.keys())
    chunks = [{} for _ in range(len(TARGET_GPUS))]
    for i, name in enumerate(config_names):
        idx = i % len(TARGET_GPUS)
        chunks[idx][name] = TEST_CONFIGS[name]
    
    # 2. 启动进程
    manager = mp.Manager()
    shared_results = manager.dict()
    processes = []
    
    for i, gpu_id in enumerate(TARGET_GPUS):
        subset = chunks[i]
        if not subset:
            continue # 如果 GPU 多于任务，跳过
        
        p = mp.Process(target=worker_process, args=(gpu_id, subset, shared_results))
        p.start()
        processes.append(p)
    
    # 3. 等待结束
    for p in processes:
        p.join()
        
    print("\n✅ All GPU tasks completed.")
    
    # 4. 汇总与可视化 (在主进程进行)
    # 将 ManagerDict 转为普通 Dict
    final_results = dict(shared_results)
    
    if len(final_results) == 0:
        print("❌ No results collected.")
        exit()

    # 加载元数据用于绘图和报告
    image = Image.open(TEST_IMAGE).convert("RGB")
    with open(TEST_META, 'r') as f:
        meta = json.load(f)
    target = meta['ground_info'][0]
    
    create_comparison_plot(image, final_results, target.get('bbox_2d_proj'), target.get('class'))
    save_evaluation_report(final_results, target.get('class'), target.get('caption'))
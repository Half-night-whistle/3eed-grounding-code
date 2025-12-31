# import os
# import json
# import numpy as np
# import cv2
# import torch
# from pathlib import Path
# from tqdm import tqdm
# from groundingdino.util.inference import load_model, load_image, predict, annotate

# class GroundingChecker:
#     def __init__(self, root_dir, split_dir, dino_config, dino_checkpoint):
#         self.root_dir = Path(root_dir)
#         self.split_dir = Path(split_dir)
#         self.model = load_model(dino_config, dino_checkpoint)
        
#     def run_check(self, output_dir="text_2d_grounding2", num_samples=8):
#         os.makedirs(output_dir, exist_ok=True)
        
#         # 读取 train.txt (以 drone 为例)
#         txt_path = self.split_dir / 'waymo_train.txt'
#         with open(txt_path, 'r') as f:
#             seq_names = [line.strip() for line in f.readlines() if line.strip()]
            
#         count = 0
#         for seq in seq_names:
#             seq_path = self.root_dir / 'waymo' / seq
#             if not seq_path.exists(): continue
            
#             # 取该序列的第一帧进行测试
#             frames = sorted([f.name for f in seq_path.iterdir() if f.is_dir()])
#             if not frames: continue
            
#             frame_path = seq_path / frames[0]
#             img_path = frame_path / 'image.jpg'
#             json_path = frame_path / 'meta_info.json'
            
#             if not json_path.exists(): continue
            
#             with open(json_path, 'r') as f:
#                 meta = json.load(f)
                
#             # 获取 Prompt
#             if 'ground_info' not in meta or not meta['ground_info']: continue
#             caption = meta['ground_info'][0].get('caption', meta['ground_info'][0]['class'])
            
#             # 运行检测
#             image_source, image = load_image(str(img_path))
#             boxes, logits, phrases = predict(
#                 model=self.model,
#                 image=image,
#                 caption=caption,
#                 box_threshold=0.35,
#                 text_threshold=0.25
#             )
            
#             # 可视化并保存
#             annotated_frame = annotate(image_source=image_source, boxes=boxes, logits=logits, phrases=phrases)
#             save_name = f"{output_dir}/{seq}_{frames[0]}.jpg"
#             cv2.imwrite(save_name, annotated_frame)
#             print(f"[Saved] {save_name} | Prompt: {caption[:30]}...")
            
#             count += 1
#             if count >= num_samples:
#                 break

# if __name__ == "__main__":
#     ROOT = r"/data1/fxy/track5/3eed_dataset"
#     SPLIT = os.path.join(ROOT, 'splits')
#     CONFIG = "GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py"
#     CKPT = "GroundingDINO/weights/groundingdino_swint_ogc.pth.1"
#     checker = GroundingChecker(ROOT, SPLIT, CONFIG, CKPT)
#     checker.run_check()

# import os
# import json
# import numpy as np
# import cv2
# import torch
# from pathlib import Path
# from tqdm import tqdm
# from groundingdino.util.inference import load_model, load_image, predict, annotate

# class GroundingChecker:
#     def __init__(self, root_dir, split_dir, dino_config, dino_checkpoint):
#         self.root_dir = Path(root_dir)
#         self.split_dir = Path(split_dir)
#         self.model = load_model(dino_config, dino_checkpoint)
        
#     def run_check(self, output_dir="check_2d_grounding", num_samples=5):
#         os.makedirs(output_dir, exist_ok=True)
        
#         # 读取 train.txt (以 drone 为例)
#         txt_path = self.split_dir / 'waymo_train.txt'
#         with open(txt_path, 'r') as f:
#             seq_names = [line.strip() for line in f.readlines() if line.strip()]
            
#         count = 0
#         for seq in seq_names:
#             seq_path = self.root_dir / 'waymo' / seq
#             if not seq_path.exists(): continue
            
#             # 取该序列的第一帧进行测试
#             frames = sorted([f.name for f in seq_path.iterdir() if f.is_dir()])
#             if not frames: continue
            
#             frame_path = seq_path / frames[0]
#             img_path = frame_path / 'image.jpg'
#             json_path = frame_path / 'meta_info.json'
            
#             if not json_path.exists(): continue
            
#             with open(json_path, 'r') as f:
#                 meta = json.load(f)
                
#             # 获取 Prompt
#             if 'ground_info' not in meta or not meta['ground_info']: continue
#             caption = meta['ground_info'][0].get('caption', meta['ground_info'][0]['class'])
            
#             # 运行检测
#             image_source, image = load_image(str(img_path))
#             boxes, logits, phrases = predict(
#                 model=self.model,
#                 image=image,
#                 caption=caption,
#                 box_threshold=0.35,
#                 text_threshold=0.25
#             )
            
#             # 选择唯一的主对象：选择最高置信度的目标
#             if len(logits) > 0:
#                 max_index = np.argmax(logits)  # 获取最大置信度的索引
#                 boxes = boxes[max_index:max_index+1]  # 只保留对应的框
#                 logits = logits[max_index:max_index+1]  # 只保留对应的置信度
#                 phrases = [phrases[max_index]]  # 只保留对应的描述

#                 # 可视化并保存
#                 annotated_frame = annotate(image_source=image_source, boxes=boxes, logits=logits, phrases=phrases)
#                 save_name = f"{output_dir}/{seq}_{frames[0]}.jpg"
#                 cv2.imwrite(save_name, annotated_frame)
#                 print(f"[Saved] {save_name} | Prompt: {caption[:30]}... | Object: {phrases[0]}")

#             count += 1
#             if count >= num_samples:
#                 break

# if __name__ == "__main__":
#     ROOT = r"/data1/fxy/track5/3eed_dataset"
#     SPLIT = os.path.join(ROOT, 'splits')
#     CONFIG = "GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py"
#     CKPT = "GroundingDINO/weights/groundingdino_swint_ogc.pth.1"
#     checker = GroundingChecker(ROOT, SPLIT, CONFIG, CKPT)
#     checker.run_check()


import os
import json
import numpy as np
import cv2
import torch
from pathlib import Path
from tqdm import tqdm
from groundingdino.util.inference import load_model, load_image, predict

import os
import json
import numpy as np
import cv2
import torch
import math
import random  # 新增：用于随机采样
from pathlib import Path
from tqdm import tqdm
from groundingdino.util.inference import load_model, load_image, predict

class DatasetEvaluator:
    def __init__(self, root_dir, split_dir, dino_config, dino_checkpoint):
        self.root_dir = Path(root_dir)
        self.split_dir = Path(split_dir)
        print("Loading GroundingDINO Model...")
        self.model = load_model(dino_config, dino_checkpoint)
        
    def run_evaluation(self, dataset, split_type='train', iop_threshold=0.5, viz_num=10, output_dir="eval_results"):
        """
        遍历所有帧计算指标，并使用蓄水池采样随机保存 viz_num 张图片。
        """
        save_dir = Path(output_dir) / dataset
        save_dir.mkdir(parents=True, exist_ok=True)
        
        # --- 读取 Split ---
        file_base = f'{dataset}_{split_type}'
        txt_path = self.split_dir / file_base
        if not txt_path.exists(): 
            txt_path = self.split_dir / (file_base + ".txt")
        
        if not txt_path.exists():
            print(f"[Error] Split file not found: {txt_path}")
            return

        with open(txt_path, 'r') as f:
            seq_names = [line.strip() for line in f.readlines() if line.strip()]

        print(f"\n>>> Evaluating {dataset} ({split_type})...")
        
        # --- 统计变量 ---
        stats = {
            "total_frames": 0,
            "valid_detections": 0,
            "sum_iop": 0.0,
            "sum_dist": 0.0,
            "high_iop_count": 0
        }

        # --- 蓄水池采样变量 ---
        # reservoir 存储格式: List of dicts (包含画图所需的所有信息)
        reservoir = [] 
        processed_count = 0  # 记录处理过的有效帧数(用于采样概率计算)
        
        # --- 遍历序列 ---
        for seq in tqdm(seq_names, desc=f"Scanning {dataset}"):
            seq_path = self.root_dir / dataset / seq
            if not seq_path.exists(): continue
            
            # 遍历该序列下所有帧
            frames = sorted([f.name for f in seq_path.iterdir() if f.is_dir()])
            
            for frame_name in frames:
                frame_path = seq_path / frame_name
                
                img_path = frame_path / 'image.jpg'
                if not img_path.exists(): img_path = frame_path / 'image.png'
                json_path = frame_path / 'meta_info.json'
                
                if not img_path.exists() or not json_path.exists(): continue

                with open(json_path, 'r') as f: meta = json.load(f)
                if not meta.get('ground_info'): continue
                
                target = meta['ground_info'][0]
                caption = target.get('caption', target.get('class', ''))
                gt_box_proj = target.get('bbox_2d_proj', target.get('box2d', None)) 
                
                if gt_box_proj is None: continue

                # --- 模型推理 ---
                image_source, image = load_image(str(img_path))
                
                boxes, logits, phrases = predict(
                    model=self.model,
                    image=image,
                    caption=caption,
                    box_threshold=0.3,
                    text_threshold=0.25
                )

                # --- 计算指标 ---
                current_iop = 0.0
                current_dist = -1.0
                pred_box_pixel = None
                conf = 0.0
                pred_phrase = "No Det"
                has_det = False

                if len(boxes) > 0:
                    has_det = True
                    max_idx = torch.argmax(logits).item()
                    best_box_norm = boxes[max_idx]
                    conf = logits[max_idx].item()
                    pred_phrase = phrases[max_idx]
                    
                    current_iop, current_dist, pred_box_pixel = self._calculate_metrics(best_box_norm, gt_box_proj, image_source.shape)
                    
                    stats["sum_iop"] += current_iop
                    stats["sum_dist"] += current_dist
                    stats["valid_detections"] += 1
                    
                    if current_iop > iop_threshold:
                        stats["high_iop_count"] += 1
                
                stats["total_frames"] += 1

                # --- 关键逻辑：蓄水池采样 (Reservoir Sampling) ---
                # 准备数据包，只有被选中时才会真正保存到硬盘，现在先存在内存里
                viz_data = {
                    "img": image_source, # numpy array
                    "pred_box": pred_box_pixel,
                    "gt_box": gt_box_proj,
                    "conf": conf,
                    "phrase": pred_phrase,
                    "iop": current_iop,
                    "dist": current_dist,
                    "save_name": f"{seq}_{frame_name}_IoP{current_iop:.2f}.jpg"
                }

                # 算法：
                # 1. 如果还没存满 10 张，直接存
                if processed_count < viz_num:
                    reservoir.append(viz_data)
                # 2. 如果存满了，以 viz_num / (processed_count + 1) 的概率替换掉池子里的一张
                else:
                    r = random.randint(0, processed_count) # 生成 [0, processed_count] 的随机整数
                    if r < viz_num:
                        reservoir[r] = viz_data # 替换掉第 r 个位置的老图片
                
                processed_count += 1
        
        # --- 循环结束后，统一保存蓄水池中的图片 ---
        print(f"Saving {len(reservoir)} sampled images for {dataset}...")
        for item in reservoir:
            self._draw_result(
                item["img"], item["pred_box"], item["gt_box"], 
                item["conf"], item["phrase"], item["iop"], item["dist"], 
                save_path=save_dir / item["save_name"]
            )

        # --- 输出统计结果 ---
        self._print_stats(dataset, stats, iop_threshold)

    def _calculate_metrics(self, pred_norm, gt_pixel, shape):
        h, w = shape[:2]
        cx, cy, bw, bh = pred_norm.cpu().numpy()
        p_w, p_h = bw * w, bh * h
        p_x1, p_y1 = (cx * w) - (p_w/2), (cy * h) - (p_h/2)
        p_x2, p_y2 = p_x1 + p_w, p_y1 + p_h
        pred_area = p_w * p_h
        
        g_x1, g_y1, g_x2, g_y2 = gt_pixel
        
        # IoP
        ix1, iy1 = max(p_x1, g_x1), max(p_y1, g_y1)
        ix2, iy2 = min(p_x2, g_x2), min(p_y2, g_y2)
        inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
        iop = inter / pred_area if pred_area > 0 else 0
        
        # Dist
        pcx, pcy = cx*w, cy*h
        gcx, gcy = (g_x1+g_x2)/2, (g_y1+g_y2)/2
        dist = math.sqrt((pcx-gcx)**2 + (pcy-gcy)**2)
        
        return iop, dist, (p_x1, p_y1, p_x2, p_y2)

    def _draw_result(self, img, pred_box, gt_box, conf, phrase, iop, dist, save_path):
        vis = img.copy()
        
        # GT (Green)
        if gt_box is not None:
            gx1, gy1, gx2, gy2 = map(int, gt_box)
            cv2.rectangle(vis, (gx1, gy1), (gx2, gy2), (0, 255, 0), 2)
            cv2.putText(vis, "GT", (gx1, gy1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        # Pred (Red)
        if pred_box is not None:
            px1, py1, px2, py2 = map(int, pred_box)
            cv2.rectangle(vis, (px1, py1), (px2, py2), (0, 0, 255), 2)
            
            info = f"{phrase} ({conf:.2f})"
            metrics = f"IoP: {iop:.2f} | Dist: {dist:.1f}"
            cv2.putText(vis, info, (px1, py1-20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
            cv2.putText(vis, metrics, (px1, py1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 2) 
        else:
            cv2.putText(vis, "No Detection", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)

        cv2.imwrite(str(save_path), vis)

    def _print_stats(self, dataset, stats, threshold):
        total = stats["total_frames"]
        valid = stats["valid_detections"]
        
        print("\n" + "="*50)
        print(f"RESULTS FOR: {dataset}")
        print("="*50)
        
        if valid == 0:
            print("No valid detections found.")
            return

        avg_iop = stats["sum_iop"] / valid
        avg_dist = stats["sum_dist"] / valid
        high_iop_ratio = stats["high_iop_count"] / total 
        
        print(f"Total Frames Processed: {total}")
        print(f"Frames with Detections: {valid}")
        print(f"-"*30)
        print(f"Average IoP (on detected): {avg_iop:.4f}")
        print(f"Average Center Dist (px):  {avg_dist:.2f}")
        print(f"Proportion (IoP > {threshold}): {high_iop_ratio*100:.2f}%")
        print("="*50 + "\n")

if __name__ == "__main__":
    # --- 配置区域 ---
    ROOT = r"/data1/fxy/track5/3eed_dataset"
    SPLIT = os.path.join(ROOT, 'splits')
    CONFIG = "GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py"
    CKPT = "GroundingDINO/weights/groundingdino_swint_ogc.pth.1"
    
    TARGET_DATASETS = ['drone', 'waymo', 'quad']
    SPLIT_TYPE = 'train'
    
    evaluator = DatasetEvaluator(ROOT, SPLIT, CONFIG, CKPT)
    
    for ds in TARGET_DATASETS:
        evaluator.run_evaluation(
            dataset=ds, 
            split_type=SPLIT_TYPE, 
            iop_threshold=0.5, 
            viz_num=10 # 随机保存 10 张
        )
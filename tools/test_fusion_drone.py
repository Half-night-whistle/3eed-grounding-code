import _init_path
import argparse
import datetime
import json
import os
import torch
import numpy as np
import cv2
from pathlib import Path
from tqdm import tqdm
from torch.utils.data import DataLoader

from pcdet.config import cfg, cfg_from_yaml_file
from pcdet.datasets import build_dataloader
from pcdet.models import build_network
from pcdet.utils import common_utils, box_utils
from pcdet.ops.iou3d_nms import iou3d_nms_utils

# ================= 配置区域 =================
RAW_DATA_ROOT = "/data1/fxy/track5/3eed_dataset"
# ===========================================

def project_boxes3d_to_image_cv2(boxes3d, item_info, is_geo_center=False, image_shape=(800, 1280)):
    extrinsic = np.array(item_info["image_extrinsic"])
    K = np.array(item_info["image_intrinsic"])[:3, :3]
    D = np.array(item_info.get("camera_distortion", np.zeros(4, dtype=np.float32)))
    
    num_box = boxes3d.shape[0]
    if num_box == 0:
        return np.zeros((0, 4))

    boxes_geo = boxes3d.copy()
    if not is_geo_center:
        boxes_geo[:, 2] += boxes_geo[:, 5] / 2 
    
    l, w, h = boxes_geo[:, 3], boxes_geo[:, 4], boxes_geo[:, 5]
    c_xyz = boxes_geo[:, :3][:, :, None]
    yaw = boxes_geo[:, 6]

    x_corners = [l/2, l/2, -l/2, -l/2, l/2, l/2, -l/2, -l/2]
    y_corners = [w/2, -w/2, -w/2, w/2, w/2, -w/2, -w/2, w/2]
    z_corners = [h/2, h/2, h/2, h/2, -h/2, -h/2, -h/2, -h/2]
    
    boxes_vec_points = np.stack([
        np.transpose(np.stack(x_corners)),
        np.transpose(np.stack(y_corners)),
        np.transpose(np.stack(z_corners))
    ], axis=1)

    c = np.cos(yaw)
    s = np.sin(yaw)
    zeros = np.zeros_like(yaw)
    ones = np.ones_like(yaw)
    row1 = np.stack([c, -s, zeros], axis=1)
    row2 = np.stack([s, c, zeros], axis=1)
    row3 = np.stack([zeros, zeros, ones], axis=1)
    R = np.stack([row1, row2, row3], axis=1)

    corners_3d = np.matmul(R, boxes_vec_points)
    corners_3d += c_xyz
    
    corners_3d_flat = np.transpose(corners_3d, (0, 2, 1)).reshape(-1, 3)
    points_hom = np.hstack((corners_3d_flat, np.ones((corners_3d_flat.shape[0], 1))))
    points_cam = np.dot(points_hom, extrinsic.T)
    
    rvecs = np.zeros((3, 1))
    tvecs = np.zeros((3, 1))
    pts_img, _ = cv2.projectPoints(
        points_cam[:, :3].astype(np.float32), rvecs, tvecs, K, D
    )
    
    corners_2d = pts_img[:, 0, :].reshape(num_box, 8, 2)
    depth = points_cam[:, 2].reshape(num_box, 8)
    
    min_xy = corners_2d.min(axis=1)
    max_xy = corners_2d.max(axis=1)
    boxes_2d = np.concatenate([min_xy, max_xy], axis=1)
    
    H, W = image_shape
    boxes_2d[:, 0] = np.clip(boxes_2d[:, 0], 0, W)
    boxes_2d[:, 1] = np.clip(boxes_2d[:, 1], 0, H)
    boxes_2d[:, 2] = np.clip(boxes_2d[:, 2], 0, W)
    boxes_2d[:, 3] = np.clip(boxes_2d[:, 3], 0, H)
    
    valid_mask = np.any(depth > 0.1, axis=1)
    boxes_2d[~valid_mask] = 0
    
    return boxes_2d

def compute_iou_2d(box_a, boxes_b):
    if boxes_b.shape[0] == 0: return np.zeros(0)
    xA = np.maximum(box_a[0], boxes_b[:, 0])
    yA = np.maximum(box_a[1], boxes_b[:, 1])
    xB = np.minimum(box_a[2], boxes_b[:, 2])
    yB = np.minimum(box_a[3], boxes_b[:, 3])
    inter_w = np.maximum(0.0, xB - xA)
    inter_h = np.maximum(0.0, yB - yA)
    inter_area = inter_w * inter_h
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (boxes_b[:, 2] - boxes_b[:, 0]) * (boxes_b[:, 3] - boxes_b[:, 1])
    union = area_a + area_b - inter_area
    return inter_area / (union + 1e-6)

class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.ndarray): return obj.tolist()
        if isinstance(obj, np.float32): return float(obj)
        if isinstance(obj, np.int64): return int(obj)
        return json.JSONEncoder.default(self, obj)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cfg_file', type=str, required=True)
    parser.add_argument('--ckpt', type=str, required=True)
    parser.add_argument('--sam_json', type=str, required=True)
    parser.add_argument('--score_thresh', type=float, default=0.01)
    parser.add_argument('--split', type=str, default='val')
    parser.add_argument('--dataset', type=str, default='drone')
    parser.add_argument('--output_json', type=str, default='evaluation_details_drone.json')
    args = parser.parse_args()
    
    cfg_from_yaml_file(args.cfg_file, cfg)
    logger = common_utils.create_logger()

    logger.info(f"Loading SAM JSON: {args.sam_json}")
    with open(args.sam_json, 'r') as f:
        sam_data = json.load(f)
    sam_lookup = {}
    for item in sam_data:
        sam_lookup[f"{args.dataset}_{item['seq']}_{item['frame']}"] = item 
        sam_lookup[f"{item['seq']}_{item['frame']}"] = item

    split_dir = Path(RAW_DATA_ROOT) / 'splits'
    split_file = split_dir / f'{args.dataset}_{args.split}.txt'
    allowed_seqs = set()
    if split_file.exists():
        with open(split_file, 'r') as f:
            allowed_seqs = {line.strip() for line in f if line.strip()}
    
    temp_set, _, _ = build_dataloader(
        dataset_cfg=cfg.DATA_CONFIG, class_names=cfg.CLASS_NAMES, batch_size=1,
        dist=False, workers=4, logger=logger, training=False
    )

    valid_infos = []
    for info in temp_set.data_infos:
        fid = str(info['frame_id'])
        if fid not in sam_lookup: continue
        item = sam_lookup[fid]
        if allowed_seqs and str(item['seq']) not in allowed_seqs: continue
        valid_infos.append(info)
    
    temp_set.data_infos = valid_infos
    logger.info(f"Evaluated Frames: {len(temp_set)}")
    
    test_loader = DataLoader(temp_set, batch_size=1, shuffle=False, collate_fn=temp_set.collate_batch, num_workers=4)

    model = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=temp_set)
    model.load_params_from_file(filename=args.ckpt, logger=logger, to_cpu=False)
    model.cuda()
    model.eval()

    final_iou3d_list = []
    detailed_results = []
    
    # [MODIFIED] 开启调试，打印前 5 帧的详细信息
    DEBUG_LIMIT = 5 

    logger.info(f"Starting Evaluation Loop (Score Thresh: {args.score_thresh})...")
    with torch.no_grad():
        for i, batch_dict in enumerate(tqdm(test_loader)):
            frame_id = str(batch_dict['frame_id'][0])
            sam_item = sam_lookup.get(frame_id)
            sam_box = sam_item.get('boxes', {}).get('sam', None)
            
            # --- Load GT & Meta ---
            direct_gt_box_list = None
            gt_box_2d_json = None
            meta_data = None
            
            dataset_name = sam_item.get('dataset', args.dataset)
            seq_name = sam_item.get('seq')
            frame_name = sam_item.get('frame')
            
            possible_paths = [
                Path(RAW_DATA_ROOT) / dataset_name / seq_name / frame_name / 'meta_info.json',
                Path(RAW_DATA_ROOT) / seq_name / frame_name / 'meta_info.json',
                Path(RAW_DATA_ROOT) / dataset_name / "data" / seq_name / frame_name / 'meta_info.json',
                Path(RAW_DATA_ROOT) / "data" / dataset_name / seq_name / frame_name / 'meta_info.json'
            ]
            meta_path = next((p for p in possible_paths if p.exists()), None)
            if meta_path:
                try:
                    with open(meta_path) as f:
                        meta_data = json.load(f)
                        if meta_data.get('ground_info'):
                            target_info = meta_data['ground_info'][0]
                            direct_gt_box_list = target_info.get('bbox_3d')
                            gt_box_2d_json = target_info.get('bbox_2d_proj')
                except: pass
            
            if direct_gt_box_list is None:
                direct_gt_box_list = sam_item.get('gt_info', {}).get('bbox_3d')

            if direct_gt_box_list is None: 
                final_iou3d_list.append(0.0)
                continue
            
            if len(direct_gt_box_list) > 7: direct_gt_box_list = direct_gt_box_list[:7]

            # GT 处理：从 Geo Center 转换为 Bottom Center
            gt_box_geo = np.array(direct_gt_box_list)
            gt_box_bottom = gt_box_geo.copy()
            gt_box_bottom[2] -= gt_box_bottom[5] / 2 
            target_gt_box_gpu = torch.tensor(gt_box_bottom).float().cuda().view(1, 7)

            # --- Result Dict ---
            frame_report = {
                "frame_id": frame_id,
                "status": "Fail",
                "gt_box_3d": direct_gt_box_list,
                "seq": seq_name,
                "sam_box_2d": sam_box
            }
            if gt_box_2d_json:
                frame_report["gt_box_2d"] = gt_box_2d_json

            # --- Inference ---
            for k, v in batch_dict.items():
                if isinstance(v, np.ndarray) and k != 'frame_id' and v.dtype.kind != 'U':
                    batch_dict[k] = torch.from_numpy(v).float().cuda()
            
            pred_dicts, _ = model(batch_dict)
            pred_dict = pred_dicts[0]
            
            mask = pred_dict['pred_scores'] > args.score_thresh
            boxes3d_filtered = pred_dict['pred_boxes'][mask]
            scores_filtered = pred_dict['pred_scores'][mask] # 获取分数用于Debug
            
            frame_report["num_3d_preds"] = len(boxes3d_filtered)

            # --- [MODIFIED] Debug Projection Block ---
            if i < DEBUG_LIMIT and meta_data is not None:
                print(f"\n{'='*20} DEBUG: Frame {frame_id} (Seq: {seq_name}) {'='*20}")
                
                # 1. SAM Info
                print(f"[SAM Box]       : {np.array(sam_box).astype(int).tolist() if sam_box else 'None'}")
                
                # 2. GT Info
                # 计算 GT 投影（使用 Bottom Center 逻辑，因为 is_geo_center=False）
                gt_box_bottom_np = gt_box_bottom.reshape(1, 7)
                gt_proj_calc = project_boxes3d_to_image_cv2(gt_box_bottom_np, meta_data, is_geo_center=False)[0]
                
                print(f"[GT 3D Bottom]  : {np.round(gt_box_bottom, 2).tolist()}")
                print(f"[GT 2D Json]    : {gt_box_2d_json}")
                print(f"[GT 2D Calc]    : {gt_proj_calc.astype(int).tolist()}") # 应该与 GT 2D Json 接近

                # 3. Prediction Info
                print(f"[Preds Found]   : {len(boxes3d_filtered)}")
                
                if len(boxes3d_filtered) > 0:
                    pred_boxes_np = boxes3d_filtered.cpu().numpy()
                    pred_scores_np = scores_filtered.cpu().numpy()
                    # 批量投影
                    pred_boxes_2d = project_boxes3d_to_image_cv2(pred_boxes_np, meta_data, is_geo_center=False)
                    
                    # 打印前 3 个置信度最高的预测
                    for idx, (p3d, p2d, scr) in enumerate(zip(pred_boxes_np, pred_boxes_2d, pred_scores_np)):
                        if idx >= 3: break 
                        print(f"  -- Pred #{idx} (Score: {scr:.4f}) --")
                        print(f"     3D Box     : {np.round(p3d[:7], 2).tolist()}")
                        print(f"     2D Project : {p2d.astype(int).tolist()}")

            # --- Fusion & Selection Logic ---
            current_frame_iou = 0.0
            
            if len(boxes3d_filtered) > 0 and sam_box is not None and meta_data is not None:
                # 这里的 boxes2d 仅用于计算 IoU，如果上面 Debug 算过了，理论上可以复用，但为了逻辑隔离保持独立调用
                boxes2d = project_boxes3d_to_image_cv2(boxes3d_filtered.cpu().numpy(), meta_data, is_geo_center=False)
                ious_2d = compute_iou_2d(sam_box, boxes2d)
                
                if len(ious_2d) > 0:
                    best_idx = np.argmax(ious_2d)
                    best_2d_iou = float(ious_2d[best_idx])
                    frame_report["best_2d_iou"] = best_2d_iou
                    
                    if best_2d_iou > 0.01:
                        selected_box_3d = pred_dict['pred_boxes'][mask][best_idx:best_idx+1, :7]
                        iou3d_gpu = iou3d_nms_utils.boxes_iou3d_gpu(selected_box_3d, target_gt_box_gpu)
                        current_frame_iou = iou3d_gpu[0, 0].item()
                        
                        frame_report["best_proj_box_2d"] = boxes2d[best_idx].tolist()
                        frame_report["best_pred_box_3d"] = boxes3d_filtered[best_idx].tolist()

            frame_report["iou_3d"] = float(current_frame_iou)
            if current_frame_iou > 0.25: frame_report["status"] = "Success"
            
            final_iou3d_list.append(current_frame_iou)
            detailed_results.append(frame_report)

    # --- Statistics ---
    if final_iou3d_list:
        all_ious = np.array(final_iou3d_list)
        print(f"\n========== RESULTS: {args.dataset.upper()} ==========")
        print(f"Total Frames: {len(all_ious)}")
        print(f"Acc@0.25    : {np.mean(all_ious >= 0.25):.4f}")
        print(f"Acc@0.50    : {np.mean(all_ious >= 0.50):.4f}")
        print(f"mIoU        : {np.mean(all_ious):.4f}")
        
        with open(args.output_json, 'w') as f:
            json.dump(detailed_results, f, indent=4, cls=NumpyEncoder)
        print(f"Detailed report saved to {args.output_json}")
    else:
        print("No valid frames processed.")

if __name__ == '__main__':
    main()



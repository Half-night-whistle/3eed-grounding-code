import _init_path
import argparse
import datetime
import json
import os
import torch
import numpy as np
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

# ================= 工具函数 =================

def process_calib(lidar2cam_raw):
    """
    直接使用原始矩阵。
    """
    return lidar2cam_raw


def project_boxes3d_to_image(boxes3d, lidar2cam_raw, cam2img):
    lidar2cam = process_calib(lidar2cam_raw)
    boxes3d_corners = box_utils.boxes_to_corners_3d(boxes3d)
    N = boxes3d.shape[0]
    boxes3d_corners_flat = boxes3d_corners.reshape(-1, 3)
    
    boxes3d_corners_hom = np.concatenate(
        [boxes3d_corners_flat, np.ones((boxes3d_corners_flat.shape[0], 1))], axis=1
    )
    
    points_cam_hom = np.dot(lidar2cam, boxes3d_corners_hom.T).T
    
    if cam2img.shape == (3, 4):
        points_img = np.dot(cam2img, points_cam_hom.T).T
    else:
        points_cam_eucl = points_cam_hom[:, :3]
        points_img = np.dot(cam2img, points_cam_eucl.T).T
    
    depth = points_img[:, 2:3]
    
    # 深度保护
    depth[depth < 0.1] = 0.1 
    
    points_img_2d = points_img[:, :2] / depth
    corners_2d = points_img_2d.reshape(N, 8, 2)
    
    min_xy = corners_2d.min(axis=1)
    max_xy = corners_2d.max(axis=1)
    
    return np.concatenate([min_xy, max_xy], axis=1)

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
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.float32):
            return float(obj)
        if isinstance(obj, np.int64):
            return int(obj)
        return json.JSONEncoder.default(self, obj)

# ================= 主流程 =================

def parse_config():
    parser = argparse.ArgumentParser(description='Eval 3D Grounding via 2D Fusion')
    parser.add_argument('--cfg_file', type=str, required=True, help='dataset/model config')
    parser.add_argument('--ckpt', type=str, required=True, help='path to pure 3D model checkpoint')
    parser.add_argument('--sam_json', type=str, required=True, help='path to sam output json')
    parser.add_argument('--score_thresh', type=float, default=0, help='score threshold for 3D proposals')
    parser.add_argument('--split', type=str, default='val', choices=['train', 'val'])
    parser.add_argument('--dataset', type=str, default='quad', help='dataset name: waymo, quad, drone, etc.')
    parser.add_argument('--output_json', type=str, default='evaluation_details.json', help='path to save detailed json report')
    args = parser.parse_args()
    cfg_from_yaml_file(args.cfg_file, cfg)
    return args, cfg

def main():
    args, cfg = parse_config()
    logger = common_utils.create_logger()

    logger.info(f"Loading SAM JSON: {args.sam_json}")
    with open(args.sam_json, 'r') as f:
        sam_data = json.load(f)

    sam_lookup = {}
    for item in sam_data:
        seq = str(item['seq'])
        raw_frame = str(item['frame'])
        sam_lookup[f"{args.dataset}_{seq}_{raw_frame}"] = item 
        sam_lookup[f"waymo_{seq}_{raw_frame}"] = item 
        sam_lookup[f"{seq}_{raw_frame}"] = item

    # 读取 Split
    split_dir = Path(RAW_DATA_ROOT) / 'splits'
    split_filename = f'{args.dataset}_{args.split}.txt'
    split_file = split_dir / split_filename

    allowed_seqs = set()
    if split_file.exists():
        logger.info(f"Loading split from {split_file} ...")
        with open(split_file, 'r') as f:
            allowed_seqs = {line.strip() for line in f if line.strip()}
    else:
        logger.warning(f"Split file {split_file} not found! Trying fallback...")
        fallback_split = split_dir / f'waymo_{args.split}.txt'
        if fallback_split.exists():
             with open(fallback_split, 'r') as f:
                allowed_seqs = {line.strip() for line in f if line.strip()}
        else:
             logger.warning("No split file found! Processing all matched frames.")

    logger.info(f"Building Dataset (Split: {args.split.upper()})...")
    is_training = (args.split == 'train')

    temp_set, _, _ = build_dataloader(
        dataset_cfg=cfg.DATA_CONFIG, class_names=cfg.CLASS_NAMES, batch_size=1,
        dist=False, workers=4, logger=logger, training=is_training
    )

    valid_infos = []
    skipped_by_split = 0
    skipped_by_lookup = 0

    for info in temp_set.data_infos:
        frame_id = str(info['frame_id'])
        if frame_id not in sam_lookup:
            skipped_by_lookup += 1
            continue
        if allowed_seqs:
            item = sam_lookup[frame_id]
            seq_name = str(item['seq'])
            if seq_name not in allowed_seqs and f"{seq_name}" not in allowed_seqs:
                skipped_by_split += 1
                continue
        valid_infos.append(info)

    temp_set.data_infos = valid_infos
    logger.info(f"Matched Frames: {len(temp_set)}")

    test_loader = DataLoader(
        temp_set, batch_size=1, pin_memory=True, num_workers=4,
        shuffle=False, collate_fn=temp_set.collate_batch
    )

    model = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=temp_set)
    model.load_params_from_file(filename=args.ckpt, logger=logger, to_cpu=False)
    model.cuda()
    model.eval()

    final_iou3d_list = []
    detailed_results = []
    
    DEBUG_LIMIT = 3 

    with torch.no_grad():
        for i, batch_dict in enumerate(tqdm(test_loader)):
            frame_id = str(batch_dict['frame_id'][0])
            sam_item = sam_lookup.get(frame_id)

            # 获取 GT
            direct_gt_box_list = None
            dataset_name = sam_item.get('dataset', args.dataset)
            seq_name = sam_item.get('seq')
            frame_name = sam_item.get('frame')
            
            # 路径兼容
            possible_paths = [
                Path(RAW_DATA_ROOT) / dataset_name / seq_name / frame_name / 'meta_info.json',
                Path(RAW_DATA_ROOT) / seq_name / frame_name / 'meta_info.json',
                Path(RAW_DATA_ROOT) / dataset_name / "data" / seq_name / frame_name / 'meta_info.json'
            ]
            meta_path = next((p for p in possible_paths if p.exists()), None)

            if meta_path:
                try:
                    with open(meta_path, 'r') as f:
                        meta_data = json.load(f)
                        if meta_data.get('ground_info'):
                            target_info = meta_data['ground_info'][0]
                            direct_gt_box_list = target_info.get('bbox_3d')
                except: pass

            if direct_gt_box_list is None:
                direct_gt_box_list = sam_item.get('gt_info', {}).get('bbox_3d', None)

            if direct_gt_box_list is None:
                final_iou3d_list.append(0.0)
                continue

            if len(direct_gt_box_list) > 7:
                direct_gt_box_list = direct_gt_box_list[:7]

            l2c = batch_dict['trans_lidar_to_cam'][0]
            if isinstance(l2c, torch.Tensor): l2c = l2c.cpu().numpy()
                
            c2i = batch_dict['trans_cam_to_img'][0]
            if isinstance(c2i, torch.Tensor): c2i = c2i.cpu().numpy()

            if i < DEBUG_LIMIT:
                print(f"\n[DEBUG Frame {i}] Check Z:")
                center_world = np.array(direct_gt_box_list[:3] + [1.0])
                center_cam = np.matmul(l2c, center_world)
                print(f"  > Cam Pos: {center_cam[:3]} (Z should be approx {direct_gt_box_list[0]:.2f})")

            frame_report = {
                "frame_id": frame_id,
                "status": "Fail",
                "gt_box_3d": direct_gt_box_list,
                "seq": seq_name
            }
            
            sam_box = sam_item.get('boxes', {}).get('sam', None)
            frame_report["sam_box_2d"] = sam_box

            target_gt_box_gpu = torch.tensor(direct_gt_box_list).float().cuda().view(1, 7)

            # 模型推理
            for k, v in batch_dict.items():
                if k != 'frame_id' and isinstance(v, np.ndarray) and v.dtype.kind not in {'U', 'S'}:
                    batch_dict[k] = torch.from_numpy(v).float().cuda()

            pred_dicts, _ = model(batch_dict)
            pred_dict = pred_dicts[0]
            scores = pred_dict['pred_scores'].cpu().numpy()
            boxes3d = pred_dict['pred_boxes'].cpu().numpy()
            mask = scores > args.score_thresh
            boxes3d_filtered = boxes3d[mask]

            frame_report["num_3d_preds"] = len(boxes3d_filtered)

            # 投影 GT
            gt_box_3d_np = np.array(direct_gt_box_list).reshape(1, 7)
            gt_box_2d_proj = project_boxes3d_to_image(gt_box_3d_np, l2c, c2i)
            if len(gt_box_2d_proj) > 0:
                frame_report["gt_box_2d"] = gt_box_2d_proj[0].tolist()

            # 匹配
            current_frame_iou = 0.0
            frame_report["3d_detector_found_target"] = False
            
            if len(boxes3d_filtered) > 0:
                pred_boxes_gpu = pred_dict['pred_boxes'][mask][:, :7]
                all_ious_gpu = iou3d_nms_utils.boxes_iou3d_gpu(pred_boxes_gpu, target_gt_box_gpu)
                max_iou = all_ious_gpu.max().item()
                frame_report["max_iou_in_all_candidates"] = max_iou
                if max_iou > 0.5:
                     frame_report["3d_detector_found_target"] = True

                if sam_box is not None:
                    boxes2d = project_boxes3d_to_image(boxes3d_filtered, l2c, c2i)
                    ious_2d = compute_iou_2d(sam_box, boxes2d)
                    if len(ious_2d) > 0:
                        best_idx = np.argmax(ious_2d)
                        best_2d_iou = float(ious_2d[best_idx])
                        frame_report["best_2d_iou"] = best_2d_iou
                        
                        best_pred_box_gpu = pred_dict['pred_boxes'][mask][best_idx:best_idx+1, :7]
                        iou3d_gpu = iou3d_nms_utils.boxes_iou3d_gpu(best_pred_box_gpu, target_gt_box_gpu)
                        current_frame_iou = iou3d_gpu[0, 0].item()
                        
                        frame_report["best_proj_box_2d"] = boxes2d[best_idx].tolist()
                        frame_report["best_pred_box_3d"] = boxes3d_filtered[best_idx].tolist()
                        
            frame_report["iou_3d"] = float(current_frame_iou)
            if current_frame_iou > 0.25: frame_report["status"] = "Success"
            
            final_iou3d_list.append(current_frame_iou)
            detailed_results.append(frame_report)

    # 统计
    if final_iou3d_list:
        all_ious = np.array(final_iou3d_list)
        acc_025 = np.mean(all_ious >= 0.25)
        acc_050 = np.mean(all_ious >= 0.50)
        miou = np.mean(all_ious)
        
        recall_count = sum([1 for r in detailed_results if r.get("3d_detector_found_target", False)])
        recall_rate = recall_count / len(detailed_results)

        print(f"\nDataset:         {args.dataset.upper()}")
        print(f"Total Frames:    {len(all_ious)}")
        print(f"Detector Recall: {recall_rate:.4f}")
        print(f"Acc@0.25:        {acc_025:.4f}")
        print(f"Acc@0.50:        {acc_050:.4f}")
        print(f"mIoU:            {miou:.4f}")

        logger.info(f"Dataset: {args.dataset.upper()}")
        logger.info(f"Acc@0.25: {acc_025:.4f}")
        logger.info(f"mIoU:     {miou:.4f}")

        with open(args.output_json, 'w') as f:
            json.dump(detailed_results, f, indent=4, cls=NumpyEncoder)
        logger.info(f"Report saved to {args.output_json}")

if __name__ == '__main__':
    main()

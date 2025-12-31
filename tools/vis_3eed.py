import _init_path
import argparse
import os
import torch
import numpy as np
import cv2
from pathlib import Path
import matplotlib.pyplot as plt

from pcdet.config import cfg, cfg_from_yaml_file
from pcdet.datasets import build_dataloader
from pcdet.models import build_network, load_data_to_gpu
from pcdet.utils import common_utils, box_utils

# ================= 配置区域 =================
IMAGE_EXTENSIONS = ['.jpg', '.png', '.jpeg']
CAMERA_ID = 'image' 

CKPT_FILE = "/data1/fxy/track5/output/dataset_configs/3eed/pvrcnn_3eed/final_clean_4gpu/ckpt/checkpoint_epoch_50.pth"
# ===========================================

def check_numpy_to_torch(x):
    if isinstance(x, torch.Tensor):
        return x
    return torch.from_numpy(x).float()

def project_to_image(boxes3d, lidar_to_cam, intrinsic, frame_id="debug"):
    if boxes3d is None or len(boxes3d) == 0:
        return None, None

    corners3d = box_utils.boxes_to_corners_3d(boxes3d) # (N, 8, 3)
    
    # 扩展成齐次坐标
    corners3d_hom = torch.cat([corners3d, torch.ones((corners3d.shape[0], 8, 1)).to(corners3d.device)], dim=-1)
    
    lidar_to_cam = check_numpy_to_torch(lidar_to_cam).to(corners3d.device)
    intrinsic = check_numpy_to_torch(intrinsic).to(corners3d.device)

    # 修复内参形状 (3x4 -> 3x3)
    if intrinsic.shape[0] == 3 and intrinsic.shape[1] == 4:
        intrinsic = intrinsic[:, :3]
    elif intrinsic.shape[0] == 4 and intrinsic.shape[1] == 4:
        intrinsic = intrinsic[:3, :3]
    intrinsic = intrinsic.float()

    # 1. Lidar -> Camera (Rigid Transform)
    # 此时得到的 corners_cam 仍然沿用 Lidar 坐标系定义 (X=前, Y=左, Z=上)
    corners_cam = torch.matmul(corners3d_hom, lidar_to_cam.t())
    
    # 2. [关键修复] 坐标轴修正：从 Lidar 定义转为 Camera 光学定义
    # 原始: x=前, y=左, z=上
    # 目标: x=右, y=下, z=前
    # 变换: x_new = -y_old, y_new = -z_old, z_new = x_old
    x_old = corners_cam[..., 0]
    y_old = corners_cam[..., 1]
    z_old = corners_cam[..., 2]
    
    corners_cam_rect = torch.stack([-y_old, -z_old, x_old], dim=-1)

    # [调试打印] 检查修正后的深度 Z
    # if frame_id != "done":
    #    print(f"--- Frame {frame_id} Debug (Corrected) ---")
    #    print(f"Sample Depth (Z): {corners_cam_rect[0, :, 2].min().item():.2f} to {corners_cam_rect[0, :, 2].max().item():.2f}")

    # 3. 剔除相机后方的框 (Z < 0.1)
    valid_mask = (corners_cam_rect[..., 2] > 0.1).any(dim=1) 
    
    # 4. Camera -> Image (透视投影)
    pts_cam = corners_cam_rect[..., :3].float()
    pts_img = torch.matmul(pts_cam, intrinsic.t())
    
    # 归一化: u = x/z, v = y/z
    pts_img_2d = pts_img[..., :2] / torch.clamp(pts_img[..., 2:3], min=1e-5)
    
    return pts_img_2d, valid_mask

def draw_projected_box3d(image, corners, color=(0, 255, 0), thickness=2):
    corners = corners.astype(np.int32)
    h, w = image.shape[:2]
    # 简单的越界保护
    corners[:, 0] = np.clip(corners[:, 0], 0, w)
    corners[:, 1] = np.clip(corners[:, 1], 0, h)

    # 画底面
    for k in range(4):
        i, j = k, (k + 1) % 4
        cv2.line(image, tuple(corners[i]), tuple(corners[j]), color, thickness)
    # 画顶面
    for k in range(4):
        i, j = k + 4, (k + 1) % 4 + 4
        cv2.line(image, tuple(corners[i]), tuple(corners[j]), color, thickness)
    # 画立柱
    for k in range(4):
        cv2.line(image, tuple(corners[k]), tuple(corners[k + 4]), color, thickness)
    
    # 画车头方向 (Front face cross)
    cv2.line(image, tuple(corners[0]), tuple(corners[5]), color, 1)
    cv2.line(image, tuple(corners[1]), tuple(corners[4]), color, 1)

    return image

def main():
    cfg_file = "cfgs/dataset_configs/3eed/pvrcnn_3eed.yaml"
    save_dir = Path("vis_2d_results")
    save_dir.mkdir(exist_ok=True)

    logger = common_utils.create_logger()
    cfg_from_yaml_file(cfg_file, cfg)

    test_set, test_loader, _ = build_dataloader(
        dataset_cfg=cfg.DATA_CONFIG,
        class_names=cfg.CLASS_NAMES,
        batch_size=1,
        dist=False, workers=1, logger=logger, training=False
    )

    model = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=test_set)
    model.load_params_from_file(filename=CKPT_FILE, logger=logger, to_cpu=False)
    model.cuda()
    model.eval()

    print(f"🚀 开始 2D 可视化...")
    print(f"📂 结果将保存到: {save_dir.resolve()}")

    with torch.no_grad():
        for i, batch_dict in enumerate(test_loader):
            load_data_to_gpu(batch_dict)
            pred_dicts, _ = model(batch_dict)
            frame_id = batch_dict['frame_id'][0]
            
            if 'trans_lidar_to_cam' not in batch_dict or 'trans_cam_to_img' not in batch_dict:
                continue

            lidar_to_cam = batch_dict['trans_lidar_to_cam'][0]
            intrinsic = batch_dict['trans_cam_to_img'][0]
            
            # --- 寻找图像 ---
            info = test_set.data_infos[i]
            lidar_rel_path = info['point_clout_path'] 
            lidar_abs_path = os.path.join(test_set.root_path, lidar_rel_path)
            base_dir = os.path.dirname(lidar_abs_path)
            
            image_path = None
            for ext in IMAGE_EXTENSIONS:
                try_path = os.path.join(base_dir, f"{CAMERA_ID}{ext}")
                if os.path.exists(try_path):
                    image_path = try_path
                    break
            
            if image_path is None or not os.path.exists(image_path):
                print(f"[Skip] Image not found: {base_dir}")
                continue

            image = cv2.imread(image_path)
            if image is None: continue

            # --- 绘制 GT ---
            gt_boxes = batch_dict['gt_boxes'][0]
            mask_gt = (torch.abs(gt_boxes).sum(dim=1) > 0)
            gt_boxes = gt_boxes[mask_gt]
            
            gt_corners, gt_mask = project_to_image(gt_boxes[:, :7], lidar_to_cam, intrinsic)
            
            # 🔴 [修复2] 检查是否为 None (project_to_image 现在返回 None 如果没框)
            if gt_corners is not None and gt_mask is not None:
                gt_corners = gt_corners.cpu().numpy()
                gt_mask = gt_mask.cpu().numpy()
                for idx, corners in enumerate(gt_corners):
                    if gt_mask[idx]:
                        image = draw_projected_box3d(image, corners, color=(0, 0, 255)) # Red

            # --- 绘制 Pred ---
            pred_boxes = pred_dicts[0]['pred_boxes']
            pred_scores = pred_dicts[0]['pred_scores']
            mask_score = pred_scores > 0.05
            pred_boxes = pred_boxes[mask_score]
            
            pred_corners, pred_mask = project_to_image(pred_boxes, lidar_to_cam, intrinsic)
            
            # 🔴 [修复3] 同样检查是否为 None
            if pred_corners is not None and pred_mask is not None:
                pred_corners = pred_corners.cpu().numpy()
                pred_mask = pred_mask.cpu().numpy()
                for idx, corners in enumerate(pred_corners):
                    if pred_mask[idx]:
                        image = draw_projected_box3d(image, corners, color=(0, 255, 0)) # Green

            save_path = save_dir / f"{frame_id}.jpg"
            cv2.imwrite(str(save_path), image)
            print(f"Saved: {save_path}")

            if i >= 20: break

if __name__ == '__main__':
    main()
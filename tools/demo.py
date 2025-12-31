# # # # import argparse
# # # # import cv2
# # # # import numpy as np
# # # # import torch
# # # # from pathlib import Path
# # # # from tqdm import tqdm

# # # # from pcdet.config import cfg, cfg_from_yaml_file
# # # # from pcdet.datasets import build_dataloader
# # # # from pcdet.models import build_network, load_data_to_gpu
# # # # from pcdet.utils import common_utils

# # # # def project_to_image(points_3d, calib):
# # # #     """
# # # #     将 3D 点投影到 2D 图像平面
# # # #     """
# # # #     E = calib['E']
# # # #     K = calib['I']
# # # #     D = calib['D']

# # # #     # 1. Lidar/World -> Camera
# # # #     points_hom = np.hstack((points_3d, np.ones((points_3d.shape[0], 1))))
# # # #     points_cam = points_hom @ E.T
# # # #     points_cam = points_cam[:, :3]

# # # #     # 2. Camera -> Image (Project)
# # # #     rvec = np.zeros((3, 1))
# # # #     tvec = np.zeros((3, 1))
# # # #     image_points, _ = cv2.projectPoints(points_cam.astype(np.float32), rvec, tvec, K, D)
    
# # # #     return image_points.reshape(-1, 2), points_cam[:, 2]

# # # # def draw_box_on_image(image, boxes, color=(0, 255, 0), calib=None, thickness=2):
# # # #     """
# # # #     在图像上绘制 3D 框
# # # #     boxes: (N, 7) [x, y, z, l, w, h, rot]
# # # #     """
# # # #     if len(boxes) == 0:
# # # #         return image

# # # #     img_h, img_w = image.shape[:2]

# # # #     for i in range(len(boxes)):
# # # #         box = boxes[i]
# # # #         x, y, z, l, w, h, rot = box
        
# # # #         # 3D 框的 8 个角点 (OpenPCDet 坐标系: x-前, y-左, z-上, xyz为中心)
# # # #         x_corners = [l/2, l/2, -l/2, -l/2, l/2, l/2, -l/2, -l/2]
# # # #         y_corners = [w/2, -w/2, -w/2, w/2, w/2, -w/2, -w/2, w/2]
# # # #         z_corners = [h/2, h/2, h/2, h/2, -h/2, -h/2, -h/2, -h/2]
        
# # # #         # 旋转
# # # #         c, s = np.cos(rot), np.sin(rot)
# # # #         R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
# # # #         corners_3d = np.vstack([x_corners, y_corners, z_corners])
# # # #         corners_3d = np.dot(R, corners_3d).T
        
# # # #         # 平移
# # # #         corners_3d = corners_3d + np.array([x, y, z])
        
# # # #         # 投影
# # # #         pts_2d, depth = project_to_image(corners_3d, calib)
        
# # # #         # 过滤相机后方的点
# # # #         if np.any(depth < 0): continue
            
# # # #         pts_2d = pts_2d.astype(int)
        
# # # #         # 简单的出界过滤
# # # #         if np.all((pts_2d[:,0] < 0) | (pts_2d[:,0] >= img_w) | (pts_2d[:,1] < 0) | (pts_2d[:,1] >= img_h)):
# # # #             continue

# # # #         # 绘制连线
# # # #         lines = [
# # # #             (0, 1), (1, 2), (2, 3), (3, 0), # Top
# # # #             (4, 5), (5, 6), (6, 7), (7, 4), # Bottom
# # # #             (0, 4), (1, 5), (2, 6), (3, 7)  # Sides
# # # #         ]
        
# # # #         for start, end in lines:
# # # #             cv2.line(image, tuple(pts_2d[start]), tuple(pts_2d[end]), color, thickness)
            
# # # #         # 标记车头方向 (0-1 是顶面前棱)
# # # #         front_pt = ((pts_2d[0] + pts_2d[1]) / 2).astype(int)
# # # #         cv2.circle(image, tuple(front_pt), 4, color, -1) # 实心圆点表示车头

# # # #     return image

# # # # def main():
# # # #     parser = argparse.ArgumentParser(description='arg parser')
# # # #     parser.add_argument('--cfg_file', type=str, default='cfgs/dataset_configs/3eed/pvrcnn_3eed.yaml')
# # # #     parser.add_argument('--ckpt', type=str, required=True)
# # # #     parser.add_argument('--save_dir', type=str, default='vis_results')
# # # #     parser.add_argument('--num_samples', type=int, default=50)
# # # #     parser.add_argument('--score_thresh', type=float, default=0.3)

# # # #     args = parser.parse_args()
    
# # # #     logger = common_utils.create_logger()
# # # #     cfg_from_yaml_file(args.cfg_file, cfg)
    
# # # #     dataset, _, _ = build_dataloader(
# # # #         dataset_cfg=cfg.DATA_CONFIG,
# # # #         class_names=cfg.CLASS_NAMES,
# # # #         batch_size=1,
# # # #         dist=False, workers=1,
# # # #         logger=logger,
# # # #         training=False
# # # #     )
    
# # # #     model = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=dataset)
# # # #     model.load_params_from_file(filename=args.ckpt, logger=logger, to_cpu=True)
# # # #     model.cuda()
# # # #     model.eval()
    
# # # #     save_path = Path(args.save_dir)
# # # #     save_path.mkdir(parents=True, exist_ok=True)
# # # #     logger.info(f'Saving visualizations to {save_path}...')
    
# # # #     with torch.no_grad():
# # # #         for idx, data_dict in tqdm(enumerate(dataset), total=args.num_samples):
# # # #             if idx >= args.num_samples: break
            
# # # #             frame_id = data_dict['frame_id']
# # # #             info = dataset.data_infos[idx]
# # # #             calib = info['calib']
# # # #             platform = info.get('platform', 'unknown') # 获取平台信息

# # # #             # 读取图像
# # # #             img_file_path = dataset.root_path / info['image_path']
# # # #             if not img_file_path.exists():
# # # #                 continue
# # # #             image = cv2.imread(str(img_file_path))
            
# # # #             # 推理
# # # #             data_dict = dataset.collate_batch([data_dict])
# # # #             load_data_to_gpu(data_dict)
# # # #             pred_dicts, _ = model.forward(data_dict)
            
# # # #             # 获取结果
# # # #             pred_boxes = pred_dicts[0]['pred_boxes'].cpu().numpy()
# # # #             pred_scores = pred_dicts[0]['pred_scores'].cpu().numpy()
# # # #             gt_boxes = data_dict['gt_boxes'][0].cpu().numpy()
            
# # # #             # 过滤低分
# # # #             mask = pred_scores > args.score_thresh
# # # #             pred_boxes = pred_boxes[mask]
            
# # # #             # === 关键修正：如果是 Drone 平台，还原 Z 轴偏移 ===
# # # #             if platform == 'drone':
# # # #                 # 训练时加了 1.8，投影回原始图片时要减去 1.8
# # # #                 pred_boxes[:, 2] -= 1.8
# # # #                 gt_boxes[:, 2] -= 1.8
# # # #             # ===============================================

# # # #             # 去除 GT padding
# # # #             gt_mask = (gt_boxes[:, 3] > 0) & (gt_boxes[:, 4] > 0)
# # # #             gt_boxes = gt_boxes[gt_mask]
            
# # # #             # 绘制
# # # #             # Ground Truth = 绿色
# # # #             image = draw_box_on_image(image, gt_boxes[:, :7], color=(0, 255, 0), calib=calib)
# # # #             # Prediction = 蓝色
# # # #             image = draw_box_on_image(image, pred_boxes, color=(255, 0, 0), calib=calib)
            
# # # #             safe_id = str(frame_id).replace('/', '_')
# # # #             cv2.imwrite(str(save_path / f"{safe_id}.jpg"), image)

# # # #     logger.info('Visualization done.')

# # # # if __name__ == '__main__':
# # # #     main()
# # # import pickle
# # # import numpy as np
# # # from pathlib import Path

# # # # 你提供的绝对路径
# # # PKL_PATH = '/data1/fxy/track5/3eed_dataset/pi3det_infos_train.pkl'

# # # # 报错日志中出现的一个具体 ID
# # # TARGET_ID = "waymo_15959580576639476066_5087_580_5107_580_0084_1"

# # # def rigorous_check():
# # #     path = Path(PKL_PATH)
# # #     if not path.exists():
# # #         print(f"[Error] 文件不存在: {path}")
# # #         return

# # #     print(f"正在加载: {path} ...")
# # #     with open(path, 'rb') as f:
# # #         infos = pickle.load(f)
    
# # #     print(f"加载完成，共包含 {len(infos)} 条数据。")
# # #     print(f"正在搜索 ID: {TARGET_ID} ...")

# # #     found_info = None
# # #     for info in infos:
# # #         # 复用 dataset 中的 ID 获取逻辑
# # #         fid = str(info.get('sequence_name', info.get('frame_id', 'Unknown')))
# # #         if fid == TARGET_ID:
# # #             found_info = info
# # #             break
    
# # #     if found_info is None:
# # #         print(f"[Warning] 未在 pkl 中找到 ID: {TARGET_ID}")
# # #         # 尝试打印前5个ID，看看长什么样
# # #         print("前5个数据的 ID 示例:")
# # #         for i in range(min(5, len(infos))):
# # #             print(f"  - {infos[i].get('sequence_name', infos[i].get('frame_id', 'Unknown'))}")
# # #         return

# # #     print("\n" + "="*60)
# # #     print(f"【诊断报告】 ID: {TARGET_ID}")
# # #     print("="*60)
    
# # #     # 1. 检查 ground_info 字段
# # #     if 'ground_info' not in found_info:
# # #         print("[Critical] 'ground_info' 字段缺失！")
# # #         print(f"可用字段: {list(found_info.keys())}")
# # #     else:
# # #         g_info = found_info['ground_info']
# # #         print(f"[ground_info] 类型: {type(g_info)}")
        
# # #         if isinstance(g_info, list):
# # #             print(f"[ground_info] 列表长度: {len(g_info)}")
# # #             if len(g_info) == 0:
# # #                 print("[Critical] ground_info 列表为空 []")
# # #             else:
# # #                 # 2. 深度检查列表中的第一项
# # #                 first_item = g_info[0]
# # #                 print("\n>>> 第一项 (Item 0) 的所有 Keys: <<<")
# # #                 print(list(first_item.keys()))
                
# # #                 print("\n>>> 关键字段检查: <<<")
# # #                 keys_to_check = ['bbox_3d', 'gt_boxes_lidar', 'box3d_lidar', 'box', 'caption']
# # #                 for k in keys_to_check:
# # #                     if k in first_item:
# # #                         val = first_item[k]
# # #                         val_shape = np.array(val).shape if isinstance(val, (list, np.ndarray)) else "N/A"
# # #                         print(f"  [√] {k}: Found! (Shape: {val_shape})")
# # #                     else:
# # #                         print(f"  [x] {k}: Not Found")
# # #         else:
# # #             print(f"[Critical] ground_info 不是列表，而是: {g_info}")

# # #     # 3. 检查是否有 annos (备用数据源)
# # #     if 'annos' in found_info:
# # #         print("\n[Info] 发现 'annos' 字段 (标准 Waymo 格式):")
# # #         print(f"  Keys: {list(found_info['annos'].keys())}")
# # #         if 'gt_boxes_lidar' in found_info['annos']:
# # #              print(f"  gt_boxes_lidar shape: {found_info['annos']['gt_boxes_lidar'].shape}")

# # # if __name__ == "__main__":
# # #     rigorous_check()

# # import pickle
# # import numpy as np
# # from pathlib import Path
# # from tqdm import tqdm
# # import argparse

# # def parse_args():
# #     parser = argparse.ArgumentParser(description="Analyze Waymo LiDAR Point Cloud Range")
# #     parser.add_argument('--info_path', type=str, default='../3eed_dataset/pi3det_infos_train.pkl', help='Path to info pkl')
# #     parser.add_argument('--root_path', type=str, default='/data1/fxy/track5/3eed_dataset', help='Dataset root path')
# #     parser.add_argument('--sample_rate', type=int, default=10, help='Check every Nth frame (to save time)')
# #     return parser.parse_args()

# # def get_lidar(root_path, info):
# #     """从 info 加载点云，兼容 .npy 和 .bin"""
# #     rel_path = info.get('point_clout_path', info.get('lidar_path'))
# #     if not rel_path:
# #         return None
    
# #     lidar_file = Path(root_path) / rel_path
    
# #     if not lidar_file.exists():
# #         return None

# #     try:
# #         if str(lidar_file).endswith('.npy'):
# #             points = np.load(lidar_file)
# #         else:
# #             points = np.fromfile(str(lidar_file), dtype=np.float32)
            
# #         # Reshape logic
# #         if points.ndim == 1:
# #             if points.shape[0] % 5 == 0: points = points.reshape(-1, 5)
# #             elif points.shape[0] % 6 == 0: points = points.reshape(-1, 6)
# #             elif points.shape[0] % 4 == 0: points = points.reshape(-1, 4)
# #             else: return None
            
# #         return points[:, :3] # 只取 XYZ
# #     except:
# #         return None

# # def main():
# #     args = parse_args()
# #     info_path = Path(args.info_path)
# #     root_path = Path(args.root_path)

# #     if not info_path.exists():
# #         print(f"Error: Info file not found at {info_path}")
# #         return

# #     print(f"Loading infos from {info_path}...")
# #     with open(info_path, 'rb') as f:
# #         infos = pickle.load(f)

# #     # 只看 Waymo 数据
# #     waymo_infos = [x for x in infos if 'waymo' in x.get('platform', '').lower() or x['frame_id'].startswith('waymo')]
# #     print(f"Total Waymo frames found: {len(waymo_infos)}")
    
# #     if len(waymo_infos) == 0:
# #         print("No Waymo frames found in info file!")
# #         return

# #     # 抽样
# #     check_infos = waymo_infos[::args.sample_rate]
# #     print(f"Checking {len(check_infos)} frames (Sample Rate: {args.sample_rate})...")

# #     # 统计变量
# #     min_xyz = np.array([1000.0, 1000.0, 1000.0])
# #     max_xyz = np.array([-1000.0, -1000.0, -1000.0])
    
# #     # 覆盖率检查标准 (OpenPCDet 默认 Waymo 范围)
# #     STANDARD_RANGE = [-75.2, -75.2, -2, 75.2, 75.2, 4] 
# #     points_in_range_count = 0
# #     total_points_count = 0

# #     for info in tqdm(check_infos):
# #         points = get_lidar(root_path, info)
# #         if points is None:
# #             continue
        
# #         # 更新极值
# #         curr_min = points.min(axis=0)
# #         curr_max = points.max(axis=0)
        
# #         min_xyz = np.minimum(min_xyz, curr_min)
# #         max_xyz = np.maximum(max_xyz, curr_max)
        
# #         # 检查落在标准范围内的点数
# #         mask = (points[:, 0] >= STANDARD_RANGE[0]) & (points[:, 0] <= STANDARD_RANGE[3]) & \
# #                (points[:, 1] >= STANDARD_RANGE[1]) & (points[:, 1] <= STANDARD_RANGE[4]) & \
# #                (points[:, 2] >= STANDARD_RANGE[2]) & (points[:, 2] <= STANDARD_RANGE[5])
        
# #         points_in_range_count += np.sum(mask)
# #         total_points_count += points.shape[0]

# #     print("\n" + "="*40)
# #     print(" 📊 Waymo LiDAR Statistics Report")
# #     print("="*40)
# #     print(f"X Range: [{min_xyz[0]:.2f}, {max_xyz[0]:.2f}]")
# #     print(f"Y Range: [{min_xyz[1]:.2f}, {max_xyz[1]:.2f}]")
# #     print(f"Z Range: [{min_xyz[2]:.2f}, {max_xyz[2]:.2f}]")
# #     print("-" * 40)
    
# #     coverage = (points_in_range_count / total_points_count) * 100
# #     print(f"Standard Range Coverage ([-75.2, 75.2]): {coverage:.4f}%")
    
# #     print("\n💡 Analysis:")
# #     if coverage > 99.0:
# #         print("✅ The standard range [-75.2, 75.2] is excellent.")
# #         print("   It covers >99% of points while keeping voxel resolution high.")
# #         print("   -> Keep YAML as is.")
# #     else:
# #         print("⚠️ Significant points detected outside standard range!")
# #         print(f"   You are losing {100-coverage:.2f}% of data.")
# #         print("   -> Consider expanding POINT_CLOUD_RANGE in yaml.")
# #         print("   -> BUT REMEMBER: Increasing range requires increasing grid size (GPU memory cost).")

# # if __name__ == "__main__":
# #     main()
# import numpy as np
# import os
# from pathlib import Path
# from tqdm import tqdm
# import glob

# # ================= 配置区域 =================
# # 请替换为你服务器上存放 npz 特征文件的实际目录
# # 根据你的 dataset 代码，通常在 data/pi3det/qwen3_ctx_features_clean 或类似位置
# import numpy as np
# import os
# import glob

# # 根据你的日志，这是你的 Quad 数据路径
# DATA_ROOT = "/data1/fxy/track5/3eed_dataset/quad"

# def check_lidar_file():
#     # 1. 寻找第一个 .bin 或 .npy 文件
#     # 根据日志，你的文件结构是 quad/seq_name/frame_id/lidar.bin
#     search_pattern = os.path.join(DATA_ROOT, "**", "lidar.bin")
#     files = glob.glob(search_pattern, recursive=True)
    
#     if not files:
#         # 如果找不到 bin，试试 npy
#         search_pattern = os.path.join(DATA_ROOT, "**", "*.npy")
#         files = glob.glob(search_pattern, recursive=True)

#     if not files:
#         print(f"[Error] No .bin or .npy files found in {DATA_ROOT}")
#         return

#     # 取第一个文件做样本
#     sample_file = files[0]
#     print(f"🔍 正在检查样本文件: {sample_file}")

#     # 2. 读取原始数据
#     try:
#         if sample_file.endswith('.bin'):
#             # .bin 通常是 float32 二进制流
#             raw_data = np.fromfile(sample_file, dtype=np.float32)
#         else:
#             raw_data = np.load(sample_file)
#             raw_data = raw_data.flatten()
#     except Exception as e:
#         print(f"[Error] 读取失败: {e}")
#         return

#     count = len(raw_data)
#     print(f"📊 数据总 Float 数量: {count}")
#     print("-" * 40)

#     # 3. 维度假设分析
#     possible_dims = []
#     for dim in [3, 4, 5, 6]:
#         if count % dim == 0:
#             num_points = count // dim
#             possible_dims.append(dim)
#             print(f"✅ 可能是 {dim} 维 -> 对应 {num_points} 个点")
#         else:
#             print(f"❌ 不可能是 {dim} 维 (无法整除)")

#     print("-" * 40)
#     print("🧐 数值观察 (前 24 个 float):")
#     # 打印前几个点的数据来人工判断
#     # 如果是 3维: x, y, z, x, y, z...
#     # 如果是 4维: x, y, z, i, x, y, z, i...
    
#     # 格式化打印
#     np.set_printoptions(suppress=True, precision=4)
#     print(raw_data[:24])
    
#     print("-" * 40)
#     print("🧠 智能推断:")
    
#     # 取前 12 个数分析
#     if len(raw_data) >= 12:
#         # 假设是 4 维，检查第 4, 8, 12 个数 (索引 3, 7, 11)
#         candidates_i_4dim = raw_data[3::4][:5]
#         # 假设是 3 维，检查数值分布
        
#         print(f"如果按 4 维切分，第4列(强度?)数值为: {candidates_i_4dim}")
        
#         # 强度通常是 0~1 的小数，或者 0~255 的整数。
#         # 如果第4个数看起来像坐标（比如几十、几百），那通常说明不是 4 维。
#         if np.any(np.abs(candidates_i_4dim) > 100):
#              print(">> 推断: 极大概率是 [3维]！因为假设的第4维数值很大，看起来像是下一行的坐标 X/Y。")
#         elif np.all(candidates_i_4dim == 0):
#              print(">> 推断: 可能是 [4维] (全0强度) 或者 [3维]。")
#         else:
#              print(">> 推断: 需要人工看上面的数值确认。")

# if __name__ == "__main__":
#     check_lidar_file()
import numpy as np
import cv2
import os

# ================= 配置区域 =================
IMAGE_PATH = "/data1/fxy/track5/3eed_dataset/drone/Outdoor_Day_penno_parking_2/000877/image.jpg"
SAVE_PATH = "./visualization_comparison.jpg"

# 提供的 2D 标注 [x1, y1, x2, y2]
GT_BBOX_2D = [                        387,
        0,
        714,
        117]

# 3D Bounding Box Data
BBOX_3D = np.array([
    18.722388916412946,
    1.604814305042897,
    -0.5816351121360502,
    4.4283998566226055,
    1.9552893981882031,
    1.6318883563726398,
    1.115378939490797,
    0.5665916800498962,
    1.0
])

INTRINSIC = np.array([
[
      1266.4626100231476,
      0.0,
      649.0974421698934
    ],
    [
      0.0,
      1264.854376051191,
      363.35085318485955
    ],
    [
      0.0,
      0.0,
      1.0
    ]
])

EXTRINSIC = np.array([
    [
      0.005488851945434863,
      -0.9998342156731075,
      -0.01736126935721563,
      0.019828336506030587
    ],
    [
      -0.2638105849984253,
      0.015298650385302866,
      -0.964453174881605,
      -0.14336151374807526
    ],
    [
      0.9645588876513143,
      0.009873827310671868,
      -0.2636828773112305,
      -0.2214161972540004
    ],
    [
      0.0,
      0.0,
      0.0,
      1.0
    ]
])

# ================= 工具函数 =================

def rotz(t):
    """Rotation about the z-axis."""
    c = np.cos(t)
    s = np.sin(t)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])

def get_3d_box_corners(bbox):
    """生成 3D 框的世界坐标系角点"""
    x, y, z = bbox[0:3]
    l, w, h = bbox[3:6]
    yaw = bbox[6]

    # 定义局部坐标系角点
    x_corners = np.array([l/2, l/2, -l/2, -l/2, l/2, l/2, -l/2, -l/2])
    y_corners = np.array([w/2, -w/2, -w/2, w/2, w/2, -w/2, -w/2, w/2])
    z_corners = np.array([h/2, h/2, h/2, h/2, -h/2, -h/2, -h/2, -h/2])
    
    corners_local = np.vstack([x_corners, y_corners, z_corners])
    
    # 旋转 (Yaw)
    R = rotz(yaw)
    corners_world = np.dot(R, corners_local)
    
    # 平移
    corners_world[0, :] += x
    corners_world[1, :] += y
    corners_world[2, :] += z
    
    return corners_world.T

def project_to_image(corners_3d, intrinsic, extrinsic):
    """将 3D 点投影到 2D 图像平面"""
    corners_hom = np.hstack((corners_3d, np.ones((corners_3d.shape[0], 1))))
    points_cam = corners_hom @ extrinsic.T
    
    rvec = np.zeros((3, 1))
    tvec = np.zeros((3, 1))
    dist_coeffs = np.zeros((4, 1))
    
    image_points, _ = cv2.projectPoints(
        points_cam[:, :3].astype(np.float32), 
        rvec, tvec, intrinsic, dist_coeffs
    )
    return image_points.reshape(-1, 2)

def draw_projected_box_3d(image, qs, color=(0, 255, 0), thickness=2):
    """绘制 3D 框的连线 (绿色)"""
    qs = qs.astype(np.int32)
    for k in range(0, 4):
        # Top Face
        i, j = k, (k + 1) % 4
        cv2.line(image, tuple(qs[i]), tuple(qs[j]), color, thickness)
        # Bottom Face
        i, j = k + 4, (k + 1) % 4 + 4
        cv2.line(image, tuple(qs[i]), tuple(qs[j]), color, thickness)
        # Pillars
        i, j = k, k + 4
        cv2.line(image, tuple(qs[i]), tuple(qs[j]), color, thickness)
    return image

# ================= 主程序 =================

if __name__ == "__main__":
    # 1. 加载图片
    if os.path.exists(IMAGE_PATH):
        img = cv2.imread(IMAGE_PATH)
        print(f"Loaded image from: {IMAGE_PATH}")
    else:
        print(f"Image not found, creating dummy black image.")
        img = np.zeros((1080, 1920, 3), dtype=np.uint8)

    # 2. 计算投影
    corners_3d = get_3d_box_corners(BBOX_3D)
    corners_2d = project_to_image(corners_3d, INTRINSIC, EXTRINSIC)

    # 3. 计算 3D 投影的外接矩形 (AABB)
    x_min_calc = np.min(corners_2d[:, 0])
    y_min_calc = np.min(corners_2d[:, 1])
    x_max_calc = np.max(corners_2d[:, 0])
    y_max_calc = np.max(corners_2d[:, 1])
    
    # 对图像边界进行截断 (Clip)
    h, w = img.shape[:2]
    x_min_clip = max(0, int(x_min_calc))
    y_min_clip = max(0, int(y_min_calc))
    x_max_clip = min(w, int(x_max_calc))
    y_max_clip = min(h, int(y_max_calc))
    
    print("\n" + "="*40)
    print("坐标信息")
    print("="*40)
    print(f"计算出的外接矩形 (Raw):     [{x_min_calc:.2f}, {y_min_calc:.2f}, {x_max_calc:.2f}, {y_max_calc:.2f}]")
    print(f"计算出的外接矩形 (Clipped): [{x_min_clip}, {y_min_clip}, {x_max_clip}, {y_max_clip}]")
    print(f"标注的 2D Box (GT):         {GT_BBOX_2D}")

    # 4. 可视化绘制
    vis_img = img.copy()

    # (A) 绘制 3D 投影线框 - 绿色
    vis_img = draw_projected_box_3d(vis_img, corners_2d, color=(0, 255, 0), thickness=2)

    # (B) 绘制计算出的 2D 外接矩形 - 蓝色 (虚线效果可以通过 opencv 其他方式实现，这里用实线)
    cv2.rectangle(vis_img, (x_min_clip, y_min_clip), (x_max_clip, y_max_clip), (255, 0, 0), 2)
    # 添加标签
    cv2.putText(vis_img, "Calculated AABB", (x_min_clip, y_min_clip - 5), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)

    # (C) 绘制提供的标注 2D Box - 红色
    gt_x1, gt_y1, gt_x2, gt_y2 = GT_BBOX_2D
    cv2.rectangle(vis_img, (gt_x1, gt_y1), (gt_x2, gt_y2), (0, 0, 255), 2)
    # 添加标签
    cv2.putText(vis_img, "GT BBox", (gt_x1, gt_y1 - 5), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

    # 5. 保存
    cv2.imwrite(SAVE_PATH, vis_img)
    print("\n" + "="*40)
    print(f"可视化结果已保存至: {os.path.abspath(SAVE_PATH)}")
    print("图例说明:")
    print("  - 绿色线框: 3D Box 投影")
    print("  - 蓝色矩形: 3D Box 投影的外接矩形")
    print("  - 红色矩形: 输入的 2D 标注 (GT)")
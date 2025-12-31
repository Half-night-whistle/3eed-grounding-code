import copy
import pickle
import numpy as np
from pathlib import Path
import glob
import os
import torch

from ..dataset import DatasetTemplate


class PI3DET_Dataset(DatasetTemplate):
    def __init__(self, dataset_cfg, class_names, training=True, root_path=None, logger=None):
        super().__init__(
            dataset_cfg=dataset_cfg, class_names=class_names, training=training, root_path=root_path, logger=logger
        )
        self.split = self.dataset_cfg.DATA_SPLIT[self.mode]

        # ==========================================
        # [调试设置]
        # ==========================================
        self.DEBUG = True  # 总开关
        self.DEBUG_COUNT = 0  # 计数器
        self.DEBUG_LIMIT = 5  # 限制打印次数

        self.dataset_cfg.FILTER_EMPTY_BOXES_FOR_TRAIN = False

        self.data_infos = []
        self.include_pi3det_data(self.mode)

    def include_pi3det_data(self, mode):
        if self.logger is not None:
            self.logger.info('Loading Pi3Det dataset infos...')

        raw_infos = []
        for info_path in self.dataset_cfg.INFO_PATH[mode]:
            info_path = Path(self.root_path) / info_path
            if not info_path.exists():
                if self.logger: self.logger.warning(f"[Warning] Info file missing: {info_path}")
                continue
            with open(info_path, 'rb') as f:
                infos = pickle.load(f)
                raw_infos.extend(infos)

        # ==============================================================================
        # 目标数据集
        # ==============================================================================
        target_dataset = 'drone'  

        split_dir = Path(self.root_path) / 'splits'
        split_file = split_dir / f'{target_dataset}_{self.split}.txt'

        if split_file.exists():
            if self.logger:
                self.logger.info(f'[Filter] Loading split from: {split_file}')

            with open(split_file, 'r') as f:
                allowed_seqs = {line.strip() for line in f if line.strip()}

            filtered_infos = []
            for info in raw_infos:
                path_parts = info['point_clout_path'].split('/')
                is_valid = any(part in allowed_seqs for part in path_parts)
                if is_valid:
                    filtered_infos.append(info)

            if self.logger:
                self.logger.info(f'[Filter] Kept {len(filtered_infos)} / {len(raw_infos)} frames for {target_dataset}')

            raw_infos = filtered_infos
        else:
            if self.logger:
                self.logger.warning(f'[Filter] Split file not found: {split_file}. Using ALL data.')
        # ==============================================================================

        # feature_root = Path(self.root_path) / 'qwen3_ctx_features_clean' 
        valid_infos = []

        total_checked = 0
        total_kept = 0
        
        if self.logger is not None:
            self.logger.info(f'Exploding samples (Pure 3D Mode - No 2D Features)...')

        for info in raw_infos:
            frame_id = info['frame_id']
            ground_objs = info['annos'].get('ground_info', [])

            if len(ground_objs) == 0:
                continue

            for obj in ground_objs:
                idx = obj['array_idx']
             
                # feature_name = f"{frame_id}_{idx}.npz"
                # feature_path = feature_root / feature_name
                feature_path = None  # 明确设置为 None，表示不使用 2D 特征

                total_checked += 1
                new_info = copy.deepcopy(info)
                new_info['prompt_specific'] = {
                    'target_idx': idx,
                    'caption': obj['caption'],
                    'target_gt_box': obj['bbox_3d_aligned'],
                    'class_name': obj['class'],
                    'feature_path': feature_path  # 传入 None
                }
                valid_infos.append(new_info)
                total_kept += 1

        self.data_infos.extend(valid_infos)

        if self.logger is not None:
            self.logger.info(f'------------------------------------------------')
            self.logger.info(f'Data Loading Summary:')
            self.logger.info(f'  Target Dataset:          {target_dataset}')
            self.logger.info(f'  Total Prompt Candidates: {total_checked}')
            self.logger.info(f'  Total Valid Samples:     {total_kept}')
            self.logger.info(f'  Mode:                    Pure 3D (2D Features Disabled)')
            self.logger.info(f'------------------------------------------------')

    def get_lidar(self, info):
        lidar_path = Path(self.root_path) / info['point_clout_path']

        # 1. 严谨的数据读取
        if str(lidar_path).endswith('.npy'):
            points = np.load(lidar_path)
        else:
            # Quad/Drone .bin 文件为 4维 (x, y, z, i)
            points = np.fromfile(str(lidar_path), dtype=np.float32)
            points = points.reshape(-1, 4)

        # 2. 严谨的维度适配 (Target: 5 dims)
        # 模型 (Waymo Config) 期望: [x, y, z, intensity, elongation]
        # 当前 Quad 数据: [x, y, z, intensity]

        current_dim = points.shape[1]
        target_dim = 5  # Waymo 标准

        if current_dim < target_dim:
            # 计算需要补多少列
            pad_width = target_dim - current_dim
            # 构造全 0 的 padding
            padding = np.zeros((points.shape[0], pad_width), dtype=points.dtype)
            points = np.concatenate([points, padding], axis=1)

        elif current_dim > target_dim:
            # 如果数据维度过多，截取前 5 维
            points = points[:, :target_dim]

        return points.astype(np.float32)

    def __getitem__(self, index):
        info = copy.deepcopy(self.data_infos[index])
        prompt_info = info['prompt_specific']
        # 1. 加载点云
        try:
            points = self.get_lidar(info)
        except Exception as e:
            print(f"[Error] Lidar missing for index {index}, ID: {info['frame_id']}")
            raise e

        input_dict = {
            'points': points,
            'frame_id': info['frame_id'],
        }

        # 2. 设置 GT
        gt_boxes = np.array([prompt_info['target_gt_box']], dtype=np.float32)
        if gt_boxes.ndim == 1:
            gt_boxes = gt_boxes.reshape(1, -1)
        gt_names = np.array([prompt_info['class_name']], dtype=str)
        input_dict['gt_boxes'] = gt_boxes
        input_dict['gt_names'] = gt_names
        # 3. 加载特征 & 标定 (容错加载)
        self.load_multimodal_features(input_dict, prompt_info['feature_path'], info)
        data_dict = self.prepare_data(data_dict=input_dict)
        return data_dict

    @staticmethod
    def generate_prediction_dicts(batch_dict, pred_dicts, class_names, output_path=None):
        def get_template_prediction(num_samples):
            ret_dict = {
                'name': np.zeros(num_samples),
                'score': np.zeros(num_samples),
                'boxes_lidar': np.zeros([num_samples, 7])
            }
            return ret_dict

        def generate_single_sample_dict(box_dict):
            pred_scores = box_dict['pred_scores'].cpu().numpy()
            pred_boxes = box_dict['pred_boxes'].cpu().numpy()
            pred_labels = box_dict['pred_labels'].cpu().numpy()
            pred_dict = get_template_prediction(pred_scores.shape[0])
            if pred_scores.shape[0] == 0:
                return pred_dict

            if class_names is not None and len(class_names) > 0:
                pred_dict['name'] = np.array(class_names)[pred_labels - 1]
            pred_dict['score'] = pred_scores
            pred_dict['boxes_lidar'] = pred_boxes
            return pred_dict

        annos = []
        for index, box_dict in enumerate(pred_dicts):
            frame_id = batch_dict['frame_id'][index]
            single_pred_dict = generate_single_sample_dict(box_dict)
            single_pred_dict['frame_id'] = frame_id
            annos.append(single_pred_dict)

        return annos

    def load_multimodal_features(self, input_dict, npz_path, info):
        MAX_TOKENS = 2500

        # 默认全 0，这正是纯 3D 训练所需要的
        ctx_features = np.zeros((MAX_TOKENS, 4096), dtype=np.float32)
        grid_thw = np.array([1, 50, 50], dtype=np.int32)
        image_shape = np.array([1280, 1920], dtype=np.int32)

        # 1. 加载特征 (仅当路径有效时)
        if npz_path is not None and os.path.exists(npz_path):
            try:
                with np.load(npz_path) as data:
                    if 'ctx_features' in data:
                        raw = data['ctx_features']
                        if raw.shape[0] < MAX_TOKENS:
                            pad_len = MAX_TOKENS - raw.shape[0]
                            ctx_features = np.pad(raw, ((0, pad_len), (0, 0)), mode='constant')
                        else:
                            ctx_features = raw[:MAX_TOKENS]
                    if 'grid_thw' in data:
                        grid_thw = data['grid_thw'].astype(np.int32)
                    if 'image_shape' in data:
                        image_shape = data['image_shape'].astype(np.int32)
            except Exception as e:
                pass  # 忽略加载错误
        # else: 如果为 None 或文件不存在，保持 ctx_features 全零

        # 2. 加载标定
        calib = info.get('calib', {})
        trans_cam_to_img = calib.get('I', np.eye(3)).astype(np.float32)
        trans_lidar_to_cam = calib.get('E', np.eye(4)).astype(np.float32)

        input_dict['ctx_features'] = ctx_features
        input_dict['grid_thw'] = grid_thw
        input_dict['image_shape'] = image_shape
        input_dict['trans_cam_to_img'] = trans_cam_to_img
        input_dict['trans_lidar_to_cam'] = trans_lidar_to_cam

    def evaluation(self, det_annos, class_names, **kwargs):
        from pcdet.ops.iou3d_nms import iou3d_nms_utils

        def calculate_metrics(det_annos, infos):
            cnt_25 = 0
            cnt_50 = 0
            total_iou = 0.0
            total = 0

            for i in range(len(det_annos)):
                info = infos[i]
                prompt_info = info['prompt_specific']

                gt_box = torch.tensor(prompt_info['target_gt_box'], dtype=torch.float32).cuda().reshape(1, 7)
                total += 1

                det = det_annos[i]
                pred_boxes = det['boxes_lidar']
                pred_scores = det['score']

                if len(pred_boxes) == 0:
                    continue

                sort_idx = np.argsort(pred_scores)[::-1]
                top1_box = pred_boxes[sort_idx[0]]
                top1_box_tensor = torch.from_numpy(top1_box).cuda().float().reshape(1, 7)

                iou = iou3d_nms_utils.boxes_iou3d_gpu(top1_box_tensor, gt_box)[0, 0].item()

                if iou >= 0.25: cnt_25 += 1
                if iou >= 0.50: cnt_50 += 1
                total_iou += iou

            if total == 0: return 0.0, 0.0, 0.0
            return (cnt_25 / total) * 100, (cnt_50 / total) * 100, (total_iou / total) * 100

        acc_25, acc_50, m_iou = calculate_metrics(det_annos, self.data_infos)

        result_str = f"---------------- 3EED Grounding Evaluation ----------------\n"
        result_str += f"Total Prompt Samples: {len(det_annos)}\n"
        result_str += f"Acc@0.25: {acc_25:.2f}%\n"
        result_str += f"Acc@0.50: {acc_50:.2f}%\n"
        result_str += f"mIoU:     {m_iou:.2f}%\n"
        result_str += f"----------------------------------------------------------"

        return result_str, {'Acc@0.25': acc_25, 'Acc@0.50': acc_50, 'mIoU': m_iou}

    def __len__(self):
        return len(self.data_infos)




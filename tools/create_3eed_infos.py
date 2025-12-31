#create_3eed_infos.py
import pickle
import json
import os
import numpy as np
from pathlib import Path
from tqdm import tqdm

def get_calib(meta):
    """
    从 meta_info.json 提取标定信息
    返回:
        I: Intrinsic (3x3)
        E: Extrinsic (4x4, Lidar <-> Camera)
    """
    calib = {}
    calib['I'] = np.array(meta.get('image_intrinsic', np.eye(3)), dtype=np.float32)
    calib['E'] = np.array(meta.get('image_extrinsic', np.eye(4)), dtype=np.float32)
    return calib

def scan_dataset_directories(root_path, dataset_names):
    """
    扫描文件夹建立索引，返回 { (dataset, seq_name): info_dict } 的映射表
    """
    data_map = {}
    print(f"[Auto-Scan] Scanning directories in {root_path}...")
    
    for d_name in dataset_names:
        dataset_dir = root_path / d_name
        if not dataset_dir.exists():
            print(f"  [Warning] Directory not found: {dataset_dir}")
            continue
            
        # 扫描该数据集下的所有序列文件夹
        seqs = sorted([d.name for d in dataset_dir.iterdir() if d.is_dir()])
        print(f"  Found {len(seqs)} sequences physically in '{d_name}'")
        
        for seq in seqs:
            seq_path = dataset_dir / seq
            # 简单检查是否有内容
            if len(list(seq_path.glob('*'))) > 0:
                # 建立索引键: (数据集名, 序列名)
                data_map[(d_name, seq)] = {
                    'dataset': d_name,
                    'sequence': seq,
                    'seq_path': seq_path
                }
    
    return data_map

def load_split_file(txt_path):
    """读取 split txt 文件，返回序列名集合"""
    if not txt_path.exists():
        print(f"  [Error] Split file missing: {txt_path}")
        return set()
    with open(txt_path, 'r') as f:
        # 过滤空行和换行符
        return {line.strip() for line in f if line.strip()}

def process_3eed_dataset(root_path, split_root, output_dir, dataset_names=['drone', 'quad', 'waymo']):
    root_path = Path(root_path)
    split_root = Path(split_root)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 1. 扫描物理文件夹，建立索引
    # data_map: {(dataset, seq_name): item_dict}
    data_map = scan_dataset_directories(root_path, dataset_names)
    
    if len(data_map) == 0:
        print("[Error] No data found! Please check your ROOT_DIR.")
        return

    # 2. 根据 Split 文件分配数据
    train_seqs = []
    val_seqs = []
    
    print(f"\n[Split Strategy] Loading splits from {split_root}...")
    
    for d_name in dataset_names:
        # 读取 Train Split
        train_txt = split_root / f"{d_name}_train.txt"
        train_names = load_split_file(train_txt)
        
        # 读取 Val Split
        val_txt = split_root / f"{d_name}_val.txt"
        val_names = load_split_file(val_txt)
        
        print(f"  Dataset '{d_name}': Train={len(train_names)} seqs, Val={len(val_names)} seqs needed.")
        
        # 分配 Train
        missing_train = 0
        for seq in train_names:
            key = (d_name, seq)
            if key in data_map:
                train_seqs.append(data_map[key])
            else:
                missing_train += 1
        
        # 分配 Val
        missing_val = 0
        for seq in val_names:
            key = (d_name, seq)
            if key in data_map:
                val_seqs.append(data_map[key])
            else:
                missing_val += 1
                
        if missing_train > 0 or missing_val > 0:
            print(f"    [Warning] Missing {missing_train} train seqs and {missing_val} val seqs in disk!")

    print(f"\n[Final Split] Total collected: Train: {len(train_seqs)} | Val: {len(val_seqs)}")

    # 3. 定义生成函数 (核心逻辑与之前一致)
    def generate_infos(sequences, save_path):
        infos = []
        class_map = {
            'car': 'Car', 'vehicle': 'Car', 
            'pedestrian': 'Pedestrian',
            'cyclist': 'Cyclist', 'biker': 'Cyclist',
            'truck': 'Truck', 'bus': 'Bus',
            'othervehicle': 'OtherVehicle', 'other vehicle': 'OtherVehicle', 'other_vehicle': 'OtherVehicle'
        }

        print(f"Generating infos for {save_path.name}...")
        
        for item in tqdm(sequences):
            seq_path = item['seq_path']
            frames = sorted([f.name for f in seq_path.iterdir() if f.is_dir()])
            
            for frame in frames:
                frame_path = seq_path / frame
                meta_file = frame_path / 'meta_info.json'
                
                if item['dataset'] == 'waymo':
                    lidar_file = frame_path / 'lidar.npy'
                else:
                    lidar_file = frame_path / 'lidar.bin'
                
                image_file = frame_path / 'image.jpg'
                
                if not meta_file.exists() or not lidar_file.exists():
                    continue

                try:
                    with open(meta_file, 'r') as f:
                        meta = json.load(f)
                except Exception as e:
                    continue

                info = {}
                info['point_clout_path'] = str(lidar_file.relative_to(root_path))
                info['image_path'] = str(image_file.relative_to(root_path)) if image_file.exists() else ""
                info['meta_path'] = str(meta_file.relative_to(root_path))
                
                # 构造 frame_id: dataset_seq_frame (必须与 feature 文件名一致)
                info['frame_id'] = f"{item['dataset']}_{item['sequence']}_{frame}"
                info['platform'] = item['dataset']
                
                # 标定信息
                info['calib'] = get_calib(meta)
                
                gt_boxes = []
                gt_names = []
                valid_ground_info = [] 
                
                if 'ground_info' in meta:
                    for idx, obj in enumerate(meta['ground_info']):
                        raw_cls = obj.get('class', obj.get('type', 'Unknown'))
                        cls_name = raw_cls.lower().replace(' ', '')
                        
                        if cls_name in class_map:
                            mapped_cls = class_map[cls_name]
                            box = np.array(obj['bbox_3d'], dtype=np.float32)
                            
                            # Drone Z轴对齐
                            if item['dataset'] == 'drone':
                                box[2] += 1.8 
                            
                            if box.shape[0] > 7: box = box[:7]
                                
                            gt_boxes.append(box)
                            gt_names.append(mapped_cls)
                            
                            # 保存 Prompt 详细信息
                            prompt_data = obj.copy()
                            prompt_data['bbox_3d_aligned'] = box
                            prompt_data['array_idx'] = idx 
                            prompt_data['class'] = mapped_cls
                            valid_ground_info.append(prompt_data)
                
                if len(gt_boxes) > 0:
                    gt_boxes = np.stack(gt_boxes, axis=0)
                    gt_names = np.array(gt_names)
                else:
                    gt_boxes = np.zeros((0, 7), dtype=np.float32)
                    gt_names = np.zeros((0,), dtype=str)

                info['annos'] = {
                    'gt_boxes_lidar': gt_boxes,
                    'gt_names': gt_names,
                    'ground_info': valid_ground_info 
                }
                infos.append(info)

        print(f"  -> Saved {len(infos)} frames to {save_path}")
        with open(save_path, 'wb') as f:
            pickle.dump(infos, f)

    # 4. 执行生成
    generate_infos(train_seqs, output_dir / 'pi3det_infos_train.pkl')
    generate_infos(val_seqs, output_dir / 'pi3det_infos_val.pkl')

if __name__ == '__main__':
    # 配置你的路径
    ROOT_DIR = Path(r'/data1/fxy/track5/3eed_dataset') 
    
    # 请确保 splits 文件夹就在 ROOT_DIR 下，或者指向正确的路径
    # 结构应为: /data1/.../3eed_dataset/splits/{dataset}_{train/val}.txt
    SPLIT_DIR = ROOT_DIR / 'splits' 
    
    process_3eed_dataset(ROOT_DIR, SPLIT_DIR, ROOT_DIR)
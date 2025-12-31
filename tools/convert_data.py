import numpy as np
import glob
import os
from pathlib import Path
from tqdm import tqdm

# ================= 配置 =================
# 原始有毒数据的路径
SRC_DIR = Path("/data1/fxy/track5/3eed_dataset/qwen3_ctx_features_3")
# 新的干净数据的路径
DST_DIR = Path("/data1/fxy/track5/3eed_dataset/qwen3_ctx_features_clean3")
# =======================================

def main():
    if not SRC_DIR.exists():
        print(f"源路径不存在: {SRC_DIR}")
        return

    DST_DIR.mkdir(parents=True, exist_ok=True)
    
    files = list(SRC_DIR.glob("*.npy"))
    print(f"找到 {len(files)} 个文件，开始清洗转换...")
    
    success_count = 0
    fail_count = 0
    
    for f in tqdm(files):
        try:
            # 1. 加载旧数据 (必须在 Numpy 2.x 环境下运行)
            data = np.load(f, allow_pickle=True).item()
            
            # 2. 提取数据
            ctx_features = data['ctx_features']
            val_I = data.get('val_I', np.eye(3))
            val_E = data.get('val_E', np.eye(4))
            
            # 3. 保存为 .npz (无 Pickle 依赖，所有 Numpy 版本通用)
            save_path = DST_DIR / f"{f.stem}.npz"
            np.savez(save_path, 
                     ctx_features=ctx_features, 
                     val_I=val_I, 
                     val_E=val_E)
            
            success_count += 1
        except Exception as e:
            print(f"转换失败 {f.name}: {e}")
            fail_count += 1

    print("="*30)
    print(f"处理完成！")
    print(f"成功: {success_count}")
    print(f"失败: {fail_count}")
    print(f"新数据位于: {DST_DIR}")
    print("="*30)

if __name__ == "__main__":
    main()
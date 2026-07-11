import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

from ultralytics import YOLO
from datetime import datetime
import random
import shutil

print("=" * 60)
print("  Step 2 (FAST): 快速YOLO混合训练")
print("  策略: 30K子集 + imgsz=160 + batch=64 + epochs=10")
print("=" * 60)

DATA_YAML = r"D:\车牌识别系统\datasets\yolo_mixed_ccpd\dataset.yaml"
OUTPUT_DIR = r"D:\车牌识别系统\models\yolo_mixed_detector_fast"
PRETRAIN_WEIGHTS = r"D:\车牌识别系统\models\ccpd2019_detector\weights\best.pt"

# 创建30K子集（从260K中随机采样）
SUBSET_DIR = r"D:\车牌识别系统\datasets\yolo_mixed_ccpd_subset"
SUBSET_SIZE = 30000

print(f"\n[1/3] 创建 {SUBSET_SIZE} 张图片的子集...")
for split in ['train', 'val']:
    src_img = os.path.join(r"D:\车牌识别系统\datasets\yolo_mixed_ccpd", "images", split)
    src_lbl = os.path.join(r"D:\车牌识别系统\datasets\yolo_mixed_ccpd", "labels", split)
    dst_img = os.path.join(SUBSET_DIR, "images", split)
    dst_lbl = os.path.join(SUBSET_DIR, "labels", split)
    os.makedirs(dst_img, exist_ok=True)
    os.makedirs(dst_lbl, exist_ok=True)
    
    files = [f for f in os.listdir(src_img) if f.endswith('.jpg')]
    if split == 'train':
        selected = random.sample(files, min(SUBSET_SIZE, len(files)))
    else:
        selected = files  # val全保留
    
    for fname in selected:
        shutil.copy2(os.path.join(src_img, fname), os.path.join(dst_img, fname))
        lbl = fname.rsplit('.', 1)[0] + '.txt'
        src_lbl_path = os.path.join(src_lbl, lbl)
        if os.path.exists(src_lbl_path):
            shutil.copy2(src_lbl_path, os.path.join(dst_lbl, lbl))
    
    print(f"  {split}: {len(selected)} 张")

# 创建subset的dataset.yaml (用绝对路径避免中文编码问题)
subset_yaml = os.path.join(SUBSET_DIR, "dataset.yaml")
with open(subset_yaml, 'w', encoding='utf-8') as f:
    f.write(f"path: {SUBSET_DIR}\n")
    f.write(f"train: {os.path.join(SUBSET_DIR, 'images', 'train')}\n")
    f.write(f"val: {os.path.join(SUBSET_DIR, 'images', 'val')}\n")
    f.write(f"test: {os.path.join(SUBSET_DIR, 'images', 'test')}\n")
    f.write("nc: 1\nnames: ['license_plate']\n")
print(f"  dataset.yaml: {subset_yaml}")

print(f"\n[2/3] 加载预训练权重...")
model = YOLO(PRETRAIN_WEIGHTS)

print(f"\n[3/3] 开始快速训练!")
print(f"  数据: {SUBSET_DIR}")
print(f"  图像: 160x160 (原320的一半)")
print(f"  Batch: 64")
print(f"  Epochs: 10")
print(f"  预计: ~2-3小时")

results = model.train(
    data=os.path.join(SUBSET_DIR, "dataset.yaml"),
    epochs=10,
    imgsz=160,
    batch=64,
    device='cpu',
    project=OUTPUT_DIR,
    name='train',
    exist_ok=True,
    verbose=True,
    patience=3,
    workers=16,
    cache=True,
    augment=False,
    mosaic=0.5,
    mixup=0.0,
    copy_paste=0.0,
)

print(f"\n[完成] 模型保存在: {OUTPUT_DIR}/train/weights/best.pt")
metrics = model.val(data=os.path.join(SUBSET_DIR, "dataset.yaml"))
print(f"mAP50: {metrics.box.map50:.4f}")

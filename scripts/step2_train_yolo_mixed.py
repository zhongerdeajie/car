import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

from ultralytics import YOLO
from datetime import datetime

print("=" * 60)
print("  Step 2: 混合数据训练YOLO检测模型")
print("  CCPD2019(蓝黄) + CCPD2020(绿牌)")
print("=" * 60)

DATA_YAML = r"D:\车牌识别系统\datasets\yolo_mixed_ccpd\dataset.yaml"
OUTPUT_DIR = r"D:\车牌识别系统\models\yolo_mixed_detector"
PRETRAIN_WEIGHTS = r"D:\车牌识别系统\models\ccpd2019_detector\weights\best.pt"

print(f"\n[配置]")
print(f"  数据: {DATA_YAML}")
print(f"  输出: {OUTPUT_DIR}")
print(f"  预训练: {PRETRAIN_WEIGHTS}")
print(f"  模型: yolov8n.pt (nano, 轻量快速)")
print(f"  图像尺寸: 320")
print(f"  训练轮数: 15 epochs")
print(f"  Batch: 32")

model = YOLO(PRETRAIN_WEIGHTS)
print(f"[OK] 加载预训练权重 (mAP50=99.44%)")

print(f"\n[开始训练] {datetime.now().strftime('%H:%M:%S')}")
results = model.train(
    data=DATA_YAML,
    epochs=15,
    imgsz=320,
    batch=32,
    device='cpu',
    project=OUTPUT_DIR,
    name='train',
    exist_ok=True,
    verbose=True,
    patience=5,
    save_period=3,
)

print(f"\n[完成] {datetime.now().strftime('%H:%M:%S')}")
print(f"  结果保存在: {OUTPUT_DIR}/train/weights/best.pt")

metrics = model.val(data=DATA_YAML)
print(f"\n[验证结果]")
print(f"  mAP50: {metrics.box.map50:.4f}")
print(f"  mAP50-95: {metrics.box.map:.4f}")

print("\n" + "=" * 60)
print("  YOLO混合训练完成!")
print("=" * 60)

import sys
sys.path.insert(0, r'D:\车牌识别系统\fast-plate-ocr')

import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

from fast_plate_ocr.train.model.model_builders import build_model
from fast_plate_ocr.train.model.config import PlateConfig
from fast_plate_ocr.train.model.model_schema import load_model_config_from_yaml
from fast_plate_ocr.train.data.dataset import PlateRecognitionPyDataset
import yaml
import tensorflow as tf
from datetime import datetime

print("=" * 60)
print("  Step 4: CCT混合训练")
print("  CCPD2019(蓝黄72K) + CCPD2020绿牌(9.7K) = 81K")
print("=" * 60)

# 配置
MODEL_CONFIG = r'D:\车牌识别系统\datasets\processed\trained_models\2026-05-29_00-57-25\model_config.yaml'
PLATE_CONFIG = r'D:\车牌识别系统\fast-plate-ocr\config\chinese_plate_config.yaml'
TRAIN_CSV = r'D:\车牌识别系统\datasets\processed\mixed_ccpd\train_annotations.csv'
VAL_CSV = r'D:\车牌识别系统\datasets\processed\mixed_ccpd\val_annotations.csv'
OUTPUT_DIR = r'D:\车牌识别系统\datasets\processed\cct_mixed_training'

os.makedirs(OUTPUT_DIR, exist_ok=True)

print(f"\n[1/5] 加载配置...")
model_config = load_model_config_from_yaml(MODEL_CONFIG)
with open(PLATE_CONFIG, 'r', encoding='utf-8') as f:
    plate_config = yaml.safe_load(f)
plate_cfg = PlateConfig(**plate_config)

print(f"  模型: {model_config.model}")
print(f"  输入: ({plate_cfg.img_height}, {plate_cfg.img_width}, {plate_cfg.num_channels})")
print(f"  字符集: {len(plate_cfg.alphabet)}个字符")

print(f"\n[2/5] 构建模型...")
model = build_model(model_config, plate_cfg)

print(f"\n[3/5] 准备数据...")
train_dataset = PlateRecognitionPyDataset(
    annotations_file=TRAIN_CSV,
    plate_config=plate_cfg,
    batch_size=64,
    shuffle=True,
)
val_dataset = PlateRecognitionPyDataset(
    annotations_file=VAL_CSV,
    plate_config=plate_cfg,
    batch_size=64,
    shuffle=False,
)
print(f"  训练: {len(train_dataset.annotations)} 条")
print(f"  验证: {len(val_dataset.annotations)} 条")

print(f"\n[4/5] 编译模型...")
from keras.optimizers import AdamW
optimizer = AdamW(learning_rate=1e-4, weight_decay=0.01, clipnorm=1.0)
model.compile(
    optimizer=optimizer,
    loss={'plate': 'categorical_crossentropy'},
    metrics={'plate': ['accuracy']},
)

print(f"\n[5/5] 开始训练!")
print(f"  Epochs: 15")
print(f"  Batch: 64")
print(f"  预计: 4-6小时 (CPU)")
print(f"  输出: {OUTPUT_DIR}")
print("=" * 60)

callbacks = [
    tf.keras.callbacks.ModelCheckpoint(
        filepath=os.path.join(OUTPUT_DIR, 'best.keras'),
        monitor='val_plate_accuracy',
        mode='max',
        save_best_only=True,
        verbose=1,
    ),
    tf.keras.callbacks.EarlyStopping(
        monitor='val_plate_accuracy',
        patience=5,
        mode='max',
        restore_best_weights=True,
        verbose=1,
    ),
    tf.keras.callbacks.CSVLogger(
        os.path.join(OUTPUT_DIR, 'training_log.csv'),
        append=True,
    ),
]

history = model.fit(
    train_dataset,
    validation_data=val_dataset,
    epochs=15,
    callbacks=callbacks,
    verbose=1,
)

print(f"\n{'='*60}")
print("  训练完成!")
results = model.evaluate(val_dataset, verbose=0)
print(f"  val_loss: {results[0]:.4f}")
print(f"  val_accuracy: {results[1]:.4f}")
print(f"  模型保存: {OUTPUT_DIR}/best.keras")
print(f"{'='*60}")

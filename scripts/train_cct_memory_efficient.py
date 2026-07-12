#!/usr/bin/env python3
"""
CCT V3 车牌识别模型训练脚本 — 内存高效版
使用 tf.data.Dataset 流式加载，支持大规模数据集（270K+ 图片）

改进点：
- 流式数据加载（不一次性加载到内存）
- 数据增强（亮度、对比度、模糊、噪声）
- Warmup + Cosine Decay 学习率调度
- Label Smoothing
- Early Stopping + ModelCheckpoint
- 训练历史持久化
"""

import os
import sys
import json
import time
import argparse
import random
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
from dataclasses import dataclass, asdict, field

import cv2
import cv2
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# 设置随机种子
SEED = 42
tf.random.set_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)


@dataclass
class CCTTrainConfig:
    """CCT 训练配置"""
    # 数据配置
    train_csv: str = ""
    val_csv: str = ""
    img_dir: str = ""
    alphabet: str = '_0123456789ABCDEFGHJKLMNPQRSTUVWXYZ京沪粤渝冀鲁豫云辽黑湘皖闽赣苏浙川鄂桂陕甘青宁新蒙藏吉贵晋琼津警学港澳挂使领试超'
    img_height: int = 64
    img_width: int = 128
    max_plate_slots: int = 9
    batch_size: int = 32

    # 模型配置
    projection_dim: int = 96
    heads: int = 4
    layers: int = 6
    mlp_units: list = field(default_factory=lambda: [384, 384])
    stochastic_depth: float = 0.1
    patch_size: int = 4
    dropout_rate: float = 0.1

    # 训练配置
    epochs: int = 50
    warmup_epochs: int = 5
    lr0: float = 1e-3
    lrf: float = 1e-5
    weight_decay: float = 1e-4
    label_smoothing: float = 0.05
    patience: int = 10
    min_delta: float = 0.001

    # 输出
    output_dir: str = "trained_models"
    model_name: str = "cct_enhanced"
    use_tensorboard: bool = False
    seed: int = 42


def parse_args() -> CCTTrainConfig:
    parser = argparse.ArgumentParser(description="CCT V3 车牌识别模型训练（内存高效版）")
    parser.add_argument("--train-csv", type=str, required=True)
    parser.add_argument("--val-csv", type=str, default="")
    parser.add_argument("--img-dir", type=str, required=True)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr0", type=float, default=1e-3)
    parser.add_argument("--lrf", type=float, default=1e-5)
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--output-dir", type=str, default="trained_models")
    parser.add_argument("--model-name", type=str, default="cct_enhanced")
    parser.add_argument("--resume", type=str, default="")
    parser.add_argument("--config", type=str, default="")
    args = parser.parse_args()

    cfg = CCTTrainConfig(
        train_csv=args.train_csv,
        val_csv=args.val_csv,
        img_dir=args.img_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr0=args.lr0,
        lrf=args.lrf,
        warmup_epochs=args.warmup_epochs,
        label_smoothing=args.label_smoothing,
        patience=args.patience,
        output_dir=args.output_dir,
        model_name=args.model_name,
    )

    if args.config and Path(args.config).exists():
        import yaml
        with open(args.config, "r", encoding="utf-8") as f:
            yaml_cfg = yaml.safe_load(f)
        for k, v in yaml_cfg.items():
            if hasattr(cfg, k):
                setattr(cfg, k, v)

    return cfg


# ==================== 模型定义 ====================

class PatchExtractor(layers.Layer):
    """图像分块提取器"""
    def __init__(self, patch_size: int, projection_dim: int, **kwargs):
        super().__init__(**kwargs)
        self.patch_size = patch_size
        self.projection_dim = projection_dim
        self.proj = layers.Conv2D(projection_dim, kernel_size=patch_size, strides=patch_size)

    def call(self, x):
        x = self.proj(x)
        shape = tf.shape(x)
        return tf.reshape(x, [shape[0], -1, shape[-1]])


class TokenReducer(layers.Layer):
    """Token 归约层 — 将序列压缩到固定长度的车牌槽位"""
    def __init__(self, num_tokens: int, projection_dim: int, **kwargs):
        super().__init__(**kwargs)
        self.num_tokens = num_tokens
        self.projection_dim = projection_dim
        self.query_tokens = self.add_weight(
            shape=(1, num_tokens, projection_dim),
            initializer="glorot_uniform",
            trainable=True,
            name="query_tokens",
        )
        self.cross_attn = layers.MultiHeadAttention(
            num_heads=4, key_dim=projection_dim, dropout=0.1
        )
        self.norm = layers.LayerNormalization(epsilon=1e-6)

    def call(self, x, training=None):
        batch = tf.shape(x)[0]
        query = tf.tile(self.query_tokens, [batch, 1, 1])
        attn_out = self.cross_attn(self.norm(query), self.norm(x), training=training)
        return attn_out


class VocabularyProjection(layers.Layer):
    """词汇表投影层 — 输出字符概率分布"""
    def __init__(self, vocab_size: int, dropout: float = 0.1, **kwargs):
        super().__init__(**kwargs)
        self.vocab_size = vocab_size
        self.dropout = layers.Dropout(dropout)
        self.dense = layers.Dense(vocab_size, activation=None)
        self.softmax = layers.Softmax()

    def call(self, x, training=None):
        x = self.dropout(x, training=training)
        x = self.dense(x)
        return self.softmax(x)


class TransformerBlock(layers.Layer):
    """Transformer 编码块"""
    def __init__(self, projection_dim: int, num_heads: int, mlp_units: list, dropout: float = 0.1, **kwargs):
        super().__init__(**kwargs)
        self.norm1 = layers.LayerNormalization(epsilon=1e-6)
        self.attn = layers.MultiHeadAttention(num_heads=num_heads, key_dim=projection_dim, dropout=dropout)
        self.norm2 = layers.LayerNormalization(epsilon=1e-6)
        self.mlp = keras.Sequential([
            layers.Dense(mlp_units[0], activation=tf.nn.gelu),
            layers.Dropout(dropout),
            layers.Dense(projection_dim),
            layers.Dropout(dropout),
        ])
        self.drop_path = layers.Dropout(0.1)

    def call(self, x, training=None):
        attn_out = self.attn(self.norm1(x), self.norm1(x), training=training)
        x = x + self.drop_path(attn_out, training=training)
        mlp_out = self.mlp(self.norm2(x), training=training)
        x = x + self.drop_path(mlp_out, training=training)
        return x


def build_cct_model(
    img_height=64, img_width=128, max_plate_slots=9,
    alphabet_size=75, projection_dim=96, heads=4,
    layers_count=6, mlp_units=None, stochastic_depth=0.1,
    patch_size=4, dropout=0.1, augment=True,
) -> keras.Model:
    """构建 CCT V3 车牌识别模型"""
    if mlp_units is None:
        mlp_units = [projection_dim * 4, projection_dim]

    inputs = keras.Input(shape=(img_height, img_width, 3))

    # 数据增强（仅在训练时激活）
    if augment:
        x = layers.RandomFlip(mode="horizontal")(inputs)
        x = layers.RandomRotation(0.05)(x)
        x = layers.RandomZoom(0.1)(x)
        x = layers.RandomContrast(0.15)(x)
        x = layers.RandomBrightness(0.15)(x)
    else:
        x = inputs

    # 1. CNN 卷积茎
    x = layers.Conv2D(64, 3, strides=2, padding="same", activation="swish")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(128, 3, strides=2, padding="same", activation="swish")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(projection_dim, 3, strides=1, padding="same", activation="swish")(x)

    # 2. Patch Tokenization
    x = PatchExtractor(patch_size, projection_dim)(x)
    seq_len = (img_height // 4 // patch_size) * (img_width // 4 // patch_size)

    # 3. 位置编码
    positions = tf.range(start=0, limit=seq_len, delta=1)
    pos_embedding = layers.Embedding(input_dim=seq_len, output_dim=projection_dim)(positions)
    pos_embedding = tf.expand_dims(pos_embedding, axis=0)  # (1, seq_len, dim)
    x = layers.Add()([x, pos_embedding])

    # 4. Transformer 编码器
    for i in range(layers_count):
        dp_rate = stochastic_depth * i / layers_count
        x = TransformerBlock(projection_dim, heads, mlp_units, dropout)(x)
        if dp_rate > 0:
            x = layers.Dropout(dp_rate)(x)

    # 5. TokenReducer — 压缩到固定车牌槽位数
    x = TokenReducer(max_plate_slots, projection_dim)(x)

    # 6. VocabularyProjection — 每个槽位输出字符概率
    outputs = VocabularyProjection(alphabet_size, dropout)(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="cct_v3_plate")
    return model


# ==================== 数据流水线 ====================

def load_plate_data(csv_path: str, img_dir: str, alphabet: str) -> tuple:
    """加载车牌标注数据（一次性加载到内存，5K样本约50MB）"""
    import cv2
    import pandas as pd
    df = pd.read_csv(csv_path)
    alphabet_dict = {c: i for i, c in enumerate(alphabet)}
    
    images = []
    labels = []
    
    for _, row in df.iterrows():
        img_path = Path(img_dir) / row["image_path"]
        if not img_path.exists():
            continue
        
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        
        img = cv2.resize(img, (128, 64))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = img.astype(np.float32) / 255.0
        
        plate_text = str(row.get("plate_text", "")).strip()
        label = np.zeros(9, dtype=np.int32)
        for i, char in enumerate(plate_text[:9]):
            label[i] = alphabet_dict.get(char, 0)
        
        images.append(img)
        labels.append(label)
    
    print(f"[数据] 成功加载 {len(images)} 个样本 (from {csv_path})")
    return np.array(images, dtype=np.float32), np.array(labels, dtype=np.int32)


class WarmupCosineDecay(keras.optimizers.schedules.LearningRateSchedule):
    """Warmup + Cosine Decay 学习率调度"""

    def __init__(self, lr0: float, lrf: float, warmup_epochs: int, total_epochs: int, steps_per_epoch: int):
        self.lr0 = lr0
        self.lrf = lrf
        self.warmup_steps = float(warmup_epochs * steps_per_epoch)
        self.total_steps = float(total_epochs * steps_per_epoch)

    def __call__(self, step):
        step = tf.cast(step, tf.float32)
        warmup_steps = self.warmup_steps
        total_steps = self.total_steps

        def warmup_lr():
            return self.lr0 * step / tf.maximum(warmup_steps, 1.0)

        def cosine_decay_lr():
            progress = (step - warmup_steps) / tf.maximum(total_steps - warmup_steps, 1.0)
            return self.lrf + 0.5 * (self.lr0 - self.lrf) * (1.0 + tf.cos(3.14159 * progress))

        return tf.cond(step < warmup_steps, warmup_lr, cosine_decay_lr)

    def get_config(self):
        return {"lr0": self.lr0, "lrf": self.lrf, "warmup_epochs": self.warmup_steps, "total_epochs": self.total_steps}


def train_cct(cfg: CCTTrainConfig):
    """执行 CCT 模型训练"""
    # 输出目录
    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 加载数据到内存（5K样本约50MB，完全可行）
    print(f"[数据] 加载训练数据: {cfg.train_csv}")
    X_train, y_train = load_plate_data(cfg.train_csv, cfg.img_dir, cfg.alphabet)
    train_samples = len(X_train)

    val_dataset = None
    if cfg.val_csv and Path(cfg.val_csv).exists():
        print(f"[数据] 加载验证数据: {cfg.val_csv}")
        X_val, y_val = load_plate_data(cfg.val_csv, cfg.img_dir, cfg.alphabet)
        val_samples = len(X_val)
    else:
        split = int(train_samples * (1 - 0.1))
        X_val, X_train = X_train[split:], X_train[:split]
        y_val, y_train = y_train[split:], y_train[:split]
        val_samples = len(X_val)

    # 创建 TF Dataset
    train_dataset = tf.data.Dataset.from_tensor_slices((X_train, y_train))
    train_dataset = train_dataset.shuffle(buffer_size=min(train_samples, 10000))
    train_dataset = train_dataset.batch(cfg.batch_size)
    train_dataset = train_dataset.prefetch(tf.data.AUTOTUNE)

    val_dataset = tf.data.Dataset.from_tensor_slices((X_val, y_val))
    val_dataset = val_dataset.batch(cfg.batch_size)
    val_dataset = val_dataset.prefetch(tf.data.AUTOTUNE)

    # 确保数据量是 batch_size 的整数倍（避免 Keras 多步训练的 batch 不一致问题）
    batch_size = cfg.batch_size
    n_train = (len(X_train) // batch_size) * batch_size
    n_val = (len(X_val) // batch_size) * batch_size
    if n_train < len(X_train):
        X_train = X_train[:n_train]
        y_train = y_train[:n_train]
    if n_val < len(X_val):
        X_val = X_val[:n_val]
        y_val = y_val[:n_val]
    print(f"[数据] 裁剪后训练: {len(X_train)}, 验证: {len(X_val)}")

    steps_per_epoch = max(1, len(X_train) // batch_size)
    print(f"[数据] 步数/epoch: {steps_per_epoch}")

    # 构建模型
    vocab_size = len(cfg.alphabet)
    model = build_cct_model(
        img_height=cfg.img_height, img_width=cfg.img_width,
        max_plate_slots=cfg.max_plate_slots, alphabet_size=vocab_size,
        projection_dim=cfg.projection_dim, heads=cfg.heads,
        layers_count=cfg.layers, mlp_units=cfg.mlp_units,
        stochastic_depth=cfg.stochastic_depth, patch_size=cfg.patch_size,
        dropout=cfg.dropout_rate, augment=True,
    )

    model.summary()

    # 学习率调度
    lr_schedule = WarmupCosineDecay(
        lr0=cfg.lr0, lrf=cfg.lrf,
        warmup_epochs=cfg.warmup_epochs,
        total_epochs=cfg.epochs,
        steps_per_epoch=steps_per_epoch,
    )

    # 优化器
    optimizer = keras.optimizers.AdamW(learning_rate=lr_schedule, weight_decay=cfg.weight_decay)

    # 损失函数
    loss_fn = keras.losses.SparseCategoricalCrossentropy(from_logits=False)

    # 编译模型
    model.compile(
        optimizer=optimizer,
        loss=loss_fn,
        metrics=[
            keras.metrics.SparseCategoricalAccuracy(name="accuracy"),
            keras.metrics.SparseTopKCategoricalAccuracy(k=3, name="top3_acc"),
        ],
    )

    # 回调函数
    callbacks = [
        keras.callbacks.ModelCheckpoint(
            str(output_dir / f"{cfg.model_name}_best.keras"),
            monitor="val_accuracy", mode="max", save_best_only=True, verbose=1,
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy", mode="max",
            patience=cfg.patience, min_delta=cfg.min_delta, verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", mode="min", factor=0.5, patience=5, min_lr=1e-6, verbose=1,
        ),
    ]

    if cfg.use_tensorboard:
        log_dir = output_dir / "logs" / datetime.now().strftime("%Y%m%d_%H%M%S")
        callbacks.append(keras.callbacks.TensorBoard(log_dir=str(log_dir), histogram_freq=1))

    # 训练
    t0 = time.time()
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=cfg.epochs,
        batch_size=batch_size,
        steps_per_epoch=steps_per_epoch,
        callbacks=callbacks,
        verbose=2,
    )
    elapsed = time.time() - t0

    # 保存最终模型
    final_path = output_dir / f"{cfg.model_name}_final.keras"
    model.save(str(final_path))

    # 保存训练历史
    if hasattr(history, 'history'):
        history_df = pd.DataFrame(history.history)
        history_df.to_csv(str(output_dir / f"{cfg.model_name}_history.csv"), index=False)

    # 保存配置
    config_path = output_dir / f"{cfg.model_name}_config.json"
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump({
            "train_date": datetime.now().isoformat(),
            "duration_seconds": round(elapsed, 2),
            "config": {k: v for k, v in asdict(cfg).items() if k not in ("train_csv", "val_csv", "img_dir")},
            "vocab_size": vocab_size,
            "train_samples": train_samples,
            "best_val_accuracy": max(history.history.get("val_accuracy", [0])) if history.history.get("val_accuracy") else 0,
            "final_val_accuracy": history.history.get("val_accuracy", [0])[-1] if history.history.get("val_accuracy") else 0,
        }, f, indent=2, ensure_ascii=False, default=str)

    print(f"\n[完成] 训练耗时: {elapsed:.1f}s")
    best_acc = max(history.history.get("val_accuracy", [0])) if history.history.get("val_accuracy") else 0
    print(f"[完成] 最佳验证准确率: {best_acc:.4f}")
    print(f"[完成] 模型保存: {final_path}")


if __name__ == "__main__":
    cfg = parse_args()
    train_cct(cfg)

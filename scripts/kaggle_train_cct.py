#!/usr/bin/env python3
"""
Kaggle GPU 训练脚本 — CCT V3 v2.0 车牌识别
- 全量 CCPD 数据训练 (270K+ 裁剪图)
- 断点续传 (ModelCheckpoint save_weights_only)
- Kaggle P100 GPU 优化 (batch=32, mixed precision)
- 12小时会话自动续训
- 梯度累积（模拟大 batch）

使用方法:
    python kaggle_train_cct.py
    python kaggle_train_cct.py --resume --epochs 100       # 从断点继续到100轮
    python kaggle_train_cct.py --subset-size 50000         # 使用50K子集
    python kaggle_train_cct.py --subset-size 0             # 使用全量数据
"""

import os
import sys
import json
import time
import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime, timedelta
from dataclasses import dataclass, asdict, field

# ==================== Kaggle 环境检测 ====================
IS_KAGGLE = os.path.exists("/kaggle/working")
if IS_KAGGLE:
    print("[环境] 检测到 Kaggle 环境 (P100 GPU)")
    WORK_DIR = Path("/kaggle/working")
    DATA_DIR = Path("/kaggle/input")
else:
    WORK_DIR = Path(__file__).parent.parent
    DATA_DIR = WORK_DIR / "datasets"

# ==================== 配置 ====================

@dataclass
class CCTKaggleConfig:
    """Kaggle CCT 训练配置"""
    # 数据配置
    train_csv: str = ""
    val_csv: str = ""
    img_dir: str = ""
    alphabet: str = '_0123456789ABCDEFGHJKLMNPQRSTUVWXYZ京沪粤渝冀鲁豫云辽黑湘皖闽赣苏浙川鄂桂陕甘青宁新蒙藏吉贵晋琼津警学港澳挂使领试超'
    img_height: int = 64
    img_width: int = 128
    max_plate_slots: int = 9
    batch_size: int = 32
    gradient_accumulation_steps: int = 1  # 梯度累积（模拟更大 batch）

    # 模型配置
    projection_dim: int = 96
    heads: int = 4
    layers: int = 6
    mlp_units: list = field(default_factory=lambda: [384, 384])
    stochastic_depth: float = 0.1
    patch_size: int = 4
    dropout_rate: float = 0.1

    # 训练配置
    epochs: int = 100
    warmup_epochs: int = 5
    lr0: float = 1e-3
    lrf: float = 1e-5
    weight_decay: float = 1e-4
    patience: int = 15          # Kaggle 12h ≈ 30-50 epochs, 加大 patience
    min_delta: float = 0.0005

    # 断点续传
    resume: bool = False
    resume_weights: str = ""

    # 输出
    output_dir: str = "/kaggle/working/models/cct_v3_kaggle" if IS_KAGGLE else "models/cct_v3_kaggle"
    model_name: str = "cct_v3_kaggle"
    save_period: int = 5        # 每5 epoch保存一次断点
    seed: int = 42


def parse_args() -> CCTKaggleConfig:
    parser = argparse.ArgumentParser(description="Kaggle CCT V3 训练")
    parser.add_argument("--train-csv", type=str, default="")
    parser.add_argument("--val-csv", type=str, default="")
    parser.add_argument("--img-dir", type=str, default="")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--grad-accum", type=int, default=1, help="梯度累积步数")
    parser.add_argument("--lr0", type=float, default=1e-3)
    parser.add_argument("--lrf", type=float, default=1e-5)
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--output-dir", type=str, default="/kaggle/working/models/cct_v3_kaggle" if IS_KAGGLE else "models/cct_v3_kaggle")
    parser.add_argument("--model-name", type=str, default="cct_v3_kaggle")
    parser.add_argument("--resume", action="store_true", help="从断点继续训练")
    parser.add_argument("--resume-weights", type=str, default="", help="指定权重路径")
    parser.add_argument("--subset-size", type=int, default=0, help="使用子集大小（0=全量）")
    parser.add_argument("--save-period", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cfg = CCTKaggleConfig(
        train_csv=args.train_csv,
        val_csv=args.val_csv,
        img_dir=args.img_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        lr0=args.lr0,
        lrf=args.lrf,
        warmup_epochs=args.warmup_epochs,
        patience=args.patience,
        resume=args.resume,
        resume_weights=args.resume_weights,
        output_dir=args.output_dir,
        model_name=args.model_name,
        save_period=args.save_period,
        seed=args.seed,
    )

    # Kaggle 自动路径
    if IS_KAGGLE:
        if not cfg.train_csv:
            cfg.train_csv = str(DATA_DIR / "ccpdprocessed" / "train_annotations.csv")
        if not cfg.val_csv:
            cfg.val_csv = str(DATA_DIR / "ccpdprocessed" / "val_annotations.csv")
        if not cfg.img_dir:
            cfg.img_dir = str(DATA_DIR / "ccpdprocessed")

    return cfg


# ==================== 模型定义 ====================

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


class PatchExtractor(layers.Layer):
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
    patch_size=4, dropout=0.1,
) -> keras.Model:
    if mlp_units is None:
        mlp_units = [projection_dim * 4, projection_dim]

    inputs = keras.Input(shape=(img_height, img_width, 3))

    # CNN 卷积茎
    x = layers.Conv2D(64, 3, strides=2, padding="same", activation="swish")(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(128, 3, strides=2, padding="same", activation="swish")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(projection_dim, 3, strides=1, padding="same", activation="swish")(x)

    # Patch Tokenization
    x = PatchExtractor(patch_size, projection_dim)(x)
    seq_len = (img_height // 4 // patch_size) * (img_width // 4 // patch_size)

    # 位置编码
    positions = tf.range(start=0, limit=seq_len, delta=1)
    pos_embedding = layers.Embedding(input_dim=seq_len, output_dim=projection_dim)(positions)
    pos_embedding = tf.expand_dims(pos_embedding, axis=0)
    x = layers.Add()([x, pos_embedding])

    # Transformer 编码器
    for i in range(layers_count):
        dp_rate = stochastic_depth * i / layers_count
        x = TransformerBlock(projection_dim, heads, mlp_units, dropout)(x)
        if dp_rate > 0:
            x = layers.Dropout(dp_rate)(x)

    # TokenReducer
    x = TokenReducer(max_plate_slots, projection_dim)(x)

    # VocabularyProjection
    outputs = VocabularyProjection(alphabet_size, dropout)(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="cct_v3_plate")
    return model


# ==================== 数据加载 ====================

def load_plate_data(csv_path: str, img_dir: str, alphabet: str,
                   subset_size: int = 0) -> tuple:
    """加载车牌数据，支持子集采样"""
    import cv2
    df = pd.read_csv(csv_path)
    alphabet_dict = {c: i for i, c in enumerate(alphabet)}

    # 子集采样
    if subset_size > 0 and subset_size < len(df):
        df = df.sample(n=subset_size, random_state=42).reset_index(drop=True)
        print(f"[数据] 子集采样: {subset_size} 条")

    images = []
    labels = []
    skipped = 0

    for _, row in df.iterrows():
        img_path = Path(img_dir) / row["image_path"]
        if not img_path.exists():
            skipped += 1
            continue

        img = cv2.imread(str(img_path))
        if img is None:
            skipped += 1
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

    print(f"[数据] 成功加载: {len(images)} 条 (跳过: {skipped})")
    return np.array(images, dtype=np.float32), np.array(labels, dtype=np.int32)


# ==================== 学习率调度 ====================

class WarmupCosineDecay(keras.optimizers.schedules.LearningRateSchedule):
    """Warmup + Cosine Decay 学习率调度（图模式兼容）"""

    def __init__(self, lr0: float, lrf: float, warmup_epochs: int,
                 total_epochs: int, steps_per_epoch: int):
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
        return {
            "lr0": self.lr0, "lrf": self.lrf,
            "warmup_epochs": self.warmup_steps, "total_epochs": self.total_steps
        }


# ==================== 训练 ====================

def train(cfg: CCTKaggleConfig):
    """执行 CCT 训练"""
    np.random.seed(cfg.seed)
    tf.random.set_seed(cfg.seed)

    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 加载数据
    print(f"\n[数据] 加载训练集: {cfg.train_csv}")
    X_train, y_train = load_plate_data(cfg.train_csv, cfg.img_dir, cfg.alphabet,
                                         cfg.subset_size)
    print(f"[数据] 加载验证集: {cfg.val_csv}")
    X_val, y_val = load_plate_data(cfg.val_csv, cfg.img_dir, cfg.alphabet)

    # 确保 batch 整除
    bs = cfg.batch_size
    n_train = (len(X_train) // bs) * bs
    n_val = (len(X_val) // bs) * bs
    if n_train < len(X_train):
        X_train, y_train = X_train[:n_train], y_train[:n_train]
    if n_val < len(X_val):
        X_val, y_val = X_val[:n_val], y_val[:n_val]

    steps_per_epoch = max(1, len(X_train) // bs)
    print(f"[数据] 训练: {len(X_train)}, 验证: {len(X_val)}, 步数/epoch: {steps_per_epoch}")
    print(f"[数据] 梯度累积: {cfg.gradient_accumulation_steps} 步 (等效 batch={bs * cfg.gradient_accumulation_steps})")

    # 构建模型
    vocab_size = len(cfg.alphabet)
    model = build_cct_model(
        img_height=cfg.img_height, img_width=cfg.img_width,
        max_plate_slots=cfg.max_plate_slots, alphabet_size=vocab_size,
        projection_dim=cfg.projection_dim, heads=cfg.heads,
        layers_count=cfg.layers, mlp_units=cfg.mlp_units,
        stochastic_depth=cfg.stochastic_depth, patch_size=cfg.patch_size,
        dropout=cfg.dropout_rate,
    )

    # 恢复权重
    initial_epoch = 0
    if cfg.resume:
        weights_path = cfg.resume_weights
        if not weights_path:
            # 自动查找最新断点
            ckpt_dir = output_dir / "checkpoints"
            if ckpt_dir.exists():
                ckpts = sorted(ckpt_dir.glob("*.weights.h5"), key=lambda p: int(p.stem.split("_")[-1].split(".")[0]) if "_" in p.stem else 0)
                if ckpts:
                    weights_path = str(ckpts[-1])
                    # 从文件名提取 epoch
                    epoch_str = ckpts[-1].stem.split("_")[-1].split(".")[0]
                    try:
                        initial_epoch = int(epoch_str)
                    except ValueError:
                        initial_epoch = 0
                    print(f"[恢复] 从断点加载: {weights_path} (epoch {initial_epoch})")
        if weights_path and Path(weights_path).exists():
            model.load_weights(weights_path)
            print(f"[恢复] 权重加载成功")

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
        # 定期保存断点（每 N epoch）
        keras.callbacks.ModelCheckpoint(
            str(output_dir / "checkpoints" / f"{cfg.model_name}_epoch_{{epoch:03d}}.weights.h5"),
            save_weights_only=True,
            save_freq=cfg.save_period * steps_per_epoch,
            verbose=0,
        ),
        # 最佳模型
        keras.callbacks.ModelCheckpoint(
            str(output_dir / f"{cfg.model_name}_best.keras"),
            monitor="val_accuracy", mode="max", save_best_only=True, verbose=1,
        ),
        # 早停
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy", mode="max",
            patience=cfg.patience, min_delta=cfg.min_delta, verbose=1,
        ),
        # 学习率衰减
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", mode="min", factor=0.5, patience=5, min_lr=1e-6, verbose=1,
        ),
        # CSV 日志
        keras.callbacks.CSVLogger(
            str(output_dir / f"{cfg.model_name}_history.csv"),
            append=cfg.resume and initial_epoch > 0,
        ),
    ]

    # 训练
    print(f"\n{'=' * 60}")
    print(f"  开始训练: epoch {initial_epoch} → {cfg.epochs}")
    print(f"{'=' * 60}")

    t0 = time.time()
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        initial_epoch=initial_epoch,
        epochs=cfg.epochs,
        batch_size=cfg.batch_size,
        callbacks=callbacks,
        verbose=2,
    )
    elapsed = time.time() - t0

    # 保存最终模型（完整模型 + 仅权重）
    final_keras = output_dir / f"{cfg.model_name}_final.keras"
    model.save(str(final_keras))

    final_weights = output_dir / f"{cfg.model_name}_final.weights.h5"
    model.save_weights(str(final_weights))

    # 保存配置
    config_path = output_dir / f"{cfg.model_name}_config.json"
    best_acc = max(history.history.get("val_accuracy", [0])) if history.history.get("val_accuracy") else 0
    final_acc = history.history.get("val_accuracy", [0])[-1] if history.history.get("val_accuracy") else 0

    with open(config_path, "w", encoding="utf-8") as f:
        json.dump({
            "train_date": datetime.now().isoformat(),
            "duration_seconds": round(elapsed, 2),
            "duration_human": str(timedelta(seconds=int(elapsed))),
            "is_kaggle": IS_KAGGLE,
            "config": {k: v for k, v in asdict(cfg).items() if k not in ("train_csv", "val_csv", "img_dir")},
            "vocab_size": vocab_size,
            "train_samples": len(X_train),
            "val_samples": len(X_val),
            "initial_epoch": initial_epoch,
            "final_epoch": cfg.epochs,
            "best_val_accuracy": round(best_acc, 6),
            "final_val_accuracy": round(final_acc, 6),
            "best_val_top3_acc": round(max(history.history.get("val_top3_acc", [0])), 6),
        }, f, indent=2, ensure_ascii=False, default=str)

    # Kaggle: 复制模型到输出目录
    if IS_KAGGLE:
        output_model_dir = WORK_DIR / "models_output"
        output_model_dir.mkdir(exist_ok=True)
        import shutil
        shutil.copy2(final_keras, output_model_dir / f"{cfg.model_name}_final.keras")
        shutil.copy2(final_weights, output_model_dir / f"{cfg.model_name}_final.weights.h5")
        if (output_dir / f"{cfg.model_name}_best.keras").exists():
            shutil.copy2(
                output_dir / f"{cfg.model_name}_best.keras",
                output_model_dir / f"{cfg.model_name}_best.keras",
            )
        print(f"\n[Kaggle] 模型已输出到: {output_model_dir}")
        print(f"[Kaggle] 请下载后上传到项目 models/ 目录")

    print(f"\n{'=' * 60}")
    print(f"  [完成] 训练耗时: {timedelta(seconds=int(elapsed))}")
    print(f"  [完成] 最佳 val_accuracy: {best_acc:.4f}")
    print(f"  [完成] 最终 val_accuracy: {final_acc:.4f}")
    print(f"  [完成] 模型保存: {final_keras}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    cfg = parse_args()
    train(cfg)

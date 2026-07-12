#!/usr/bin/env python3
"""
ModelScope A10 24G 训练脚本 — CCT V3 v2.0 车牌识别
- 全量 CCPD 数据训练 (270K+ 裁剪图)
- 断点续传 (ModelCheckpoint save_weights_only)
- A10 24G VRAM 优化 (batch=64)
- 无时间限制 (vs Kaggle 12h)
- 自动磁盘清理 (坑 M4: ModelScope 磁盘空间管理)

环境: ModelScope A10 24G GPU
依赖: tensorflow>=2.15, opencv-python, pandas, numpy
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

# ==================== ModelScope 环境检测 ====================
IS_MODELSCOPE = os.path.exists("/mnt/workspace") or os.path.exists("/workspace")
if IS_MODELSCOPE:
    print("[环境] 检测到 ModelScope 环境 (A10 24G)")
    WORK_DIR = Path("/mnt/workspace") if os.path.exists("/mnt/workspace") else Path("/workspace")
    DATA_DIR = Path("/mnt/input") if os.path.exists("/mnt/input") else Path("/workspace/input")
else:
    WORK_DIR = Path(__file__).parent.parent
    DATA_DIR = WORK_DIR / "datasets"


# ==================== 依赖预检 ====================
def check_dependencies():
    """训练前检查依赖（坑 M5: 不要依赖运行时 pip install）"""
    required = {
        "tensorflow": "TensorFlow 深度学习框架",
        "cv2": "OpenCV 图像处理",
        "pandas": "Pandas 数据处理",
        "numpy": "NumPy 数值计算",
    }
    missing = []
    for pkg, desc in required.items():
        try:
            __import__(pkg)
        except ImportError:
            missing.append(f"  ❌ {pkg} ({desc})")
    
    if missing:
        print("[错误] 缺少依赖:")
        for m in missing:
            print(m)
        print("\n请运行: pip install tensorflow opencv-python pandas numpy")
        sys.exit(1)
    
    # GPU 信息
    import tensorflow as tf
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        print(f"[GPU] 检测到 {len(gpus)} 个 GPU")
        for gpu in gpus:
            print(f"  - {gpu.name}")
    else:
        print("[警告] 未检测到 GPU, 将使用 CPU 训练（非常慢）")


check_dependencies()

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


# ==================== 配置 ====================

@dataclass
class CCTModelScopeConfig:
    """ModelScope CCT 训练配置"""
    # 数据配置
    train_csv: str = ""
    val_csv: str = ""
    img_dir: str = ""
    alphabet: str = '_0123456789ABCDEFGHJKLMNPQRSTUVWXYZ京沪粤渝冀鲁豫云辽黑湘皖闽赣苏浙川鄂桂陕甘青宁新蒙藏吉贵晋琼津警学港澳挂使领试超'
    img_height: int = 64
    img_width: int = 128
    max_plate_slots: int = 9
    batch_size: int = 64       # A10 24G 可支持更大 batch

    # 模型配置
    projection_dim: int = 96
    heads: int = 4
    layers: int = 6
    mlp_units: list = field(default_factory=lambda: [384, 384])
    stochastic_depth: float = 0.1
    patch_size: int = 4
    dropout_rate: float = 0.1

    # 训练配置
    epochs: int = 100          # ModelScope 无时间限制，可跑更多
    warmup_epochs: int = 5
    lr0: float = 1e-3
    lrf: float = 1e-5
    weight_decay: float = 1e-4
    patience: int = 20
    min_delta: float = 0.0005

    # 断点续传
    resume: bool = False
    resume_weights: str = ""

    # 输出
    output_dir: str = ""
    model_name: str = "cct_v3_modelscope"
    save_period: int = 10
    seed: int = 42

    # 磁盘清理
    auto_cleanup: bool = True  # 自动清理临时文件（坑 M4）


def parse_args() -> CCTModelScopeConfig:
    parser = argparse.ArgumentParser(description="ModelScope CCT V3 训练")
    parser.add_argument("--train-csv", type=str, default="")
    parser.add_argument("--val-csv", type=str, default="")
    parser.add_argument("--img-dir", type=str, default="")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr0", type=float, default=1e-3)
    parser.add_argument("--lrf", type=float, default=1e-5)
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--output-dir", type=str, default="")
    parser.add_argument("--model-name", type=str, default="cct_v3_modelscope")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--resume-weights", type=str, default="")
    parser.add_argument("--subset-size", type=int, default=0)
    parser.add_argument("--save-period", type=int, default=10)
    parser.add_argument("--no-cleanup", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    output_dir = args.output_dir if args.output_dir else str(WORK_DIR / "models" / "cct_v3_modelscope")

    cfg = CCTModelScopeConfig(
        train_csv=args.train_csv,
        val_csv=args.val_csv,
        img_dir=args.img_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr0=args.lr0,
        lrf=args.lrf,
        warmup_epochs=args.warmup_epochs,
        patience=args.patience,
        resume=args.resume,
        resume_weights=args.resume_weights,
        output_dir=output_dir,
        model_name=args.model_name,
        save_period=args.save_period,
        auto_cleanup=not args.no_cleanup,
        seed=args.seed,
    )

    # ModelScope 自动路径
    if IS_MODELSCOPE:
        possible_dirs = [
            DATA_DIR / "ccpdprocessed",
            DATA_DIR / "ccpd-lpr-v2",
            DATA_DIR / "ccpd",
        ]
        for d in possible_dirs:
            if d.exists():
                if not cfg.train_csv:
                    cfg.train_csv = str(d / "train_annotations.csv")
                if not cfg.val_csv:
                    cfg.val_csv = str(d / "val_annotations.csv")
                if not cfg.img_dir:
                    cfg.img_dir = str(d)
                break

    return cfg


# ==================== 模型定义 ====================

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
        self.dense = layers.Dense(vocab_size)
        self.softmax = layers.Softmax()

    def call(self, x, training=None):
        return self.softmax(self.dense(self.dropout(x, training=training)))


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
        x = x + self.drop_path(self.attn(self.norm1(x), self.norm1(x), training=training), training=training)
        x = x + self.drop_path(self.mlp(self.norm2(x), training=training), training=training)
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
    x = layers.Conv2D(64, 3, strides=2, padding="same", activation="swish")(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(128, 3, strides=2, padding="same", activation="swish")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(projection_dim, 3, strides=1, padding="same", activation="swish")(x)
    x = PatchExtractor(patch_size, projection_dim)(x)
    seq_len = (img_height // 4 // patch_size) * (img_width // 4 // patch_size)
    positions = tf.range(seq_len)
    pos_emb = layers.Embedding(seq_len, projection_dim)(positions)
    x = layers.Add()([x, tf.expand_dims(pos_emb, 0)])
    for i in range(layers_count):
        x = TransformerBlock(projection_dim, heads, mlp_units, dropout)(x)
    x = TokenReducer(max_plate_slots, projection_dim)(x)
    outputs = VocabularyProjection(alphabet_size, dropout)(x)
    return keras.Model(inputs, outputs, name="cct_v3_modelscope")


# ==================== 数据加载 ====================

def load_plate_data(csv_path: str, img_dir: str, alphabet: str,
                   subset_size: int = 0) -> tuple:
    """加载车牌数据（A10 24G RAM 足够加载全量）"""
    import cv2
    df = pd.read_csv(csv_path)
    alphabet_dict = {c: i for i, c in enumerate(alphabet)}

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
        def warmup_lr():
            return self.lr0 * step / tf.maximum(self.warmup_steps, 1.0)
        def cosine_decay_lr():
            progress = (step - self.warmup_steps) / tf.maximum(self.total_steps - self.warmup_steps, 1.0)
            return self.lrf + 0.5 * (self.lr0 - self.lrf) * (1.0 + tf.cos(3.14159 * progress))
        return tf.cond(step < self.warmup_steps, warmup_lr, cosine_decay_lr)

    def get_config(self):
        return {
            "lr0": self.lr0, "lrf": self.lrf,
            "warmup_epochs": self.warmup_steps, "total_epochs": self.total_steps
        }


# ==================== 磁盘清理 ====================

def cleanup_temp_files(output_dir: Path):
    """清理临时文件释放磁盘空间（坑 M4: ModelScope 磁盘管理）"""
    if not output_dir.exists():
        return
    
    cleaned = 0
    for f in output_dir.rglob("*"):
        if f.is_file():
            # 保留断点和最佳模型，删除中间可视化文件
            if any(s in f.name for s in ["train_batch", "val_batch", "labels.jpg"]):
                size = f.stat().st_size
                f.unlink()
                cleaned += size
    
    if cleaned > 0:
        print(f"[清理] 释放磁盘空间: {cleaned / 1024**2:.1f} MB")


# ==================== 训练主函数 ====================

def train(cfg: CCTModelScopeConfig):
    """执行 CCT 训练"""
    np.random.seed(cfg.seed)
    tf.random.set_seed(cfg.seed)

    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = output_dir / "checkpoints"
    ckpt_dir.mkdir(exist_ok=True)

    # 磁盘清理（训练前）
    if cfg.auto_cleanup:
        cleanup_temp_files(output_dir)

    # 加载数据
    print(f"\n[数据] 加载训练集: {cfg.train_csv}")
    X_train, y_train = load_plate_data(cfg.train_csv, cfg.img_dir, cfg.alphabet, cfg.subset_size)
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
            ckpts = sorted(ckpt_dir.glob("*.weights.h5"))
            if ckpts:
                latest = ckpts[-1]
                weights_path = str(latest)
                try:
                    initial_epoch = int(latest.stem.split("_")[-1])
                except ValueError:
                    initial_epoch = 0
                print(f"[恢复] 从断点加载: {latest.name} (epoch {initial_epoch})")
        if weights_path and Path(weights_path).exists():
            model.load_weights(weights_path)
            print(f"[恢复] 权重加载成功")

    # 学习率调度
    lr_schedule = WarmupCosineDecay(
        lr0=cfg.lr0, lrf=cfg.lrf,
        warmup_epochs=cfg.warmup_epochs,
        total_epochs=cfg.epochs,
        steps_per_epoch=steps_per_epoch,
    )

    optimizer = keras.optimizers.AdamW(learning_rate=lr_schedule, weight_decay=cfg.weight_decay)
    loss_fn = keras.losses.SparseCategoricalCrossentropy(from_logits=False)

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
            str(ckpt_dir / f"{cfg.model_name}_epoch_{{epoch:03d}}.weights.h5"),
            save_weights_only=True,
            save_freq=cfg.save_period * steps_per_epoch,
            verbose=0,
        ),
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
        keras.callbacks.CSVLogger(
            str(output_dir / f"{cfg.model_name}_history.csv"),
            append=(cfg.resume and initial_epoch > 0),
        ),
    ]

    # 训练
    print(f"\n{'=' * 60}")
    print(f"  开始训练: epoch {initial_epoch} → {cfg.epochs}")
    print(f"  Batch: {cfg.batch_size}, Workers: A10 24G")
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

    # 保存最终模型 (.keras 格式 — 不在 ModelScope 转 GGUF)
    final_keras = output_dir / f"{cfg.model_name}_final.keras"
    model.save(str(final_keras))

    final_weights = output_dir / f"{cfg.model_name}_final.weights.h5"
    model.save_weights(str(final_weights))

    # 磁盘清理（训练后）
    if cfg.auto_cleanup:
        cleanup_temp_files(output_dir)

    # 保存配置
    best_acc = max(history.history.get("val_accuracy", [0])) if history.history.get("val_accuracy") else 0
    final_acc = history.history.get("val_accuracy", [0])[-1] if history.history.get("val_accuracy") else 0

    config_path = output_dir / f"{cfg.model_name}_config.json"
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump({
            "train_date": datetime.now().isoformat(),
            "duration_seconds": round(elapsed, 2),
            "duration_human": str(timedelta(seconds=int(elapsed))),
            "is_modelscope": IS_MODELSCOPE,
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

    # 输出到 ModelScope 输出目录
    output_model_dir = WORK_DIR / "models_output"
    output_model_dir.mkdir(parents=True, exist_ok=True)
    import shutil
    shutil.copy2(final_keras, output_model_dir / f"{cfg.model_name}_final.keras")
    shutil.copy2(final_weights, output_model_dir / f"{cfg.model_name}_final.weights.h5")
    if (output_dir / f"{cfg.model_name}_best.keras").exists():
        shutil.copy2(
            output_dir / f"{cfg.model_name}_best.keras",
            output_model_dir / f"{cfg.model_name}_best.keras",
        )

    print(f"\n{'=' * 60}")
    print(f"  [完成] 训练耗时: {timedelta(seconds=int(elapsed))}")
    print(f"  [完成] 最佳 val_accuracy: {best_acc:.4f}")
    print(f"  [完成] 最终 val_accuracy: {final_acc:.4f}")
    print(f"  [完成] 模型保存: {final_keras}")
    print(f"  [输出] 模型目录: {output_model_dir}")
    print(f"  [注意] 不在 ModelScope 转 GGUF，下载 .keras 后在本地转换")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    cfg = parse_args()
    train(cfg)

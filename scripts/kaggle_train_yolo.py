#!/usr/bin/env python3
"""
Kaggle GPU 训练脚本 — YOLO V3 v2.0
- 全量 CCPD 数据训练 (260K+)
- 断点续传 (ModelCheckpoint)
- Kaggle P100 GPU 优化 (batch=32, mixed precision)
- 12小时会话自动续训

使用方法:
    python kaggle_train_yolo.py
    python kaggle_train_yolo.py --resume          # 从断点继续
    python kaggle_train_yolo.py --epochs 50       # 自定义轮次
"""

import os
import sys
import json
import time
import argparse
from pathlib import Path
from datetime import datetime, timedelta
from dataclasses import dataclass, asdict, field

# ==================== Kaggle 环境检测 ====================
IS_KAGGLE = os.path.exists("/kaggle/working")
if IS_KAGGLE:
    print("[环境] 检测到 Kaggle 环境")
    WORK_DIR = Path("/kaggle/working")
    DATA_DIR = Path("/kaggle/input")
else:
    WORK_DIR = Path(__file__).parent.parent
    DATA_DIR = WORK_DIR / "datasets"

# ==================== 配置 ====================

@dataclass
class YoloKaggleConfig:
    """Kaggle YOLO 训练配置"""
    # 数据配置
    data_yaml: str = ""
    epochs: int = 50
    batch_size: int = 32       # P100 16GB VRAM 可支持
    image_size: int = 640
    workers: int = 4

    # 模型配置
    model_arch: str = "yolov8n.pt"
    pretrained: bool = True
    resume: bool = False

    # 优化器配置
    optimizer: str = "auto"
    lr0: float = 0.01
    lrf: float = 0.01
    warmup_epochs: float = 3.0
    warmup_momentum: float = 0.8
    warmup_bias_lr: float = 0.1
    cos_lr: bool = True
    momentum: float = 0.937
    weight_decay: float = 0.0005

    # 数据增强
    augment: bool = True
    degrees: float = 15.0
    shear: float = 5.0
    perspective: float = 0.001
    flipud: float = 0.0
    fliplr: float = 0.5
    mosaic: float = 1.0
    mixup: float = 0.15
    copy_paste: float = 0.3

    # 损失函数
    box: float = 7.5
    cls: float = 0.5
    dfl: float = 1.5

    # 早停与保存
    patience: int = 15
    seed: int = 42
    project: str = "/kaggle/working/runs/detect" if IS_KAGGLE else "runs/detect"
    name: str = "yolo_v3_kaggle"
    save_period: int = 5       # 每5 epoch保存一次（断点续传）
    plots: bool = False        # Kaggle 上不生成图表节省时间
    verbose: bool = False


def parse_args() -> YoloKaggleConfig:
    parser = argparse.ArgumentParser(description="Kaggle YOLO V3 训练")
    parser.add_argument("--data", type=str, default="", help="数据集 YAML 路径")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--model", type=str, default="yolov8n.pt")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--lr0", type=float, default=0.01)
    parser.add_argument("--lrf", type=float, default=0.01)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--augment", action="store_true", default=True)
    parser.add_argument("--no-augment", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--project", type=str, default="/kaggle/working/runs/detect" if IS_KAGGLE else "runs/detect")
    parser.add_argument("--name", type=str, default="yolo_v3_kaggle")
    parser.add_argument("--resume", action="store_true", help="从断点继续训练")
    parser.add_argument("--save-period", type=int, default=5)
    args = parser.parse_args()

    if args.no_augment:
        args.augment = False

    return YoloKaggleConfig(
        data_yaml=args.data,
        epochs=args.epochs,
        batch_size=args.batch,
        image_size=args.imgsz,
        workers=args.workers,
        model_arch=args.model,
        resume=args.resume,
        lr0=args.lr0,
        lrf=args.lrf,
        patience=args.patience,
        augment=args.augment,
        seed=args.seed,
        project=args.project,
        name=args.name,
        save_period=args.save_period,
    )


def train(cfg: YoloKaggleConfig):
    """执行 YOLO 训练"""
    from ultralytics import YOLO

    # 验证数据
    if not cfg.data_yaml or not Path(cfg.data_yaml).exists():
        print(f"[错误] 数据集配置不存在: {cfg.data_yaml}")
        # 尝试 Kaggle 默认路径
        kaggle_yaml = DATA_DIR / "yolo_mixed_ccpd_subset" / "dataset.yaml"
        if kaggle_yaml.exists():
            cfg.data_yaml = str(kaggle_yaml)
            print(f"[自动] 使用 Kaggle 数据集: {cfg.data_yaml}")
        else:
            sys.exit(1)

    print("=" * 60)
    print(f"  Kaggle YOLO V3 v2.0 训练")
    print(f"  数据集: {cfg.data_yaml}")
    print(f"  Epochs: {cfg.epochs}, Batch: {cfg.batch_size}, ImgSize: {cfg.image_size}")
    print(f"  项目: {cfg.project}/{cfg.name}")
    print(f"  断点续传: {'启用' if cfg.resume else '否'}")
    print("=" * 60)

    # 确保输出目录存在
    Path(cfg.project).mkdir(parents=True, exist_ok=True)

    # 加载模型
    if cfg.resume:
        # 从上次训练的 last.pt 恢复
        run_dir = Path(cfg.project) / cfg.name
        last_pt = run_dir / "weights" / "last.pt"
        if last_pt.exists():
            print(f"[恢复] 从断点加载: {last_pt}")
            model = YOLO(str(last_pt))
        else:
            print(f"[警告] 未找到断点 {last_pt}，从头开始")
            model = YOLO(cfg.model_arch)
    else:
        model = YOLO(cfg.model_arch)

    # 训练参数
    train_kwargs = {
        "data": cfg.data_yaml,
        "epochs": cfg.epochs,
        "batch": cfg.batch_size,
        "imgsz": cfg.image_size,
        "workers": cfg.workers,
        "optimizer": cfg.optimizer,
        "lr0": cfg.lr0,
        "lrf": cfg.lrf,
        "warmup_epochs": cfg.warmup_epochs,
        "warmup_momentum": cfg.warmup_momentum,
        "warmup_bias_lr": cfg.warmup_bias_lr,
        "cos_lr": cfg.cos_lr,
        "momentum": cfg.momentum,
        "weight_decay": cfg.weight_decay,
        "augment": cfg.augment,
        "degrees": cfg.degrees,
        "shear": cfg.shear,
        "perspective": cfg.perspective,
        "flipud": cfg.flipud,
        "fliplr": cfg.fliplr,
        "mosaic": cfg.mosaic,
        "mixup": cfg.mixup,
        "copy_paste": cfg.copy_paste,
        "box": cfg.box,
        "cls": cfg.cls,
        "dfl": cfg.dfl,
        "patience": cfg.patience,
        "seed": cfg.seed,
        "project": cfg.project,
        "name": cfg.name,
        "exist_ok": True,       # 允许覆盖同名运行
        "plots": cfg.plots,
        "verbose": cfg.verbose,
        "resume": cfg.resume,
        "save_period": cfg.save_period,  # 定期保存以支持断点
    }

    t0 = time.time()
    results = model.train(**train_kwargs)
    elapsed = time.time() - t0

    # 保存训练元数据
    run_dir = Path(cfg.project) / cfg.name
    best_pt = run_dir / "weights" / "best.pt"
    last_pt = run_dir / "weights" / "last.pt"

    metadata = {
        "train_date": datetime.now().isoformat(),
        "duration_seconds": round(elapsed, 2),
        "is_kaggle": IS_KAGGLE,
        "config": {k: v for k, v in asdict(cfg).items() if k != "data_yaml"},
        "best_model": str(best_pt) if best_pt.exists() else "",
        "last_model": str(last_pt) if last_pt.exists() else "",
        "best_map50": getattr(results, "best_fitness", None) if results else None,
    }

    meta_path = run_dir / "training_metadata.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    print(f"\n{'=' * 60}")
    print(f"  [完成] 训练耗时: {timedelta(seconds=int(elapsed))}")
    print(f"  [完成] 最佳模型: {best_pt}")
    print(f"  [完成] 最后模型: {last_pt}")
    if best_pt.exists():
        size_mb = best_pt.stat().st_size / (1024 * 1024)
        print(f"  [完成] 模型大小: {size_mb:.1f} MB")

    # Kaggle: 将模型复制到输出目录（确保下载）
    if IS_KAGGLE:
        output_model_dir = WORK_DIR / "models_output"
        output_model_dir.mkdir(exist_ok=True)
        if best_pt.exists():
            import shutil
            shutil.copy2(best_pt, output_model_dir / "yolo_v3_v2_best.pt")
            shutil.copy2(last_pt, output_model_dir / "yolo_v3_v2_last.pt")
            print(f"  [Kaggle] 模型已复制到: {output_model_dir}")

    return results


if __name__ == "__main__":
    cfg = parse_args()
    train(cfg)

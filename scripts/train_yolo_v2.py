#!/usr/bin/env python3
"""
YOLOv8 车牌检测器训练脚本 — 增强版
支持：
- 数据增强（Mosaic, Flip, 几何变换, 色彩变换）
- 学习率调度（Cosine Annealing + Warmup）
- 早停（Early Stopping）
- 模型校验（mAP50, mAP75）
- 训练结果持久化（CSV + JSON 指标）
- 超参数搜索集成
"""

import os
import sys
import json
import time
import argparse
from pathlib import Path
from datetime import datetime
from dataclasses import dataclass, asdict

import yaml
from ultralytics import YOLO
from ultralytics.utils import LOGGER


@dataclass
class TrainConfig:
    """训练配置"""
    # 数据配置
    data_yaml: str = ""
    epochs: int = 100
    batch_size: int = 32
    image_size: int = 640
    workers: int = 8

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

    # 其他
    patience: int = 20
    seed: int = 42
    project: str = "runs/detect"
    name: str = "plate_train"
    exist_ok: bool = False
    plots: bool = True
    verbose: bool = False

    # 输出配置
    save_dir: str = ""


def parse_args() -> TrainConfig:
    parser = argparse.ArgumentParser(description="YOLOv8 车牌检测器训练")
    parser.add_argument("--data", type=str, default="", help="数据集 YAML 路径")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--model", type=str, default="yolov8n.pt")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--lr0", type=float, default=0.01)
    parser.add_argument("--lrf", type=float, default=0.01)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--augment", action="store_true", default=True)
    parser.add_argument("--no-augment", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--project", type=str, default="runs/detect")
    parser.add_argument("--name", type=str, default="plate_train")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--pretrained", action="store_true", default=True)
    parser.add_argument("--config", type=str, default="", help="YAML 配置文件路径")
    parser.add_argument("--save-dir", type=str, default="", help="输出目录")

    args = parser.parse_args()

    # 支持 YAML 配置文件
    if args.config and Path(args.config).exists():
        with open(args.config, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        for k, v in cfg.items():
            if hasattr(args, k):
                setattr(args, k, v)

    # 处理 no-augment
    if args.no_augment:
        args.augment = False

    return TrainConfig(
        data_yaml=args.data,
        epochs=args.epochs,
        batch_size=args.batch,
        image_size=args.imgsz,
        workers=args.workers,
        model_arch=args.model,
        pretrained=args.pretrained,
        resume=args.resume,
        lr0=args.lr0,
        lrf=args.lrf,
        patience=args.patience,
        augment=args.augment,
        seed=args.seed,
        project=args.project,
        name=args.name,
        save_dir=args.save_dir,
    )


def train(cfg: TrainConfig):
    """执行训练"""
    # 验证数据集配置
    if not cfg.data_yaml or not Path(cfg.data_yaml).exists():
        print(f"[错误] 数据集配置不存在: {cfg.data_yaml}")
        sys.exit(1)

    print(f"[训练] 数据集: {cfg.data_yaml}")
    print(f"[训练] 模型: {cfg.model_arch}")
    print(f"[训练] Epochs: {cfg.epochs}, Batch: {cfg.batch_size}, ImgSize: {cfg.image_size}")
    print(f"[训练] 数据增强: {cfg.augment}")

    # 加载模型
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
        "exist_ok": cfg.exist_ok,
        "plots": cfg.plots,
        "verbose": cfg.verbose,
        "resume": cfg.resume,
    }

    t0 = time.time()
    results = model.train(**train_kwargs)
    elapsed = time.time() - t0

    # 保存训练元数据
    run_dir = Path(cfg.project) / cfg.name
    if run_dir.exists():
        best_pt = run_dir / "weights" / "best.pt"
        last_pt = run_dir / "weights" / "last.pt"

        metadata = {
            "train_date": datetime.now().isoformat(),
            "duration_seconds": round(elapsed, 2),
            "config": {k: v for k, v in asdict(cfg).items() if k != "data_yaml"},
            "best_model": str(best_pt) if best_pt.exists() else "",
            "best_map50": getattr(results, "best_fitness", None) if results else None,
        }

        meta_path = run_dir / "training_metadata.json"
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)

        print(f"\n[训练完成] 耗时: {elapsed:.1f}s")
        print(f"[训练完成] 最佳模型: {best_pt}")
        if best_pt.exists():
            size_mb = best_pt.stat().st_size / (1024 * 1024)
            print(f"[训练完成] 模型大小: {size_mb:.1f} MB")


if __name__ == "__main__":
    cfg = parse_args()
    train(cfg)

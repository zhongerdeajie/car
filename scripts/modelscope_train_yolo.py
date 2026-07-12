#!/usr/bin/env python3
"""
ModelScope A10 24G 训练脚本 — YOLO V3 v2.0
- 全量 CCPD 数据训练 (260K+)
- 断点续传 (ModelCheckpoint)
- A10 24G VRAM 优化 (batch=64)
- 无时间限制 (vs Kaggle 12h)

环境: ModelScope A10 24G GPU
"""

import os
import sys
import json
import time
import argparse
from pathlib import Path
from datetime import datetime, timedelta
from dataclasses import dataclass, asdict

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
    """训练前检查依赖（ModelScope 坑 M5: 不要依赖运行时安装）"""
    required = {
        "ultralytics": "YOLO 训练框架",
        "torch": "PyTorch 深度学习框架",
        "cv2": "OpenCV 图像处理",
        "yaml": "YAML 配置解析",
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
        print("\n请运行: pip install " + " ".join(required.keys()))
        sys.exit(1)
    
    # GPU 信息
    import torch
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"[GPU] {gpu_name} ({vram_gb:.1f} GB VRAM)")
        if vram_gb < 20:
            print("[警告] VRAM < 20GB, 建议减小 batch_size")
    else:
        print("[警告] 未检测到 GPU, 将使用 CPU 训练（非常慢）")


check_dependencies()


# ==================== 配置 ====================

@dataclass
class YoloModelScopeConfig:
    """ModelScope YOLO 训练配置"""
    # 数据配置
    data_yaml: str = ""
    epochs: int = 100
    batch_size: int = 64       # A10 24G 可支持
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

    # 早停与保存
    patience: int = 20
    seed: int = 42
    project: str = ""
    name: str = "yolo_v3_modelscope"
    save_period: int = 10       # 每10 epoch保存（ModelScope无时间限制）
    plots: bool = True
    verbose: bool = True


def parse_args() -> YoloModelScopeConfig:
    parser = argparse.ArgumentParser(description="ModelScope YOLO V3 训练")
    parser.add_argument("--data", type=str, default="")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--model", type=str, default="yolov8n.pt")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--lr0", type=float, default=0.01)
    parser.add_argument("--lrf", type=float, default=0.01)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--augment", action="store_true", default=True)
    parser.add_argument("--no-augment", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--project", type=str, default="")
    parser.add_argument("--name", type=str, default="yolo_v3_modelscope")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--save-period", type=int, default=10)
    args = parser.parse_args()

    if args.no_augment:
        args.augment = False

    project = args.project if args.project else str(WORK_DIR / "runs" / "detect")

    return YoloModelScopeConfig(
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
        project=project,
        name=args.name,
        save_period=args.save_period,
    )


def train(cfg: YoloModelScopeConfig):
    """执行 YOLO 训练"""
    from ultralytics import YOLO
    import shutil

    # 验证数据
    if not cfg.data_yaml or not Path(cfg.data_yaml).exists():
        print(f"[错误] 数据集配置不存在: {cfg.data_yaml}")
        kaggle_yaml = DATA_DIR / "yolo_mixed_ccpd_subset" / "dataset.yaml"
        if kaggle_yaml.exists():
            cfg.data_yaml = str(kaggle_yaml)
            print(f"[自动] 使用数据集: {cfg.data_yaml}")
        else:
            # 递归搜索
            for f in DATA_DIR.rglob("dataset.yaml"):
                cfg.data_yaml = str(f)
                print(f"[自动] 找到数据集: {cfg.data_yaml}")
                break
        if not cfg.data_yaml or not Path(cfg.data_yaml).exists():
            sys.exit(1)

    print("=" * 60)
    print(f"  ModelScope YOLO V3 v2.0 训练")
    print(f"  数据集: {cfg.data_yaml}")
    print(f"  Epochs: {cfg.epochs}, Batch: {cfg.batch_size}, ImgSize: {cfg.image_size}")
    print(f"  项目: {cfg.project}/{cfg.name}")
    print(f"  断点续传: {'启用' if cfg.resume else '否'}")
    print("=" * 60)

    Path(cfg.project).mkdir(parents=True, exist_ok=True)

    # 加载模型
    if cfg.resume:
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
        "exist_ok": True,
        "plots": cfg.plots,
        "verbose": cfg.verbose,
        "resume": cfg.resume,
        "save_period": cfg.save_period,
    }

    t0 = time.time()
    results = model.train(**train_kwargs)
    elapsed = time.time() - t0

    # 保存元数据
    run_dir = Path(cfg.project) / cfg.name
    best_pt = run_dir / "weights" / "best.pt"
    last_pt = run_dir / "weights" / "last.pt"

    metadata = {
        "train_date": datetime.now().isoformat(),
        "duration_seconds": round(elapsed, 2),
        "duration_human": str(timedelta(seconds=int(elapsed))),
        "is_modelscope": IS_MODELSCOPE,
        "config": {k: v for k, v in asdict(cfg).items() if k != "data_yaml"},
        "best_model": str(best_pt) if best_pt.exists() else "",
        "last_model": str(last_pt) if last_pt.exists() else "",
        "best_map50": getattr(results, "best_fitness", None) if results else None,
    }

    meta_path = run_dir / "training_metadata.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    # ModelScope: 复制模型到输出目录
    output_model_dir = WORK_DIR / "models_output"
    output_model_dir.mkdir(parents=True, exist_ok=True)
    if best_pt.exists():
        shutil.copy2(best_pt, output_model_dir / "yolo_v3_v2_best.pt")
        shutil.copy2(last_pt, output_model_dir / "yolo_v3_v2_last.pt")
        print(f"\n[输出] 模型已复制到: {output_model_dir}")
        print(f"[输出] 请从 ModelScope Notebook Output 下载")

    print(f"\n{'=' * 60}")
    print(f"  [完成] 训练耗时: {timedelta(seconds=int(elapsed))}")
    print(f"  [完成] 最佳模型: {best_pt}")
    print(f"  [完成] 最后模型: {last_pt}")
    if best_pt.exists():
        size_mb = best_pt.stat().st_size / (1024 * 1024)
        print(f"  [完成] 模型大小: {size_mb:.1f} MB")
    print(f"{'=' * 60}")

    return results


if __name__ == "__main__":
    cfg = parse_args()
    train(cfg)

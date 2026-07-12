#!/usr/bin/env python3
"""
Kaggle 数据集准备脚本
将项目数据打包为 Kaggle 可识别的格式

使用方法:
    python kaggle_prepare_dataset.py                    # 准备全量数据
    python kaggle_prepare_dataset.py --subset 50000     # 准备50K子集
    python kaggle_prepare_dataset.py --output /path/to/output  # 指定输出目录
"""

import os
import sys
import json
import shutil
import argparse
import random
from pathlib import Path
from datetime import datetime

random.seed(42)

IS_KAGGLE = os.path.exists("/kaggle/working")
if IS_KAGGLE:
    BASE_DIR = Path("/kaggle/working")
else:
    BASE_DIR = Path(__file__).parent.parent


def prepare_yolo_dataset(subset_size: int = 0, output_dir: str = ""):
    """准备 YOLO 训练数据集"""
    src = BASE_DIR / "datasets" / "yolo_mixed_ccpd_subset"
    if not src.exists():
        src = BASE_DIR / "datasets" / "yolo_mixed_ccpd"
        if not src.exists():
            print(f"[错误] 找不到 YOLO 数据集: {src}")
            return None

    out = Path(output_dir) if output_dir else BASE_DIR / "kaggle_data" / "yolo_data"
    out.mkdir(parents=True, exist_ok=True)

    # 复制 dataset.yaml
    yaml_src = src / "dataset.yaml"
    if yaml_src.exists():
        shutil.copy2(yaml_src, out / "dataset.yaml")

    # 复制图片和标签
    for split in ["train", "val", "test"]:
        img_dir = src / "images" / split
        lbl_dir = src / "labels" / split
        if not img_dir.exists():
            continue

        out_img = out / "images" / split
        out_lbl = out / "labels" / split
        out_img.mkdir(parents=True, exist_ok=True)
        out_lbl.mkdir(parents=True, exist_ok=True)

        images = sorted(img_dir.glob("*.jpg")) + sorted(img_dir.glob("*.png"))
        print(f"[YOLO] {split}: {len(images)} 张图片")

        # 子集采样
        if subset_size > 0 and split == "train" and len(images) > subset_size:
            images = random.sample(images, subset_size)
            print(f"[YOLO] {split}: 采样 {subset_size} 张")

        for img_path in images:
            shutil.copy2(img_path, out_img / img_path.name)
            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            if lbl_path.exists():
                shutil.copy2(lbl_path, out_lbl / lbl_path.name)

    print(f"[YOLO] 数据集准备完成: {out}")
    return out


def prepare_cct_dataset(subset_size: int = 0, output_dir: str = ""):
    """准备 CCT 训练数据集（复制已裁剪的图片 + CSV）"""
    # 优先使用 processed_v3（最新的裁剪数据）
    src_dir = BASE_DIR / "datasets" / "processed_v3"
    if not src_dir.exists():
        src_dir = BASE_DIR / "datasets" / "processed"
    if not src_dir.exists():
        print(f"[错误] 找不到 CCT 数据集: {src_dir}")
        return None

    out = Path(output_dir) if output_dir else BASE_DIR / "kaggle_data" / "cct_data"
    out.mkdir(parents=True, exist_ok=True)

    # 复制标注 CSV
    for csv_name in ["train_annotations.csv", "val_annotations.csv"]:
        src_csv = src_dir / csv_name
        if src_csv.exists():
            if subset_size > 0 and csv_name.startswith("train"):
                # 采样子集
                import pandas as pd
                df = pd.read_csv(src_csv)
                if subset_size < len(df):
                    df = df.sample(n=subset_size, random_state=42).reset_index(drop=True)
                    print(f"[CCT] {csv_name}: 采样 {subset_size} 条 (原始 {len(df)})")
                out_csv = out / csv_name
                df.to_csv(out_csv, index=False)
            else:
                shutil.copy2(src_csv, out / csv_name)
                print(f"[CCT] 复制 {csv_name}: {src_csv.stat().st_size // 1024}KB")

    # 复制裁剪图片
    cropped_src = src_dir / "cropped_images"
    cropped_out = out / "cropped_images"
    if cropped_src.exists():
        cropped_out.mkdir(exist_ok=True)
        images = list(cropped_src.glob("*.png"))
        print(f"[CCT] 裁剪图片: {len(images)} 张")

        # Kaggle 数据集限制 20GB，需要控制
        # 子集模式下只复制 CSV 中引用的图片
        if subset_size > 0:
            csv_path = out / "train_annotations.csv"
            if csv_path.exists():
                import pandas as pd
                df = pd.read_csv(csv_path)
                needed = set(df["image_path"].apply(lambda p: Path(p).name).tolist())
                copied = 0
                for img_path in images:
                    if img_path.name in needed:
                        shutil.copy2(img_path, cropped_out / img_path.name)
                        copied += 1
                print(f"[CCT] 复制 {copied} 张裁剪图片")
        else:
            # 全量复制
            for img_path in images:
                shutil.copy2(img_path, cropped_out / img_path.name)

    # 复制字符集配置
    config_src = BASE_DIR / "fast-plate-ocr" / "config" / "chinese_plate_config.yaml"
    if config_src.exists():
        shutil.copy2(config_src, out / "chinese_plate_config.yaml")

    print(f"[CCT] 数据集准备完成: {out}")
    return out


def create_kaggle_metadata(output_dir: str = ""):
    """创建 Kaggle 数据集元数据"""
    out = Path(output_dir) if output_dir else BASE_DIR / "kaggle_data"
    out.mkdir(parents=True, exist_ok=True)

    meta = {
        "title": "CCPD License Plate Dataset for LPR v2.0",
        "id": "ccpd-lpr-v2",
        "description": (
            "CCPD 车牌识别数据集 - 用于 YOLO V3 v2.0 检测 + CCT V3 v2.0 识别训练\n"
            "包含: 蓝牌/黄牌/绿牌 (CCPD2019 + CCPD2020)\n"
            "格式: YOLO (images + labels) + CCT (cropped_images + CSV)"
        ),
        "source": {
            "name": "CCPD",
            "url": "https://github.com/detectRecog/CCPD"
        },
        "license": "MIT",
        "tags": ["computer-vision", "object-detection", "license-plate", "ocr", "yolo", "cct"],
        "files": [
            "yolo_data/dataset.yaml",
            "yolo_data/images/train/",
            "yolo_data/images/val/",
            "yolo_data/labels/train/",
            "yolo_data/labels/val/",
            "cct_data/train_annotations.csv",
            "cct_data/val_annotations.csv",
            "cct_data/cropped_images/",
            "cct_data/chinese_plate_config.yaml",
        ]
    }

    meta_path = out / "dataset-metadata.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    print(f"[元数据] Kaggle 数据集元数据: {meta_path}")
    return meta_path


def main():
    parser = argparse.ArgumentParser(description="Kaggle 数据集准备")
    parser.add_argument("--subset", type=int, default=0, help="训练集子集大小（0=全量）")
    parser.add_argument("--output", type=str, default="", help="输出目录")
    parser.add_argument("--yolo-only", action="store_true")
    parser.add_argument("--cct-only", action="store_true")
    args = parser.parse_args()

    output = args.output if args.output else str(BASE_DIR / "kaggle_data")

    print("=" * 60)
    print(f"  Kaggle 数据集准备")
    print(f"  输出目录: {output}")
    print(f"  子集大小: {args.subset if args.subset > 0 else '全量'}")
    print("=" * 60)

    if not args.cct_only:
        prepare_yolo_dataset(args.subset, output)

    if not args.yolo_only:
        prepare_cct_dataset(args.subset, output)

    create_kaggle_metadata(output)

    # 显示目录大小
    total_size = 0
    for f in Path(output).rglob("*"):
        if f.is_file():
            total_size += f.stat().st_size
    print(f"\n[完成] 总大小: {total_size / (1024**3):.2f} GB")
    print(f"[完成] 输出目录: {output}")
    print(f"\n[上传] 将 {output} 目录打包为 .zip 后上传到 Kaggle Datasets")


if __name__ == "__main__":
    main()

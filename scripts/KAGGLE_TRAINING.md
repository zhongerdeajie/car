# Kaggle GPU 训练指南

> **利用 Kaggle 免费 GPU (P100, 30小时/周, 单次12小时) 训练 v2.0 模型**
> 支持断点续传、全量数据 (270K+)、自动恢复

## 硬件配置

| 项目 | 规格 |
|------|------|
| GPU | NVIDIA P100 (16GB VRAM) |
| CPU | 4核 |
| RAM | 13GB |
| 训练时间 | 12小时/会话 |
| 每周额度 | 30小时 |

## 快速开始

### 方式一：直接上传 Notebook（推荐）

1. 打开 [Kaggle](https://www.kaggle.com/code) → **New Notebook**
2. 选择 **GPU (P100)** 加速器
3. 在右侧 **Data** 添加 CCPD 数据集
4. 将 `scripts/kaggle_notebook.ipynb` 全部 Cell 复制到 Kaggle Notebook
5. 点击 **Run All**

### 方式二：上传数据集 + 脚本

```bash
# 1. 准备数据集
python scripts/kaggle_prepare_dataset.py --subset 50000

# 2. 打包为 zip
zip -r kaggle_data.zip kaggle_data/

# 3. 在 Kaggle 新建 Dataset，上传 kaggle_data.zip
```

## 断点续传机制

Kaggle 每次最多运行 12 小时。v2.0 训练脚本支持完整断点续传：

### YOLO 续训

```python
# 第二次运行时修改：
train_yolo(resume=True)  # 自动从 last.pt 恢复
```

### CCT 续训

```python
# 记录上次最后 epoch，第二次运行：
RESUME_FROM = 30        # 上次训练到的 epoch
train_cct(resume=True, resume_epoch=RESUME_FROM)
```

### 断点文件说明

| 文件 | 说明 |
|------|------|
| `*.weights.h5` | 每 5 epoch 保存的权重断点 |
| `*_best.keras` | 验证集最优的完整模型 |
| `*_final.keras` | 训练结束的完整模型 |
| `*_history.csv` | 训练历史（支持追加） |

## 训练策略

### 时间规划（每周 30 小时）

| 会话 | 时间 | YOLO Epochs | CCT Epochs | 说明 |
|------|------|-------------|------------|------|
| 第1次 | 12h | 1-50 | - | YOLO 全量训练 (260K) |
| 第2次 | 12h | - | 1-50 | CCT 全量训练 (270K) |
| 第3次 | 6h | - | 微调 | CCT 微调 + 验证 |

### 数据规模选择

| 子集 | 训练时间 | 预期效果 | 推荐用途 |
|------|---------|---------|---------|
| 5K | 0.5h | 演示级 | 调试脚本 |
| 50K | 2-3h | 入门级 | 快速验证 |
| 270K | 8-12h | 生产级 | 最终模型 |

### 批次大小选择

| GPU | Batch Size | Epoch Time |
|-----|-----------|------------|
| P100 (16GB) | 32 | ~140s/epoch (CCT 5K) |
| P100 (16GB) | 64 | ~90s/epoch (CCT 5K) |
| CPU (无GPU) | 8 | ~140s/epoch (CCT 5K) |

## 脚本说明

| 脚本 | 用途 |
|------|------|
| `kaggle_prepare_dataset.py` | 打包项目数据为 Kaggle 格式 |
| `kaggle_train_yolo.py` | YOLO 训练（本地/云端通用） |
| `kaggle_train_cct.py` | CCT 训练（本地/云端通用） |
| `kaggle_notebook.ipynb` | Kaggle Notebook 一键运行 |

### 本地预训练命令

```bash
# YOLO - 全量数据
python scripts/kaggle_train_yolo.py \
    --data datasets/yolo_mixed_ccpd_subset/dataset.yaml \
    --epochs 50 --batch 32 --imgsz 640 \
    --project runs/detect --name yolo_v3_kaggle

# CCT - 全量数据
python scripts/kaggle_train_cct.py \
    --train-csv datasets/processed_v3/train_annotations.csv \
    --val-csv datasets/processed_v3/val_annotations.csv \
    --img-dir datasets/processed_v3 \
    --epochs 100 --batch-size 32 --grad-accum 2 \
    --output-dir models/cct_v3_kaggle --model-name cct_v3_kaggle

# CCT - 断点续传
python scripts/kaggle_train_cct.py --resume --epochs 100
```

### Kaggle 上训练命令

```bash
# 在 Kaggle Notebook 的 Cell 中运行
# Cell 1: 安装依赖
!pip install -q ultralytics tensorflow opencv-python-headless

# Cell 2: YOLO 训练
train_yolo(resume=False)

# Cell 3: CCT 训练（首次）
train_cct(resume=False, subset_size=0)  # 0=全量

# Cell 4: 导出模型
# (自动在 notebook 中)
```

## 预期训练结果

### YOLO V3 v2.0 (全量 260K)

| Epoch | mAP50 | mAP50-95 | 时间 |
|-------|-------|----------|------|
| 10 | ~0.985 | ~0.55 | ~1.5h |
| 25 | ~0.995 | ~0.65 | ~3.5h |
| 50 | ~0.997 | ~0.70 | ~7h |

### CCT V3 v2.0 (全量 270K)

| Epoch | Top-1 Acc | Top-3 Acc | 时间 |
|-------|-----------|-----------|------|
| 10 | ~0.75 | ~0.88 | ~3h |
| 30 | ~0.92 | ~0.97 | ~8h |
| 50 | ~0.95 | ~0.98 | ~12h |
| 100 | ~0.97 | ~0.99 | ~24h |

> 注：CCT 的 plate-level 准确率（7字符全对）约为 top-1 的 85-90%，
> 经过 LM 语言模型纠错后可提升到 99%+。

## 注意事项

1. **Kaggle 数据集大小限制 20GB** — 如果全量数据太大，使用 `--subset 50000` 创建 50K 子集
2. **会话限制 12 小时** — 使用断点续传机制，每次 50 epochs 自动保存
3. **GPU 显存 16GB** — CCT batch=32 刚好 fit，YOLO batch=32 无压力
4. **下载模型** — 训练结束后从 Kaggle Notebook Output 下载 `models_output/`

# 基于深度学习的车牌识别系统

## 项目概述

本项目是一个完整的车牌识别系统，采用 **YOLOv8 目标检测 + CCT (Convolutional Character Transformer) 字符识别** 的双阶段架构，支持蓝牌、黄牌、绿牌（新能源）等多种车牌类型的检测与识别。

### 核心指标

| 指标            | 数值            |
| ------------- | ------------- |
| 检测准确率 (mAP50) | 99.44%        |
| 字符识别准确率       | 98.33%        |
| 端到端响应时间       | < 500ms       |
| 支持车牌类型        | 蓝牌、黄牌、绿牌、特殊车辆 |

### 技术栈

- **前端**: React 18 + TypeScript + Vite + Ant Design + Tailwind CSS
- **后端**: FastAPI + Python 3.13
- **检测模型**: YOLOv8n (Ultralytics)
- **识别模型**: CCT V3 (CNN + Transformer + CTC)
- **训练框架**: TensorFlow + fast-plate-ocr
- **数据集**: CCPD2019 (30万+) + CCPD2020 (绿牌)

***

## 目录结构

```
车牌识别系统/
├── README.md                          # 本文件
│
├── models/                            # 训练好的模型权重（核心资产）
│   ├── ccpd2019_detector/             # YOLOv8 蓝牌/黄牌检测器 (V3)
│   │   ├── weights/
│   │   │   ├── best.pt                # 最优权重 (23.8MB, 260K训练)
│   │   │   ├── last.pt                # 最新权重
│   │   │   └── epoch0.pt              # 第0轮权重
│   │   ├── results.csv                # 训练结果日志
│   │   ├── args.yaml                  # 训练参数配置
│   │   ├── train_batch0.jpg           # 训练批次可视化
│   │   ├── train_batch1.jpg
│   │   ├── train_batch2.jpg
│   │   └── labels.jpg                 # 标签分布图
│   ├── yolo_plate_detector/           # 绿牌专用检测器
│   │   ├── ccpd2020_green_detector/   # 第1轮训练
│   │   ├── ccpd2020_green_detector-2/ # 第2轮训练
│   │   ├── ccpd2020_green_detector-3/ # 第3轮训练
│   │   └── ccpd2020_green_detector-4/ # 第4轮训练（最优）
│   │       ├── weights/
│   │   │   │   ├── best.pt            # 绿牌检测最优权重
│   │   │   │   └── last.pt
│   │   │   ├── results.csv
│   │   │   └── args.yaml
│   │   ├── yolo_mixed_detector/           # 混合检测器（全量数据）
│   │   │   └── train/
│   │   │   │   ├── args.yaml
│   │   │   │   ├── labels.jpg
│   │   │   │   └── train_batch*.jpg
│   │   ├── yolo_mixed_detector_fast/      # 快速训练版本（30K子集）
│   │   │   └── train/
│   │   │   │   ├── weights/
│   │   │   │   │   ├── best.pt
│   │   │   │   │   └── last.pt
│   │   │   │   ├── results.csv
│   │   │   │   ├── results.png            # 训练曲线图
│   │   │   │   ├── confusion_matrix.png   # 混淆矩阵
│   │   │   │   ├── BoxPR_curve.png        # PR曲线
│   │   │   │   ├── val_batch*_pred.jpg    # 验证预测可视化
│   │   │   │   └── val_batch*_labels.jpg  # 验证标签可视化
│   ├── cct_mixed_recognizer/          # CCT V3 字符识别模型
│   │   ├── saved_model.pb             # TensorFlow SavedModel 主文件
│   │   ├── fingerprint.pb             # 模型指纹
│   │   └── variables/                 # 模型变量
│   │       ├── variables.index
│   │       └── variables.data-00000-of-00001
│   └── yolo_ultralytics/
│       └── Arial.ttf                  # YOLO 可视化字体
│
├── plate-vision-dashboard/            # 应用系统（FastAPI + React）
│   ├── backend/                       # 后端服务
│   │   ├── server.py                  # 主服务入口（加载双YOLO + CCT）
│   │   ├── main.py                    # 备用入口
│   │   ├── requirements.txt           # Python 依赖清单
│   │   ├── .env.example               # 环境变量模板
│   │   ├── .gitignore
│   │   ├── api/                       # RESTful API 路由
│   │   │   ├── __init__.py
│   │   │   ├── dataset.py             # 数据集管理接口
│   │   │   ├── model.py               # 模型管理接口
│   │   │   └── training.py            # 训练任务接口
│   │   ├── services/                  # 业务逻辑层
│   │   │   ├── __init__.py
│   │   │   ├── dataset_service.py
│   │   │   ├── model_service.py
│   │   │   └── training_service.py
│   │   ├── core/                      # 核心配置
│   │   │   └── config.py
│   │   └── models/                    # 数据模型
│   │       └── schemas.py
│   └── frontend/                      # React 前端
│       ├── index.html                 # Vite 入口 HTML
│       ├── package.json               # Node.js 依赖
│       ├── package-lock.json          # 依赖锁定
│       ├── vite.config.ts             # Vite 构建配置
│       ├── tsconfig.json              # TypeScript 配置
│       ├── tsconfig.app.json          # 应用 TS 配置
│       ├── tsconfig.node.json         # Node TS 配置
│       ├── tailwind.config.js         # Tailwind CSS 配置
│       ├── postcss.config.js          # PostCSS 配置
│       └── src/
│           ├── main.tsx               # React 应用入口
│           ├── App.tsx                # 路由配置
│           ├── index.css              # 全局样式
│           ├── vite-env.d.ts          # Vite 类型声明
│           └── pages/
│               └── InferencePage.tsx  # 识别页面（单图/批量/历史）
│
├── fast-plate-ocr/                    # 算法训练库（Python Package）
│   ├── pyproject.toml                 # 包配置（版本 1.1.0）
│   ├── .gitignore
│   ├── config/
│   │   └── chinese_plate_config.yaml  # 中文字符集配置
│   ├── models/
│   │   └── cct_xs_v2.yaml             # CCT 模型架构配置
│   ├── prepare_ccpd_v2.py             # CCPD 数据集预处理脚本
│   ├── train_chinese_plate.py         # 早期训练脚本（已废弃）
│   ├── fine_tune_frozen.py            # 冻结层微调脚本
│   └── fast_plate_ocr/                # 核心源码包
│       ├── __init__.py
│       ├── core/                      # 核心处理
│       │   ├── __init__.py
│       │   ├── process.py             # 图像处理
│       │   ├── utils.py               # 工具函数
│       │   └── types.py               # 类型定义
│       ├── cli/                       # 命令行工具
│       │   ├── __init__.py
│       │   ├── cli.py                 # CLI 入口
│       │   ├── train.py               # 训练入口
│       │   ├── export.py              # 模型导出
│       │   ├── valid.py               # 验证评估
│       │   ├── utils.py               # CLI 工具
│       │   ├── dataset_stats.py       # 数据集统计
│       │   ├── validate_dataset.py    # 数据集验证
│       │   ├── visualize_predictions.py
│       │   └── visualize_augmentation.py
│       ├── inference/                 # 推理引擎
│       │   ├── __init__.py
│       │   ├── plate_recognizer.py    # 车牌识别器
│       │   ├── hub.py                 # 模型 Hub
│       │   └── config.py              # 推理配置
│       └── train/                     # 训练模块
│           ├── __init__.py
│           ├── data/                  # 数据处理
│           │   ├── __init__.py
│           │   ├── dataset.py         # 数据集定义
│           │   ├── annotations.py     # 标注处理
│           │   └── augmentation.py    # 数据增强
│           ├── model/                 # 模型定义
│           │   ├── __init__.py
│           │   ├── model_builders.py  # 模型构建器
│           │   ├── model_schema.py    # 模型结构
│           │   ├── config.py          # 模型配置
│           │   ├── layers.py          # 自定义层
│           │   ├── loss.py            # 损失函数
│           │   └── metric.py          # 评估指标
│           └── utilities/             # 工具函数
│               ├── __init__.py
│               ├── utils.py
│               └── backend_utils.py
│
├── scripts/                           # 训练与数据处理脚本
│   ├── step1_prepare_yolo_mixed.py    # Step1: YOLO 数据准备
│   ├── step2_train_yolo_mixed.py      # Step2: YOLO 训练（全量）
│   ├── step2_train_yolo_mixed_fast.py # Step2: YOLO 快速训练
│   ├── step2_fast_run.py              # Step2: YOLO 30K子集快速训练
│   ├── step3_merge_cct_data.py        # Step3: CCT 数据合并
│   ├── step4_train_cct_mixed.py       # Step4: CCT 混合训练
│   ├── rebuild_mixed_csv.py           # 重建混合训练 CSV
│   ├── export_cct_model.py            # 导出 CCT 模型 V1
│   ├── export_cct_model_v2.py         # 导出 CCT 模型 V2
│   ├── export_cct_model_v3.py         # 导出 CCT 模型 V3
│   ├── export_cct_model_v4.py         # 导出 CCT 模型 V4（最终版）
│   ├── fix_labels.py                  # 标签修复工具
│   ├── fix_labels_v2.py               # 标签修复 V2
│   ├── fix_labels_fast.py             # 快速标签修复
│   ├── fix_mixed_csv_paths.py         # CSV 路径修复
│   ├── fix_mixed_csv_v2.py            # CSV 路径修复 V2
│   ├── fix_csv_relative_paths.py      # CSV 相对路径修复
│   ├── count_data.py                  # 数据统计
│   ├── check_paths.py                 # 路径检查
│   ├── test_api.py                    # API 测试
│   └── test_api_v2.py                 # API 测试 V2
│
├── datasets/                          # 数据集（Git 忽略）
│   ├── CCPD2019/                      # CCPD2019 原始数据集
│   │   └── ccpd_np/                   # 南京车牌子集
│   │       ├── *.jpg                  # 原始图片（文件名含标注信息）
│   │       ├── LICENSE
│   │       └── README.md
│   ├── CCPD2020/                      # CCPD2020 绿牌数据集
│   │   └── CCPD2020/
│   │       └── ccpd_green/
│   │           ├── train/             # 训练集
│   │           └── val/               # 验证集
│   ├── yolo_mixed_ccpd_subset/        # YOLO 格式训练数据
│   │   └── labels/
│   │       └── val.cache              # YOLO 缓存文件
│   ├── processed_v3/                  # CCT 处理后数据 V3
│   │   ├── train_annotations.csv      # 训练标注
│   │   └── val_annotations.csv        # 验证标注
│   └── ccpd_annotate.py              # CCPD 标注工具
│
└── .ai-memory/                        # AI 会话记忆（无需关注）
    ├── context-summary.md
    ├── index.json
    ├── session-001.md
    ├── session-002.md
    ├── session-003.md
    └── checkpoints/
        └── checkpoint-001.md
```

***

## 技术实现详解

### 1. 系统架构

```
┌─────────────────────────────────────────────────────────────┐
│                        用户交互层                             │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────────────┐  │
│  │  单图识别    │  │  批量识别    │  │  历史记录/Excel导出  │  │
│  └──────┬──────┘  └──────┬──────┘  └──────────┬──────────┘  │
└─────────┼────────────────┼────────────────────┼─────────────┘
          │                │                    │
          └────────────────┴────────────────────┘
                             │
                    ┌────────▼────────┐
                    │   React 前端     │
                    │  (端口 3001)     │
                    └────────┬────────┘
                             │ HTTP/REST
                    ┌────────▼────────┐
                    │  FastAPI 后端    │
                    │  (端口 8002)     │
                    └────────┬────────┘
                             │
          ┌──────────────────┼──────────────────┐
          │                  │                  │
   ┌──────▼──────┐  ┌───────▼───────┐  ┌──────▼──────┐
   │ YOLOv8 V3   │  │ YOLOv8 绿牌    │  │  CCT V3     │
   │ 蓝牌检测器   │  │  检测器        │  │ 字符识别     │
   │ (260K训练)  │  │ (CCPD2020)    │  │ (81K混合)   │
   └──────┬──────┘  └───────┬───────┘  └──────┬──────┘
          │                  │                  │
          └──────────────────┼──────────────────┘
                             │
                    ┌────────▼────────┐
                    │   NMS 合并去重   │
                    │  (IoU=0.2)      │
                    └────────┬────────┘
                             │
                    ┌────────▼────────┐
                    │  车牌类型分类    │
                    │  (HSV色彩空间)   │
                    └─────────────────┘
```

### 2. YOLOv8 目标检测

#### 2.1 双模型并行检测策略

为解决蓝牌和绿牌特征差异大的问题，采用**双 YOLO 模型并行检测**：

| 模型           | 训练数据            | 用途      | 输入尺寸    | 训练轮次      |
| ------------ | --------------- | ------- | ------- | --------- |
| YOLOv8 V3    | CCPD2019 (260K) | 蓝牌/黄牌检测 | 160x160 | 10 epochs |
| YOLOv8 Green | CCPD2020 (绿牌)   | 新能源绿牌检测 | 640x640 | 4轮迭代      |

#### 2.2 NMS 合并算法

```python
# 1. 双YOLO并行推理
v3_results = yolo_v3(image)      # 检测蓝牌
green_results = yolo_green(image) # 检测绿牌

# 2. 置信度过滤 (conf >= 0.15)
all_detections = filter_confidence(all_raw, threshold=0.15)

# 3. 按置信度排序，NMS去重 (IoU > 0.2 视为重复)
merged = nms_merge(all_detections, iou_threshold=0.2)
```

#### 2.3 训练优化

- **数据采样**：从 260K 全量数据中随机抽取 30K 子集，训练时间从 10 天缩短至 3 小时
- **输入尺寸**：从 640 降至 160，加速推理
- **Batch Size**：64（CPU 训练优化）
- **JPEG 头解析**：替代 PIL 逐张解码，数据处理速度提升 100 倍

### 3. CCT 字符识别

#### 3.1 模型架构

**CCT (Convolutional Character Transformer)** 是一种结合 CNN 特征提取和 Transformer 序列建模的 OCR 架构：

```
输入图像 (128x64 RGB)
    │
    ▼
┌─────────────────┐
│  CNN 骨干网络    │  ← ResNet-like 特征提取
│  (多层卷积)      │
└────────┬────────┘
         │ 特征图 (H/4 x W/4 x C)
         ▼
┌─────────────────┐
│ Transformer 编码器│  ← 自注意力机制捕获字符间关系
│ (多头注意力)      │
└────────┬────────┘
         │ 序列特征 (T x D)
         ▼
┌─────────────────┐
│  CTC 解码器      │  ← 序列到序列映射，无需字符级对齐
│ (全连接 + Softmax)│
└────────┬────────┘
         │ 概率分布 (T x 75)
         ▼
    贪心解码 → 车牌字符串
```

#### 3.2 字符集配置

```yaml
# chinese_plate_config.yaml
max_plate_slots: 9
alphabet: '_0123456789ABCDEFGHJKLMNPQRSTUVWXYZ京沪粤渝冀鲁豫云辽黑湘皖闽赣苏浙川鄂桂陕甘青宁新蒙藏吉贵晋琼津警学港澳挂使领试超'
pad_char: '_'
img_height: 64
img_width: 128
image_color_mode: rgb
```

- **字符集大小**：75 类（含填充符 `_`）
- **支持字符**：数字 0-9、大写字母（除 I、O）、31 个省级行政区简称、特殊车辆标识
- **最大长度**：9 个字符位置（含填充）

#### 3.3 混合训练策略

为提升绿牌识别率，采用 **CCPD2019 + CCPD2020 混合训练**：

| 数据集      | 样本数       | 车牌类型    | 用途        |
| -------- | --------- | ------- | --------- |
| CCPD2019 | 72K       | 蓝牌/黄牌   | 基础识别能力    |
| CCPD2020 | 9.7K      | 绿牌（新能源） | 绿牌特征学习    |
| **混合总计** | **81.7K** | **全类型** | **V3 模型** |

### 4. 车牌类型与颜色分类

#### 4.1 类型判断逻辑

```python
# 基于车牌首字符判断
province_chars = "京沪粤渝冀鲁豫云辽黑湘皖闽赣苏浙川鄂桂陕甘青宁新蒙藏吉贵晋琼津"
special_chars = "警学挂使领试超"
hkmc_chars = "港澳"

if first_char in province_chars:
    if len(plate) >= 8 and plate[1] in "ABCDEF":
        return "新能源"  # 绿牌特征
    else:
        return "普通车"   # 蓝牌/黄牌
elif first_char in special_chars:
    return "特殊车辆"
elif first_char in hkmc_chars:
    return "出入境"
```

#### 4.2 颜色判断（HSV 色彩空间）

```python
# 提取车牌中间 60% 区域，避免边缘噪声
roi = plate_image[20%:80%, 10%:90%]
hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

# 定义颜色范围
blue_mask  = cv2.inRange(hsv, (100, 80, 80), (124, 255, 255))  # 蓝牌
yellow_mask = cv2.inRange(hsv, (20, 80, 80), (40, 255, 255))   # 黄牌
green_mask = cv2.inRange(hsv, (35, 50, 50), (85, 255, 255))    # 绿牌

# 取占比最高的颜色（阈值 15%）
```

### 5. 前端实现

#### 5.1 技术选型

| 技术           | 用途       |
| ------------ | -------- |
| React 18     | UI 框架    |
| TypeScript   | 类型安全     |
| Vite         | 构建工具     |
| Ant Design   | UI 组件库   |
| Tailwind CSS | 原子化样式    |
| xlsx         | Excel 导出 |

#### 5.2 核心功能

- **单图识别**：拖拽/点击上传，Canvas 绘制检测框，显示车牌号、置信度、颜色
- **批量识别**：多文件上传，网格展示结果，进度条显示
- **历史记录**：LocalStorage 持久化，支持 Excel 导出（含原始文件名）
- **响应式布局**：适配桌面端和移动端

#### 5.3 Canvas 可视化

```typescript
// 检测框绘制
detections.forEach((det, i) => {
  const colors = ['#00ff88', '#00bfff', '#ff6b6b', '#ffd93d']
  const bc = colors[i % 4]
  ctx.strokeStyle = bc
  ctx.lineWidth = 3
  ctx.strokeRect(x1, y1, x2 - x1, y2 - y1)
  
  // 标签绘制（车牌号 | 置信度 | 颜色）
  const label = `${det.plate_number} | ${(det.confidence * 100).toFixed(1)}% | ${det.plate_color}`
  ctx.fillStyle = `${bc}e6`
  ctx.fillRect(x1, y1 - labelHeight, labelWidth, labelHeight)
})
```

### 6. 后端 API

#### 6.1 接口列表

| 方法   | 路径                   | 功能            |
| ---- | -------------------- | ------------- |
| GET  | `/health`            | 健康检查，返回模型加载状态 |
| POST | `/api/model/predict` | 车牌识别（单图）      |

#### 6.2 请求/响应格式

**请求**：

```http
POST /api/model/predict
Content-Type: multipart/form-data

file: <图片文件>
```

**响应**：

```json
{
  "success": true,
  "result": {
    "filename": "test.jpg",
    "image_width": 1920,
    "image_height": 1080,
    "detections": [
      {
        "x1": 352, "y1": 516, "x2": 448, "y2": 547,
        "confidence": 0.8236,
        "plate_number": "皖AUE059",
        "plate_type": "普通车",
        "plate_color": "蓝牌",
        "source": "v3"
      }
    ],
    "plate_count": 1,
    "model_info": {
      "detector": "双YOLO(V3蓝牌+绿牌检测器) + NMS合并",
      "recognizer": "CCT V3 - 自训练 (98.33%准确率)"
    }
  }
}
```

***

## 快速开始

### 环境要求

- Python 3.10 - 3.12（推荐 3.11）
- Node.js 18+
- CUDA 11.8+（可选，CPU 亦可运行）

### 1. 克隆项目

```bash
git clone <repository-url>
cd 车牌识别系统
```

### 2. 安装 Python 依赖

```bash
# 创建虚拟环境
python -m venv venv
source venv/bin/activate  # Linux/Mac
# 或 venv\Scripts\activate  # Windows

# 安装依赖
pip install -r plate-vision-dashboard/backend/requirements.txt
pip install -e fast-plate-ocr/
```

### 3. 安装前端依赖

```bash
cd plate-vision-dashboard/frontend
npm install
```

### 4. 启动服务

**终端 1 - 启动后端**：

```bash
cd plate-vision-dashboard/backend
python server.py
# 服务运行在 http://localhost:8002
```

**终端 2 - 启动前端**：

```bash
cd plate-vision-dashboard/frontend
npm run dev
# 前端运行在 http://localhost:3001
```

### 5. 访问系统

打开浏览器访问 <http://localhost:3001>

***

## 模型训练

### 训练流程

```bash
# Step 1: 准备 YOLO 训练数据
python scripts/step1_prepare_yolo_mixed.py

# Step 2: 训练 YOLO 检测器
python scripts/step2_fast_run.py

# Step 3: 合并 CCT 训练数据
python scripts/step3_merge_cct_data.py

# Step 4: 训练 CCT 识别模型
python scripts/step4_train_cct_mixed.py

# Step 5: 导出模型
python scripts/export_cct_model_v4.py
```

### 训练配置

| 参数         | YOLO 检测       | CCT 识别      |
| ---------- | ------------- | ----------- |
| 模型架构       | YOLOv8n       | CCT XS V1   |
| 输入尺寸       | 160x160       | 128x64      |
| Batch Size | 64            | 16          |
| 学习率        | 0.01 (Cosine) | 0.0005      |
| 优化器        | AdamW         | AdamW       |
| 训练轮次       | 10            | 10-30       |
| 数据增强       | Mosaic, Flip  | 亮度, 对比度, 模糊 |

***

## 项目团队

| 角色   | 姓名  | 职责                       |
| ---- | --- | ------------------------ |
| 项目经理 | 王子杭 | 敏捷开发、进度管理、里程碑规划          |
| 产品经理 | 李政锐 | 竞品分析、用户体验设计、需求文档         |
| 技术经理 | 毛剑涛 | 技术选型、系统架构、代码审查           |
| 后端开发 | 郭超杰 | 数据处理、模型训练、API 开发         |
| 前端开发 | 陈茶  | React 界面、Canvas 可视化、性能优化 |
| 算法测试 | 张轩  | 评估体系、数据增强实验、自动化测试        |

***

## 许可证

本项目基于 MIT 许可证开源，模型训练数据来源于公开的 CCPD 数据集。

## 致谢

- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)
- [fast-plate-ocr](https://github.com/ankandrew/fast-plate-ocr)
- [CCPD 数据集](https://github.com/detectRecog/CCPD)

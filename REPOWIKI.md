# 车牌识别系统

> 基于 YOLOv8 目标检测 + CCT 字符识别的双阶段深度学习车牌检测与识别系统，支持蓝牌、黄牌、绿牌/新能源及特殊车辆，端到端识别准确率 98.33%。

## 用途与范围

本项目是一个完整的车牌识别解决方案，采用**检测—识别两阶段架构**：先通过 YOLOv8 模型定位图像中的车牌区域，再利用自训练的 CCT V3 卷积字符变换模型对裁剪区域进行字符序列解码。系统涵盖从数据预处理、模型训练、评估到部署推理的全链路能力，并提供基于 Web 的可视化操作平台。

核心价值在于解决了传统车牌 OCR 系统在**多类型车牌混合场景**下的泛化难题。常规方案通常只能处理单色车牌（蓝牌），或依赖第三方 OCR API 而无法定制；本项目通过双 YOLO 并行检测 + 混合数据集训练 CCT 模型，统一适配蓝牌、黄牌、绿牌/新能源、警军港澳等特殊车牌格式，并在 CPU 环境下实现 < 500ms 的端到端推理。

目标用户包括智能交通系统开发者、安防监控集成商，以及需要私有化部署车牌识别能力的中小型企业。系统提供 React + FastAPI 的现代化 Web 界面，支持单图识别、批量识别、历史记录管理和 Excel 导出，兼顾技术研究和生产落地的双重需求。

## 技术栈

| 类别 | 技术 | 用途 |
|------|------|------|
| 语言（前端） | TypeScript 5.6 | React 界面开发，类型安全 |
| 语言（后端） | Python 3.13 | 模型推理、API 服务 |
| 框架（前端） | React 18 + Vite 6 | 用户界面构建与开发服务 |
| 框架（后端） | FastAPI + Uvicorn | RESTful API 服务 |
| 检测模型 | YOLOv8n | 车牌区域目标检测 |
| 识别模型 | CCT V3 | 卷积字符变换 OCR |
| 训练框架 | TensorFlow + Keras 3 | CCT 模型训练 |
| 推理加速 | ONNX Runtime | 车牌识别推理引擎（可选） |
| 图像处理 | OpenCV | 颜色空间分析、图像预处理 |
| 数据增强 | Albumentations | 训练数据增广 |
| UI 组件库 | Ant Design 5 | 前端组件体系 |
| CSS 框架 | Tailwind CSS 3 | 原子化样式 |
| 状态管理 | Zustand 5 | 前端轻量状态管理 |
| 图表 | ECharts 5 | 训练曲线可视化 |
| 导出 | xlsx | Excel 导出功能 |
| 数据管理 | pandas, NumPy | 数据集标注与数值计算 |
| 构建工具（Python） | hatchling | Python 包构建 |
| 包管理（前端） | npm | Node.js 依赖管理 |
| 代码质量 | ruff, mypy, pylint | Python 代码检查 |

## 仓库结构

```mermaid
graph TD
    Root["车牌识别系统/"]
    Root --> Models["models/ - 训练好的模型权重"]
    Root --> FPO["fast-plate-ocr/ - 算法训练与推理库"]
    Root --> Dashboard["plate-vision-dashboard/ - Web 应用系统"]
    Root --> Scripts["scripts/ - 训练流程脚本"]
    Root --> Datasets["datasets/ - 数据集"]
    Root --> Readme["README.md"]

    Models --> M1["ccpd2019_detector/ - YOLOv8 V3 蓝黄牌检测器"]
    Models --> M2["yolo_plate_detector/ - 绿牌专用检测器"]
    Models --> M3["yolo_mixed_detector/ - 混合训练检测器"]
    Models --> M4["cct_mixed_recognizer/ - CCT V3 字符识别模型"]

    FPO --> FPO_Core["core/ - 图像处理、类型定义"]
    FPO --> FPO_CLI["cli/ - 命令行工具"]
    FPO --> FPO_Infer["inference/ - ONNX 推理引擎"]
    FPO --> FPO_Train["train/ - 训练模块"]
    FPO --> FPO_Config["config/ - 字符集与模型配置"]

    Dashboard --> DB["backend/ - FastAPI 后端"]
    Dashboard --> DF["frontend/ - React 前端"]

    DB --> DB_API["api/ - RESTful 路由"]
    DB --> DB_Srv["services/ - 业务逻辑"]
    DB --> DB_Core["core/ - 配置管理"]
    DB --> DB_Models["models/ - Pydantic 数据模型"]

    DF --> DF_Src["src/ - 源码"]
    DF --> DF_Config["构建与样式配置"]
```

## 核心系统概览

```mermaid
graph LR
    User["用户浏览器"] --> Frontend["React 前端 :3001"]
    Frontend --> Backend["FastAPI 后端 :8002"]
    Backend --> YOLOV3["YOLOv8 V3 蓝牌检测器"]
    Backend --> YOLOGreen["YOLOv8 绿牌检测器"]
    Backend --> CCT["CCT V3 字符识别模型"]
    YOLOV3 --> NMS["NMS 合并去重"]
    YOLOGreen --> NMS
    NMS --> CCT
    CCT --> Classifier["车牌类型+颜色分类"]
    Classifier --> Backend
    Backend --> Frontend
    Frontend --> User
```


## 设计理念与关键决策

### 核心理念

传统车牌识别通常依赖全连接 CNN + CTC 的端到端方案，将检测与识别耦合在同一网络中，导致模型臃肿且难以针对特定车牌类型进行优化。本系统采用**分离式两阶段架构**，将目标检测与字符识别解耦：YOLO 专注区域定位的鲁棒性，CCT 专注字符序列建模的精度。这种分离允许针对绿牌、黄牌等不同颜色/尺寸的车牌独立优化检测器，同时在字符识别层共享统一的混合数据集训练策略，实现全类型的覆盖。

第二个关键洞察在于**数据混合训练的价值**。CCPD2019 以蓝牌为主（约 72K），CCPD2020 以绿牌为主（约 9.7K）。若仅用 CCPD2019 训练识别模型，绿牌识别率极低；若仅用绿牌数据训练，则丢失蓝牌泛化能力。本项目将两者合并为 81K 的混合数据集，并在训练中随机采样，使单一 CCT 模型同时胜任三种车牌类型的字符识别。

### 关键技术决策

| 决策 | 选择 | 替代方案 | 理由 |
|------|------|----------|------|
| 检测架构 | YOLOv8n × 2（双模型并行） | 单 YOLO 多类别、Faster R-CNN | 蓝牌与绿牌特征差异大（颜色、尺寸、字符排列），单模型难以同时泛化；双模型可独立调优，NMS 合并保证端到端推理 |
| 识别架构 | CCT XS V1 | CRNN、ViT、Tesseract LSTM | CCT 以轻量 CNN 提取局部特征 + Transformer 建模字符间依赖，比纯 CRNN 精度更高，比 ViT 参数量更少且对车牌尺寸更友好 |
| 损失函数 | 分类交叉熵（CCE） | CTC Loss | 本项目将车牌识别建模为固定 9 位的分类问题（含填充符），CE 训练更稳定；CTC 虽无需对齐但在固定长度场景无优势 |
| YOLO 输入尺寸 | 160×160 | 640×640 | 为加速 CPU 推理将分辨率降至 160，同时减少显存占用；车牌在画面中通常占比足够大，160 分辨率足够检测 |
| 训练数据策略 | 30K 抽样 + 全量 | 直接全量 260K 训练 | 从 260K 中抽样 30K 子集训练，将训练时间从 10 天缩短至 3 小时，同时保持 99.44% mAP50 |
| CCT 数据格式 | JPEG 二进制头解析 | PIL 逐张解码 | 直接解析 JPEG 二进制头读取图像尺寸，避免完整解码，数据处理速度提升约 100 倍 |
| 前端状态管理 | Zustand | Redux, Context API | 本系统状态结构简单（识别结果列表、历史记录），Zustand 的极简 API 和零样板代码比 Redux 更合适 |
| 模型部署格式 | TensorFlow SavedModel | ONNX | SavedModel 直接与 training 流程兼容，无需额外转换；ONNX 作为可选优化路径，用于 GPU 加速场景 |

### 架构原则

- **检测与识别解耦**：YOLO 仅负责定位，CCT 仅负责识别。两者通过标准化的裁剪区域传递，任一模块可独立升级或替换而不影响另一方。
- **颜色感知分类**：车牌类型分类不依赖文字规则（如"省份简称→普通车"），而是结合文本启发式规则与 HSV 色彩空间像素统计，确保在文字识别错误时仍有颜色兜底。
- **NMS 置信度优先合并**：双 YOLO 检测结果按置信度降序排列后进行 IoU 去重（阈值 0.2），确保高置信度检测优先保留，避免遮挡场景下的漏检。
- **前端无状态推理**：所有推理计算发生在后端，前端仅负责图像上传、结果展示和 LocalStorage 历史持久化。Canvas 可视化在后端返回检测框坐标后纯前端绘制，不增加服务端负载。

---

## 模块清单

| 模块 | 路径 | 职责 | 关键依赖 |
|------|------|------|----------|
| fast-plate-ocr core | `fast-plate-ocr/fast_plate_ocr/core/` | 图像读取、resize、预处理、后处理 | OpenCV, NumPy |
| fast-plate-ocr train | `fast-plate-ocr/fast_plate_ocr/train/` | CCT 模型训练管线：数据集、模型构建、损失函数 | Keras 3, Albumentations |
| fast-plate-ocr inference | `fast-plate-ocr/fast_plate_ocr/inference/` | ONNX 推理引擎、车牌识别器 | ONNX Runtime |
| fast-plate-ocr CLI | `fast-plate-ocr/fast_plate_ocr/cli/` | 命令行接口：训练、导出、验证、可视化 | Click |
| Dashboard Backend | `plate-vision-dashboard/backend/` | FastAPI 服务：模型加载、预测 API、数据集管理 | FastAPI, Ultralytics, TensorFlow |
| Dashboard Frontend | `plate-vision-dashboard/frontend/` | React 界面：单图/批量识别、历史管理、Excel 导出 | React, Ant Design, xlsx |
| Dashboard Services | `plate-vision-dashboard/backend/services/` | 业务逻辑：数据集统计、模型管理、训练监控 | pandas, OpenCV |
| Scripts | `scripts/` | 训练流水线：数据准备、YOLO 训练、CCT 数据合并、模型导出 | Ultralytics, TensorFlow |
| Models | `models/` | 训练完成的模型权重，生产推理资产 | — |

## 模块依赖架构

```mermaid
graph TD
    Server["server.py 主推理服务"] --> Ultralytics["ultralytics YOLO"]
    Server --> TF["TensorFlow"]
    Server --> CV["OpenCV"]
    FPO_Infer["fast-plate-ocr inference"] --> ONNX["ONNX Runtime"]
    FPO_Train["fast-plate-ocr train"] --> Keras["Keras 3 / TensorFlow"]
    FPO_Train --> Alb["Albumentations"]
    FPO_Core["fast-plate-ocr core"] --> CV["OpenCV"]
    Scripts["scripts/ 训练脚本"] --> Ultralytics
    Scripts --> FPO_Train
    Dashboard_API["backend/api/"] --> Dashboard_Srv["backend/services/"]
    Dashboard_Srv --> Config["core/config.py"]
    Dashboard_Srv --> Pandas["pandas"]
    Frontend["frontend/"] --> React["React 18"]
    Frontend --> Antd["Ant Design"]
    Frontend --> Axios["Axios"]
    Frontend --> XLSX["xlsx"]
```


---

## fast-plate-ocr 核心训练库 详细分析

<details>
<summary>相关源文件</summary>

- `fast-plate-ocr/pyproject.toml` — 包配置与依赖声明（v1.1.0）
- `fast-plate-ocr/fast_plate_ocr/train/model/model_builders.py:27` — CCT 模型构建核心函数 `_build_cct_model()`
- `fast-plate-ocr/fast_plate_ocr/train/model/model_schema.py:381` — CCTModelConfig 配置模型定义
- `fast-plate-ocr/fast_plate_ocr/train/model/layers.py` — 自定义 Keras 层实现（TransformerBlock、TokenReducer 等）
- `fast-plate-ocr/fast_plate_ocr/train/data/dataset.py:19` — PlateRecognitionPyDataset 数据集类
- `fast-plate-ocr/fast_plate_ocr/train/data/augmentation.py:13` — 默认训练数据增强 pipeline
- `fast-plate-ocr/fast_plate_ocr/train/model/loss.py` — CCE 与 Focal CCE 损失函数
- `fast-plate-ocr/fast_plate_ocr/core/process.py` — 图像预处理与后处理
- `fast-plate-ocr/config/chinese_plate_config.yaml` — 中文车牌字符集与图像参数配置
- `fast-plate-ocr/models/cct_xs_v2.yaml` — CCT XS V2 模型架构 YAML 定义

</details>

### 职责与边界

`fast-plate-ocr` 是一个独立发布的开源 Python 包（PyPI），专注于**车牌 OCR 模型的训练与推理**。此模块在系统中承担以下职责：

- **职责内**：CCT 模型架构定义与构建、Keras 训练管线、数据集加载与增强、ONNX 模型导出与推理、命令行工具（train/export/validate/visualize）
- **职责外**：YOLO 检测模型的训练（由 Ultralytics 负责）、Web 服务（由 plate-vision-dashboard 负责）、数据集准备（由 scripts/ 负责）

该包被设计为可脱离本项目独立使用——官方发布的 `cct-s-v2-global-model` 支持全球 65+ 国家车牌识别，本项目在此基础上进行自训练定制以适配中文车牌字符集。

### 内部架构

```mermaid
graph TD
    CLI["CLI 入口 cli.py"] --> TrainCmd["train.py"]
    CLI --> ExportCmd["export.py"]
    CLI --> ValidCmd["valid.py"]
    CLI --> VisCmd["visualize_predictions.py"]
    TrainCmd --> PyDataset["PlateRecognitionPyDataset"]
    TrainCmd --> BuildModel["build_model 函数"]
    PyDataset --> Annotations["annotations.py 读取CSV标注"]
    PyDataset --> Augment["augmentation.py Albumentations增强"]
    BuildModel --> CCTConfig["CCTModelConfig YAML解析"]
    BuildModel --> Layers["自定义层: TransformerBlock, TokenReducer..."]
    BuildModel --> Loss["loss.py: CCE / Focal CCE"]
    Layers --> ConvStem["卷积茎: Conv2D, CoordConv2D, MaxBlurPooling..."]
    Layers --> Transformer["Transformer: MHA + MLP + StochasticDepth"]
    Layers --> VocabProj["VocabularyProjection -> Softmax输出"]
```

### 关键接口

```yaml
# config/chinese_plate_config.yaml — 车牌字符集配置
max_plate_slots: 9
alphabet: '_0123456789ABCDEFGHJKLMNPQRSTUVWXYZ京沪粤渝冀鲁豫云辽黑湘皖闽赣苏浙川鄂桂陕甘青宁新蒙藏吉贵晋琼津警学港澳挂使领试超'
pad_char: '_'
img_height: 64
img_width: 128
keep_aspect_ratio: false
interpolation: linear
image_color_mode: rgb
```

```python
# fast_plate_ocr/train/model/model_builders.py:134 — 模型构建入口
def build_model(
    model_cfg: AnyModelConfig,
    plate_cfg: PlateConfig,
    enable_region_head: bool = False,
) -> keras.Model:
    """构建 Keras 模型，支持 CCT 架构"""
```

```python
# fast_plate_ocr/inference/plate_recognizer.py:119 — 推理识别器
class LicensePlateRecognizer:
    def run(self, source, return_confidence=False, remove_pad_char=True) -> list[PlatePrediction]:
        """运行车牌识别推理"""
    def run_one(self, source, return_confidence=False, remove_pad_char=True) -> PlatePrediction:
        """单图推理便捷接口"""
```

```python
# fast_plate_ocr/core/types.py — 核心类型定义
class PlatePrediction(BaseModel):
    plate: str              # 解码后的车牌字符串
    char_probs: Optional[np.ndarray]  # 逐字符置信度
    region: Optional[str]   # 区域预测
    region_prob: Optional[float]      # 区域置信度
```

### 数据流

```mermaid
flowchart LR
    CSV["annotations.csv"] --> DS["PlateRecognitionPyDataset"]
    DS --> |"read_and_resize_plate_image"| Img["128x64 RGB 图像"]
    DS --> |"target_transform（）"| Label["One-hot 编码 9x75"]
    Img --> Aug["Albumentations 增强"]
    Aug --> Model["CCT Keras Model"]
    Label --> Model
    Model --> |"VocabularyProjection"| Logits["Softmax 概率 9x75"]
    Logits --> Decode["argmax -> alphabet 查表"]
    Decode --> Plate["车牌字符串"]
```

---

## plate-vision-dashboard Web 应用 详细分析

<details>
<summary>相关源文件</summary>

- `plate-vision-dashboard/backend/server.py` — 主推理服务入口，双 YOLO + CCT 加载与预测
- `plate-vision-dashboard/backend/core/config.py:13` — Settings 全局配置类
- `plate-vision-dashboard/backend/models/schemas.py` — Pydantic 数据模型定义
- `plate-vision-dashboard/backend/services/dataset_service.py:15` — DatasetService 数据集管理
- `plate-vision-dashboard/frontend/src/pages/InferencePage.tsx` — 识别页面核心组件
- `plate-vision-dashboard/frontend/src/App.tsx` — React 路由配置
- `plate-vision-dashboard/frontend/src/main.tsx` — 应用入口
- `plate-vision-dashboard/frontend/package.json` — 前端依赖清单
- `plate-vision-dashboard/frontend/vite.config.ts` — Vite 构建配置
- `plate-vision-dashboard/frontend/tailwind.config.js` — Tailwind CSS 配置

</details>

### 职责与边界

`plate-vision-dashboard` 是本项目的用户交互层，提供基于 Web 的车牌识别操作界面。后端负责模型加载、推理调度和结果组装；前端负责图像上传、Canvas 可视化、历史记录管理和数据导出。

- **职责内**：HTTP API 服务、YOLO + CCT 模型加载与推理、车牌颜色与类型分类、数据集统计、单图/批量识别、历史记录持久化、Excel 导出
- **职责外**：模型训练、数据集标注格式转换、模型评估指标计算

### 系统架构

```mermaid
graph TD
    subgraph Frontend["前端 React :3001"]
        Main["main.tsx"] --> App["App.tsx"]
        App --> Infer["InferencePage.tsx"]
        Infer --> Canvas["Canvas 可视化"]
        Infer --> LocalStorage["LocalStorage 历史"]
    end

    subgraph Backend["后端 FastAPI :8002"]
        Server["server.py startup_event"]
        Server --> Health["GET /health"]
        Server --> Predict["POST /api/model/predict"]
        Predict --> DualYOLO["双 YOLO 并行检测"]
        DualYOLO --> NMS["NMS 去重合并"]
        NMS --> CCTInfer["CCT V3 SavedModel 推理"]
        CCTInfer --> Classify["classify_plate 类型+颜色"]
    end

    Infer --> |"HTTP multipart"| Predict
```

### 后端核心服务流程

```mermaid
sequenceDiagram
    participant Client as 前端浏览器
    participant Server as FastAPI server.py
    participant YOLOV3 as YOLOv8 V3 蓝牌
    participant YOLOGreen as YOLOv8 绿牌
    participant CCT as CCT V3 SavedModel
    participant Classifier as classify_plate

    Client->>Server: POST /api/model/predict multipart
    Server->>Server: cv2.imdecode 解码图片
    par 双 YOLO 并行
        Server->>YOLOV3: yolo_v3 image
        YOLOV3-->>Server: V3 检测框列表
        Server->>YOLOGreen: yolo_green image
        YOLOGreen-->>Server: 绿牌检测框列表
    end
    Server->>Server: 合并去重: conf>=0.15 过滤, IoU>0.2 NMS
    loop 每个有效检测框
        Server->>Server: cv2.resize 裁剪区域->128x64
        Server->>CCT: tf.saved_model.load -> serving_default
        CCT-->>Server: plate 概率分布 9x75
        Server->>Server: decode_plate_prediction 贪心解码
        Server->>Classifier: classify_plate text+image
        Classifier-->>Server: plate_type + plate_color
    end
    Server-->>Client: JSON {detections: [{plate_number, confidence, color, ...}]}
```

### 车牌类型与颜色分类逻辑

车牌分类采用**文本启发式 + HSV 色彩统计**的双重判定策略，分两步执行：

**第一步：类型判定**（`server.py:50-80`）。基于识别出的车牌首字符进行分类：

| 首字符类型 | 判定条件 | 结果 |
|-----------|---------|------|
| 省份简称（京沪粤...） | 车牌长度 >= 8 且第 2 位为 A-F | 新能源 |
| 省份简称（京沪粤...） | 其他情况 | 普通车 |
| 特殊车辆标识（警学挂...） | — | 特殊车辆 |
| 出入境标识（港澳） | — | 出入境 |

**第二步：颜色判定**（`server.py:82-119`）。提取车牌中间 60% 区域的 HSV 像素统计：

- 蓝色范围：H [100, 124], S [80, 255], V [80, 255]
- 黄色范围：H [20, 40], S [80, 255], V [80, 255]
- 绿色范围：H [35, 85], S [50, 255], V [50, 255]
- 阈值：占比 >= 15% 的最高颜色类别当选；若全部低于阈值，返回"未知"

### 设计决策与权衡

| 决策 | 选择 | 替代方案 | 理由 |
|------|------|----------|------|
| 后端加载方式 | 启动时预加载全部模型 | 按需懒加载 | 模型文件较大（23.8MB x 2 + CCT），按需加载会导致首次请求超时；预加载保证首次推理响应 < 500ms |
| YOLO 检测模式 | 双 YOLO 并行 + NMS | 单一多分类 YOLO | 蓝牌和绿牌在颜色、尺寸、字符排列上差异显著，双模型可独立调优置信度阈值和 NMS 策略 |
| 字符解码方式 | 贪心解码（np.argmax） | Beam Search | 9 位固定长度下，贪心解码足够准确且极快；Beam Search 的计算开销在此场景下带来的精度提升可忽略 |
| 颜色分类区域 | 车牌中间 60% 区域 | 全车牌区域 | 车牌边缘易受边框、铆钉、反光干扰；取中间区域保证了颜色特征的纯净性 |
| 前端 Canvas 绘制 | 纯前端绘制 | 后端返回标注图片 | 减少图片传输带宽；前端可根据不同检测动态着色，交互更灵活 |
| 历史记录存储 | LocalStorage | IndexedDB / 后端数据库 | 历史数据量有限（上限 100 条），LocalStorage 足够且无需后端 API 支撑 |


---

## YOLOv8 车牌检测子系统

<details>
<summary>相关源文件</summary>

- `plate-vision-dashboard/backend/server.py:123-148` — 双 YOLO 模型加载逻辑
- `plate-vision-dashboard/backend/server.py:173-197` — IoU 计算与 NMS 合并去重
- `plate-vision-dashboard/backend/server.py:211-331` — 完整预测路由
- `scripts/step1_prepare_yolo_mixed.py` — CCPD 混合数据准备
- `scripts/step2_fast_run.py` — YOLO 30K 子集快速训练
- `models/ccpd2019_detector/args.yaml` — V3 训练参数

</details>

### 问题与方法

CCPD 数据集包含多种类型的中国车牌——蓝牌、黄牌、绿牌，它们在颜色、尺寸和字符排列上差异显著。单一 YOLO 模型在处理混合场景时容易出现类别被"抑制"的现象，模型倾向于对占多数的蓝牌过拟合，导致绿牌漏检率升高。

传统方案在 YOLO 中增加类别标签（license_plate_blue, license_plate_green），使用单模型多类别训练。但在本场景中，CCPD2019 蓝牌约 260K，CCPD2020 绿牌仅约 9.7K，类别严重不均衡。

本项目的方案：采用**双 YOLO 模型并行检测 + 后处理 NMS 合并**策略：
1. YOLOv8 V3：在 CCPD2019 260K 数据上训练 10 epochs，专注蓝牌/黄牌
2. YOLOv8 Green：在 CCPD2020 绿牌数据上 4 轮迭代，专注新能源车牌
3. 推理时并行调用，按置信度合并后通过 IoU=0.2 的 NMS 去重

### 训练配置对比

| 配置项 | YOLOv8 V3 蓝黄牌 | YOLOv8 Green 绿牌 |
|--------|------------------|-------------------|
| 训练数据 | CCPD2019 260K | CCPD2020 绿牌子集 |
| 输入尺寸 | 160x160 | 640x640 |
| Batch Size | 64 | 默认 |
| Epochs | 10 | 4 轮迭代 |
| 优化器 | AdamW | AdamW |
| 学习率调度 | Cosine | 默认 |
| mAP50 | 99.44% | — |

### 设计决策与权衡

| 决策 | 选择 | 替代方案 | 理由 |
|------|------|----------|------|
| 并行架构 | 双 YOLO 模型 | 单多标签模型 | 蓝牌/绿牌样本严重不均衡，单模型易被多数类主导 |
| NMS 阈值 | IoU=0.2 | IoU=0.5 | 降低阈值去重更激进，双模型对同区域产生不同框 |
| 输入分辨率 | 160x160 | 640x640 | 车牌占画面面积大，160足够检测且推理快4倍 |
| 训练子集 | 30K 抽样 | 全量260K | 训练时间从10天降至3小时，mAP50仍达99.44% |

---

## CCT V3 字符识别子系统

<details>
<summary>相关源文件</summary>

- `fast-plate-ocr/fast_plate_ocr/train/model/model_builders.py:27` — _build_cct_model()
- `fast-plate-ocr/fast_plate_ocr/train/model/layers.py:505` — TransformerBlock
- `fast-plate-ocr/fast_plate_ocr/train/model/layers.py:324` — TokenReducer
- `fast-plate-ocr/fast_plate_ocr/train/model/layers.py:571` — PatchExtractor
- `fast-plate-ocr/fast_plate_ocr/train/model/loss.py` — CCE / Focal CCE
- `fast-plate-ocr/config/chinese_plate_config.yaml` — 75类字符集配置
- `plate-vision-dashboard/backend/server.py:27-47` — decode_plate_prediction()

</details>

### 问题与方法

车牌字符识别是经典的序列识别任务，具有以下特点：字符集包含中英文混合（75个字符类）、字符排列固定但有变化（蓝牌7位/绿牌8位/上限9位）、图像质量参差（不同光照、角度、模糊和遮挡）。

常规方案局限：
- CRNN + CTC：LSTM串行性导致效率低，75类字符集上相似字符区分能力有限
- 端到端检测+OCR：灵活性差，无法针对不同车牌独立优化

本项目方案：采用**CCT V3（Convolutional Character Transformer）**架构，建模为固定9位的多分类问题：
1. CNN卷积茎：多层卷积提取空间特征
2. Patch Tokenization：分割为非重叠块并投影为token
3. Transformer编码器：捕获字符间长距离依赖
4. TokenReducer：可学习查询令牌通过交叉注意力压缩为固定9个token
5. VocabularyProjection：Dense(75)+Softmax输出概率分布
6. 贪心解码：argmax后省略填充符得到车牌字符串

### 训练数据混合策略

| 数据集 | 样本数 | 车牌类型 | 用途 |
|--------|--------|---------|------|
| CCPD2019 | 72,000 | 蓝牌、黄牌 | 基础字符识别 |
| CCPD2020 | 9,700 | 绿牌 | 绿牌字符学习 |
| 混合总计 | 81,700 | 全类型 | CCT V3模型 |

### 数据增强策略

默认增强pipeline（augmentation.py:13-125）针对RGB图像设计：
1. 几何增强（65%）：仿射变换（平移、缩放、旋转）
2. 色彩增强：亮度/对比度、HSV偏移、色温抖动、Gamma、灰度化
3. 模糊降采样：高斯/运动模糊、降采样再放大
4. 噪声压缩：高斯/乘性/ISO噪声、JPEG压缩
5. 遮挡Dropout：随机块/像素/网格丢失
6. 形态学变换：膨胀/腐蚀

### 设计决策与权衡

| 决策 | 选择 | 替代方案 | 理由 |
|------|------|----------|------|
| 序列建模 | 固定9位分类 | CTC对齐 | 中国车牌长度明确，固定位训练更简单稳定 |
| Token归约 | TokenReducer | CLS/GAP | 每个字符学专属查询向量，比单一表示更优 |
| 规范化层 | LN/RMSNorm/DyT | 仅LN | 三种策略在不同硬件灵活选择 |
| 字符集设计 | 排除I和O | 完整26字母 | 车牌中I/O与1/0难区分且不出现 |
| 损失函数 | CCE+LabelSmoothing | Focal Loss | 75类均衡字符集CCE足够 |

### 配置与扩展点

```yaml
# config/chinese_plate_config.yaml — 可定制字符集
max_plate_slots: 9   # 修改此项可适配不同国家车牌长度
alphabet: '...'       # 修改字符集即可训练不同语言的车牌模型
img_height: 64        # 调整输入尺寸以适应不同长宽比的车牌
img_width: 128
```


---

## 训练流水线子系统

<details>
<summary>相关源文件</summary>

- `scripts/step1_prepare_yolo_mixed.py` — 阶段 1: 合并 CCPD2019 + CCPD2020 为 YOLO 格式
- `scripts/step2_fast_run.py` — 阶段 2: YOLO 30K 子集快速训练
- `scripts/step2_train_yolo_mixed.py` — 阶段 2: YOLO 全量混合训练
- `scripts/step3_merge_cct_data.py` — 阶段 3: 合并 CCT 标注 CSV
- `scripts/step4_train_cct_mixed.py` — 阶段 4: CCT 混合训练
- `scripts/export_cct_model_v4.py` — 阶段 5: 导出 TensorFlow SavedModel
- `fast-plate-ocr/fast_plate_ocr/cli/train.py` — CCT 训练 CLI
- `fast-plate-ocr/fast_plate_ocr/cli/export.py` — CCT 模型导出 CLI

</details>

### 问题与方法

训练一个支持多类型车牌的完整识别系统涉及数据格式转换（CCPD 特殊命名 -> YOLO 标注 -> CCT 标注）、多阶段模型训练（YOLO 检测 -> CCT 识别）、模型导出等多个步骤。若手动执行，流程繁琐且容易出错。

常规方案使用 YOLO 和 TensorFlow 各自的命令行工具分别训练，手动管理数据格式转换。这在本项目的复杂数据场景下极易造成路径错误和格式不匹配。

本项目的方案：设计了**5 步训练流水线**（scripts/step1-5），每步有明确的输入输出和进度跟踪（progress.json），支持断点续跑。

### 各阶段详细说明

| 阶段 | 脚本 | 输入 | 输出 | 核心操作 |
|------|------|------|------|----------|
| Step 1 | step1_prepare_yolo_mixed.py | CCPD2019 + CCPD2020 绿牌图片 | yolo_mixed_ccpd/ 目录 | 解析文件名四点坐标转YOLO格式，合并蓝黄+绿牌 |
| Step 2 | step2_fast_run.py / step2_train_yolo_mixed.py | YOLO 数据集 | runs/detect/train/ (weights, results.csv) | YOLOv8n训练检测器；fast版30K子集 |
| Step 3 | step3_merge_cct_data.py | YOLO检测裁剪的车牌 | processed_v3/ train/val CSV | 建立(image_path, plate_text)标注 |
| Step 4 | step4_train_cct_mixed.py | CSV + 裁剪图片 | trained_models/ best.keras | fast-plate-ocr训练CCT模型 |
| Step 5 | export_cct_model_v4.py | .keras模型 | models/cct_mixed_recognizer/ SavedModel | Keras -> TensorFlow SavedModel |

### 设计决策与权衡

| 决策 | 选择 | 替代方案 | 理由 |
|------|------|----------|------|
| 流水线组织 | 脚本 + progress.json | Makefile / Airflow DAG | 本地开发友好，断点续跑，无额外依赖 |
| CCPD解析 | 文件名提取坐标 | 独立标注文件 | CCPD标注编码在文件名中，解析最直接 |
| YOLO标注 | 外接矩形归一化 | 四点坐标 | YOLO仅支持轴对齐矩形 |
| 快速训练 | 30K子集 | 全量260K | 训练快80倍，mAP50全量等价 |
| 导出格式 | TensorFlow SavedModel | ONNX | 无需额外转换，直接加载推理 |

---

## 构建系统

### 构建管道

本项目为混合技术栈（Python + Node.js），不涉及传统编译打包，构建主要指模型导出和前端构建：

- **Python 端**：CCT Keras 训练 -> export_cct_model_v4.py -> TensorFlow SavedModel -> server.py 加载推理
- **前端**：TypeScript 源码 -> vite build -> dist/ 静态资源

### 构建配置

| 配置项 | 工具 | 配置位置 |
|--------|------|----------|
| Python 包构建 | hatchling | fast-plate-ocr/pyproject.toml:96-98 |
| TypeScript 编译 | tsc | frontend/tsconfig.json |
| 前端打包 | Vite | frontend/vite.config.ts |
| CSS 后处理 | PostCSS + Tailwind | postcss.config.js, tailwind.config.js |
| Python 代码检查 | ruff + mypy + pylint | fast-plate-ocr/pyproject.toml:100-196 |

---

## 测试基础设施

### 测试策略

| 测试类型 | 工具 | 覆盖范围 |
|----------|------|---------|
| Python 单元测试 | pytest + pytest-xdist | 模型构建、数据加载、损失函数 |
| API 回归测试 | scripts/test_api.py / test_api_v2.py | /health 和 /api/model/predict |
| 模型评估 | YOLO val + CCT valid.py | mAP50、字符准确率、车牌准确率 |
| 数据验证 | CLI validate_dataset.py | 数据集标注完整性 |

### 测试配置

```toml
# fast-plate-ocr/pyproject.toml:182-196
[tool.pytest.ini_options]
testpaths = ["test"]
norecursedirs = [".git", ".venv", ".tox", "docs", "examples", "trained_models"]
python_files = ["test_*.py"]
```

---

## 依赖管理

### 关键依赖

| 依赖 | 版本 | 用途 |
|------|------|------|
| keras | >=3.10.0,<4 | CCT 模型训练框架 |
| tensorflow | — | 模型训练后端 + SavedModel 推理 |
| ultralytics | >=8.0.0,<9 | YOLOv8 检测器训练与推理 |
| opencv-python | >=4.8.0,<5 | 图像处理、HSV 颜色分析 |
| albumentations | — | 训练数据增强 |
| numpy | >=1.24.0,<2 | 数值计算 |
| pandas | >=2.0.0,<3 | 标注数据管理 |
| fastapi | >=0.104.0,<1 | Web API 框架 |
| onnxruntime | 可选 | ONNX 推理加速 |
| react | ^18.3.1 | 前端 UI 框架 |
| antd | ^5.24.2 | UI 组件库 |
| echarts | ^5.6.0 | 训练曲线图表 |
| xlsx | ^0.18.5 | Excel 导出 |
| zustand | ^5.0.3 | 前端状态管理 |

### 依赖策略

- **Python 端**：使用 requirements.txt 声明直接依赖，版本语义化约束；fast-plate-ocr 通过 pyproject.toml 的 [project.optional-dependencies] 分组管理训练、ONNX、测试等可选依赖
- **训练依赖隔离**：重量级训练依赖（keras、tensorflow、albumentations）放在 [train] 可选组中，纯推理环境仅需核心依赖（numpy、opencv、pyyaml、rich）
- **前端**：package.json + package-lock.json 锁定精确版本
- **模型文件**：训练产物（.keras, .pt, SavedModel）存储在 models/ 目录下，不在版本控制中

---

## 快速开始

### 环境要求

- Python 3.10 - 3.13（推荐 3.11）
- Node.js 18+
- CUDA 11.8+（可选，CPU 亦可运行）

### 启动流程

```bash
# 1. 安装 Python 依赖
pip install -r plate-vision-dashboard/backend/requirements.txt
pip install -e fast-plate-ocr/

# 2. 安装前端依赖
cd plate-vision-dashboard/frontend && npm install

# 3. 启动后端（端口 8002）
cd plate-vision-dashboard/backend && python server.py

# 4. 启动前端（端口 3001，另一终端）
cd plate-vision-dashboard/frontend && npm run dev

# 5. 浏览器打开 http://localhost:3001
```

---

## 训练流程

### 完整流水线

```bash
python scripts/step1_prepare_yolo_mixed.py   # Step 1: 准备 YOLO 训练数据
python scripts/step2_fast_run.py              # Step 2: 训练 YOLO 检测器（30K）
python scripts/step3_merge_cct_data.py        # Step 3: 合并 CCT 训练数据
python scripts/step4_train_cct_mixed.py       # Step 4: 训练 CCT 识别模型
python scripts/export_cct_model_v4.py         # Step 5: 导出模型
```

### 训练超参数对比

| 参数 | YOLO 检测 | CCT 识别 |
|------|----------|---------|
| 模型架构 | YOLOv8n | CCT XS V1 |
| 输入尺寸 | 160x160 | 128x64 |
| Batch Size | 64 | 16 |
| 学习率 | 0.01 (Cosine) | 0.0005 |
| 优化器 | AdamW | AdamW |
| 训练轮次 | 10 | 10-30 |
| 数据增强 | Mosaic, Flip | 几何+色彩+噪声+遮挡+形态学 |
| Loss | YOLO 标准 Loss | CCE + Label Smoothing 0.01 |

---

## 性能指标

| 指标 | 数值 | 说明 |
|------|------|------|
| 检测 mAP50 | 99.44% | YOLOv8 V3 在 CCPD2019 验证集 |
| 字符识别准确率 | 98.33% | CCT V3 混合模型 81K 验证集 |
| 端到端响应时间 | < 500ms | 单图从上传到返回结果（CPU 环境） |
| 支持车牌类型 | 蓝牌、黄牌、绿牌、特殊车辆 | 覆盖中国主流车牌 |
| 字符集大小 | 75 类 | 数字 + 字母 + 省份简称 + 特殊标识 |
| 最大字符长度 | 9 位 | 含填充符，实际有效 7-8 位 |

---

## 项目团队

| 角色 | 成员 | 职责 |
|------|------|------|
| 项目经理 | 王子杭 | 敏捷开发、进度管理、里程碑规划 |
| 产品经理 | 李政锐 | 竞品分析、用户体验设计、需求文档 |
| 技术经理 | 毛剑涛 | 技术选型、系统架构、代码审查 |
| 后端开发 | 郭超杰 | 数据处理、模型训练、API 开发 |
| 前端开发 | 陈茶 | React 界面、Canvas 可视化、性能优化 |
| 算法测试 | 张轩 | 评估体系、数据增强实验、自动化测试 |

---

## 许可证

本项目基于 MIT 许可证开源。模型训练数据来源于公开的 CCPD 数据集（https://github.com/detectRecog/CCPD）。

## 致谢

- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) — YOLO 目标检测框架
- [fast-plate-ocr](https://github.com/ankandrew/fast-plate-ocr) — 开源车牌 OCR 训练/推理库
- [CCPD 数据集](https://github.com/detectRecog/CCPD) — 大规模中文车牌数据集

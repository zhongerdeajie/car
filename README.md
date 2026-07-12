# 智慧车牌识别系统 v2.2.0-ModelScope

> **从 Demo 到公安级 LPR 系统的完整升级**
> 双 YOLO 检测 + CCT V3 识别 + 语言模型纠错 + 车辆追踪 + 违章检测 + 证据链管理 + GA/T 合规
>
> **训练平台**: ModelScope A10 24G (无时间限制，无12h压力)

## 核心升级对比

| 维度 | v1.0 (原版) | v2.0 (升级版) |
|------|------------|--------------|
| 检测 | 单 YOLO + 串行推理 | **双 YOLO 并行 + 线程级并行推理** |
| 识别 | 纯 argmax 贪心解码 | **4-gram LM + 语法规则 + 混淆字符修正** |
| 质量 | 无质量评估 | **Laplacian + HSV + 角度 + 宽高比多维评估** |
| 追踪 | 无 | **卡尔曼滤波 + 匈牙利匹配 (SORT)** |
| 违章 | 无 | **超速/应急车道/无牌/追尾等多类型检测** |
| 证据 | 无 | **三联图抓拍 + SHA256 哈希链 + 数字水印** |
| 合规 | 无 | **GA/T 1400-2017 / GA/T 497-2016 标准** |
| 部署 | `python server.py` | **Docker Compose + Prometheus + Grafana** |
| 数据库 | 无 | **SQLAlchemy ORM (SQLite/PostgreSQL)** |
| 监控 | print 调试 | **Prometheus 指标 + 延迟分位数 + 错误追踪** |
| 前端 | 单Tab识别页面 | **5Tab: 识别/批量/违章看板/视频流/历史** |

## 系统架构

```
┌──────────────────────────────────────────────────────────────┐
│                    用户交互层                                  │
│  ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌─────────────────┐  │
│  │ 单图识别  │ │ 批量识别  │ │ 违章看板  │ │  视频流管理     │  │
│  └──────────┘ └──────────┘ └──────────┘ └─────────────────┘  │
└──────────────────────────────────────────────────────────────┘
                            │
                    ┌────────▼────────┐
                    │   React 前端     │
                    │  (端口 3001)     │
                    └────────┬────────┘
                            │ HTTP/REST
┌───────────────────────────▼─────────────────────────────────┐
│                    FastAPI 后端 (端口 8002)                   │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────────────┐  │
│  │ LPRPipeline │  │  Patrol     │  │  MetricsCollector   │  │
│  │ 双YOLO+LM   │  │  Manager    │  │  Prometheus 指标    │  │
│  └─────────────┘  └─────────────┘  └─────────────────────┘  │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────────────┐  │
│  │ Evidence    │  │  GA/T       │  │  PolicePlatform     │  │
│  │  Manager    │  │  Compliance │  │  Adapter            │  │
│  └─────────────┘  └─────────────┘  └─────────────────────┘  │
└──────────────────────────────────────────────────────────────┘
                            │
          ┌──────────────────┼──────────────────┐
          │                  │                  │
   ┌──────▼──────┐  ┌───────▼───────┐  ┌──────▼──────┐
   │ YOLOv8 V3   │  │ YOLOv8 Green  │  │  CCT V3     │
   │ 蓝牌/黄牌   │  │  新能源绿牌   │  │ 字符识别     │
   │ (260K训练)  │  │  (CCPD2020)   │  │ (81K混合)   │
   └─────────────┘  └──────────────┘  └─────────────┘
                            │
                    ┌────────▼────────┐
                    │   NMS 合并去重   │
                    │  (IoU=0.2)      │
                    └────────┬────────┘
                             │
                    ┌────────▼────────┐
                    │  车辆追踪(SORT) │
                    └────────┬────────┘
                             │
                    ┌────────▼────────┐
                    │  违章检测引擎   │
                    └────────┬────────┘
                             │
                    ┌────────▼────────┐
                    │  证据三联图     │
                    │  + GA/T 合规   │
                    └─────────────────┘
```

## 核心模块

### 1. LPRPipeline — 车牌识别流水线

**改进点**：
- 双 YOLO 线程级并行推理
- 质量评估：Laplacian 清晰度 + 亮度 + 对比度 + 角度 + 宽高比
- 语言模型纠错：4-gram + 语法规则 + 混淆字符修正
- 综合置信度：检测 + 识别 + 质量 + 分类加权融合

### 2. VehicleTracker — 车辆追踪器

基于卡尔曼滤波 + 匈牙利匹配的 SORT 算法：
- 车辆级 ID 维持（跨帧关联）
- 车牌识别历史维护（最近 10 帧投票）
- 稳定车牌共识提取（≥3 次一致才输出）

### 3. ViolationDetector — 违章检测引擎

| 违章类型 | 检测方法 |
|---------|---------|
| 超速行驶 | 像素位移 → 米/秒 → km/h |
| 占用应急车道 | 多边形区域判断 |
| 不按导向车道行驶 | 车道偏离检测 |
| 车牌遮挡/污损 | 质量评估 + 识别置信度 |
| 无牌车辆 | 持续 N 帧无有效识别 |
| 未保持安全车距 | 同车道车辆间距分析 |

### 4. EvidenceManager — 证据链管理

**三联图抓拍**：
1. 全景图（绿色框标记 + 车牌号/违章类型/车速叠加）
2. 车牌特写（2x 放大）
3. 号牌放大图（8x 放大，满足 GA/T 标准）

**防篡改机制**：
- SHA256 文件哈希
- 哈希链验证
- 数字水印（设备ID + 时间戳 + 证据包ID）

### 5. GAComplianceChecker — 国标合规

符合 GA/T 1400-2017 / GA/T 497-2016 标准

### 6. HighwayPatrolEngine — 高速公路巡逻引擎

视频流 → 识别 → 追踪 → 违章 → 取证 → 入库 全流程自动化

## API 接口

### 识别接口

| 方法 | 路径 | 功能 |
|------|------|------|
| GET | `/health` | 健康检查 |
| POST | `/api/model/predict` | 单图识别 |
| POST | `/api/model/predict/batch` | 批量识别 |
| GET | `/api/history` | 识别历史 |
| GET | `/api/system/metrics` | 系统指标 |
| GET | `/metrics` | Prometheus 指标 |

### 视频流管理

| 方法 | 路径 | 功能 |
|------|------|------|
| POST | `/api/stream/add` | 添加视频流 |
| DELETE | `/api/stream/{id}` | 移除视频流 |
| GET | `/api/streams/status` | 视频流状态 |

### 巡逻管理

| 方法 | 路径 | 功能 |
|------|------|------|
| POST | `/api/patrol/start` | 启动巡逻引擎 |
| POST | `/api/patrol/stop` | 停止巡逻引擎 |
| GET | `/api/patrol/stats` | 巡逻统计 |

### 证据链管理

| 方法 | 路径 | 功能 |
|------|------|------|
| POST | `/api/evidence/capture` | 抓拍证据三联图 |
| GET | `/api/evidence/list` | 证据包列表 |
| GET | `/api/evidence/{id}/verify` | 验证证据完整性 |

### 合规检查

| 方法 | 路径 | 功能 |
|------|------|------|
| POST | `/api/compliance/check-image` | GA/T 图像质量检查 |
| POST | `/api/compliance/build-message` | 构建标准报文 |
| POST | `/api/compliance/validate-package` | 证据包合规验证 |

### 交警平台集成

| 方法 | 路径 | 功能 |
|------|------|------|
| POST | `/api/integration/send-violation` | 发送违章到平台 |
| POST | `/api/integration/build-message` | 构建 GA/T 报文 |
| POST | `/api/integration/heartbeat` | 心跳保活 |

## 快速部署

### Docker Compose（推荐）

```bash
# 1. 克隆项目
git clone <repo-url>
cd 车牌识别系统

# 2. 配置环境变量
cp .env.example .env

# 3. 一键启动
docker-compose up -d

# 4. 访问
# 前端: http://localhost:3001
# 后端: http://localhost:8002
# Grafana: http://localhost:3000
```

### 手动启动

```bash
# 后端
pip install -r plate-vision-dashboard/backend/requirements.txt
pip install -e fast-plate-ocr/[train]
cd plate-vision-dashboard/backend && python server_prod.py

# 前端
cd plate-vision-dashboard/frontend && npm install && npm run dev
```

## 性能指标

| 指标 | v1.0 | v2.0 目标 |
|------|------|----------|
| 检测 mAP50 | 99.44% | 99.7%+ |
| 字符识别准确率 | 98.33% | 99.5%+ (LM 纠错后) |
| 端到端响应 | < 500ms | < 300ms |
| 并发能力 | 单请求 | 多路视频流并行 |
| 证据合规 | 无 | GA/T 1400-2017 |

## 技术栈

| 类别 | 技术 |
|------|------|
| 前端 | React 18 + TypeScript + Vite + Ant Design |
| 后端 | FastAPI + Python 3.11 |
| 检测 | YOLOv8n × 2 (双模型并行) |
| 识别 | CCT V3 (TensorFlow/Keras 3) |
| 追踪 | SORT (卡尔曼滤波 + 匈牙利匹配) |
| 数据库 | SQLAlchemy (SQLite/PostgreSQL) |
| 监控 | Prometheus + Grafana |
| 部署 | Docker Compose + NVIDIA GPU |

## 项目团队

| 角色 | 姓名 |
|------|------|
| 项目经理 | 王子杭 |
| 产品经理 | 李政锐 |
| 技术经理 | 毛剑涛 |
| 后端开发 | 郭超杰 |
| 前端开发 | 陈茶 |
| 算法测试 | 张轩 |

## 许可证

MIT License — 基于 CCPD 开源数据集

## 致谢

- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)
- [fast-plate-ocr](https://github.com/ankandrew/fast-plate-ocr)
- [CCPD 数据集](https://github.com/detectRecog/CCPD)

## ModelScope A10 24G 训练

> **无限制 GPU 全量训练 v2.0 模型**
> A10 24G VRAM，无12h时间限制，支持全量270K+数据训练 + 断点续传
>
> ⚠️ **实战踩坑 (来自50+平台经验)**：
> - 永远不在 ModelScope 转 GGUF — 只导出 .keras/.safetensors，本地转换
> - 训练脚本自动清理临时文件（train_batch*, val_batch*, labels.jpg）
> - 依赖预检 — 不依赖运行时 pip install
> - batch=64（A10 24G vs Kaggle P100 batch=32）

### 训练脚本

| 脚本 | 用途 |
|------|------|
| `scripts/modelscope_train_yolo.py` | YOLO V3 v2.0 训练（断点续传） |
| `scripts/modelscope_train_cct.py` | CCT V3 v2.0 训练（断点续传） |
| `scripts/modelscope_notebook.ipynb` | ModelScope Notebook 一键运行 |

### 快速开始

#### 步骤 1：准备 ModelScope 环境

1. 登录 [ModelScope](https://modelscope.cn/my/myacserv/notebook)
2. 新建 Notebook，选择 **A10 (24GB) GPU**，镜像选择 Python 3.10
3. 添加数据集（CCPD 数据集上传到 /mnt/input/）

#### 步骤 2：上传代码

```bash
# 在 Notebook 终端中
!git clone <repo-url> /mnt/workspace/lpr
!cd /mnt/workspace/lpr
```

#### 步骤 3：安装依赖（只需一次）

```bash
!pip install -q ultralytics==8.4.53 opencv-python-headless pandas scipy
```

#### 步骤 4：运行训练

```python
# 首次运行
train_yolo(resume=False)                           # YOLO 全量训练 (100 epochs)
train_cct(resume=False, subset_size=0)             # CCT 全量训练 (100 epochs)

# 断点续训（如果不小心中断）
train_yolo(resume=True)
train_cct(resume=True, resume_epoch=50)             # 上次中断的 epoch
```

#### 步骤 5：下载模型

训练完成后从 `models_output/` 目录下载：
- `yolo_v3_v2_best.pt` — YOLO 检测模型
- `cct_v3_v2_best.keras` — CCT 识别模型

下载后本地转换：
```python
# CCT .keras → SavedModel
import tensorflow as tf
model = tf.keras.models.load_model('models/cct_v3_v2_best.keras')
model.save('models/cct_v3_v2_savedmodel', save_format='saved_model')
```

### 预期结果（全量 270K 数据，A10 24G）

| 模型 | Epochs | batch | 指标 | 预估时间 |
|------|--------|-------|------|----------|
| YOLO V3 | 100 | 64 | mAP50 > 99% | ~4h |
| CCT V3 | 100 | 64 | Top-1 > 97% | ~8h |
| CCT V3 | 100 | 64 | Top-1 > 99% | ~12h (含数据加载) |

详见 [KAGGLE_TRAINING.md](scripts/KAGGLE_TRAINING.md)

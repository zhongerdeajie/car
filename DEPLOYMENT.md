# 智慧车牌识别系统 — 部署指南

## 环境要求

- Docker 20.10+
- Docker Compose 2.0+
- NVIDIA GPU（可选，用于加速推理）
- NVIDIA Container Toolkit（GPU 加速）

## 快速部署（推荐）

```bash
# 1. 克隆项目
git clone <repository-url>
cd 车牌识别系统

# 2. 配置环境变量
cp .env.example .env
# 编辑 .env 设置 API_KEY、数据库密码等

# 3. 启动服务
docker-compose up -d

# 4. 检查状态
docker-compose ps
curl http://localhost:8002/health
```

## 服务端口

| 服务 | 端口 | 说明 |
|------|------|------|
| 后端 API | 8002 | FastAPI 推理服务 |
| 前端界面 | 3001 | React Web 界面 |
| Redis | 6379 | 缓存/消息队列 |
| Prometheus | 9090 | 指标采集 |
| Grafana | 3000 | 监控看板 |

## 模型文件部署

模型文件较大，建议使用外部存储挂载：

```bash
# 将模型文件放入 models/ 目录
ls models/
# ccpd2019_detector/weights/best.pt
# yolo_plate_detector/ccpd2020_green_detector-4/weights/best.pt
# cct_mixed_recognizer/
```

## 生产环境配置

### 1. 启用 GPU 加速

确保服务器已安装 NVIDIA 驱动和 nvidia-docker：

```bash
# 测试 GPU
docker run --rm --gpus all nvidia/cuda:11.8-base nvidia-smi
```

### 2. 配置 HTTPS

使用 Nginx 反向代理 + Let's Encrypt：

```bash
# 安装 certbot
certbot --nginx -d your-domain.com
```

### 3. 配置数据库

生产环境推荐 PostgreSQL：

```bash
# 在 docker-compose.yml 中添加 PostgreSQL 服务
# 设置 DATABASE_URL=postgresql://user:pass@postgres:5432/lpr
```

### 4. 启用认证

```bash
# 在 .env 中设置
ENABLE_AUTH=true
API_KEY=your-secure-api-key-here
```

## 监控告警

### Grafana 看板

1. 访问 http://localhost:3000
2. 添加 Prometheus 数据源（http://lpr-prometheus:9090）
3. 导入车牌识别系统看板模板

### 关键告警规则

- QPS < 1 持续 5 分钟（服务异常）
- 平均延迟 > 2000ms（性能瓶颈）
- 错误率 > 5%（模型/服务故障）
- 证据抓拍失败率 > 10%（摄像头/存储问题）

## 扩展部署

### 多实例部署

```yaml
services:
  lpr-backend-1:
    build: .
    ports: ["8002:8002"]
    environment:
      - INSTANCE_ID=1
      
  lpr-backend-2:
    build: .
    ports: ["8003:8002"]
    environment:
      - INSTANCE_ID=2
```

### 负载均衡

使用 Nginx 或 HAProxy 分发请求：

```nginx
upstream lpr_backends {
    server lpr-backend-1:8002;
    server lpr-backend-2:8002;
    server lpr-backend-3:8002;
}

server {
    listen 8002;
    location / {
        proxy_pass http://lpr_backends;
    }
}
```

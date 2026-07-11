"""
车牌识别训练监控系统 - FastAPI 后端服务
主入口文件

功能：
- 训练状态实时监控
- 数据集统计与浏览
- 车牌检测模型推理
- 模型管理与下载

技术栈：
- FastAPI (Web 框架)
- Uvicorn (ASGI 服务器)
- Pandas (数据处理)
- Ultralytics YOLO (模型推理)

运行方式：
    开发模式: uvicorn main:app --reload --host 0.0.0.0 --port 8000
    生产模式: uvicorn main:app --host 0.0.0.0 --port 8000 --workers 4
"""

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse
import time
import logging
from pathlib import Path

from core.config import settings, ensure_directories
from api import training_router, dataset_router, model_router


# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def create_application() -> FastAPI:
    """
    应用工厂函数
    
    创建并配置 FastAPI 应用实例，包括：
    - CORS 中间件配置
    - 静态文件挂载
    - 路由注册
    - 生命周期事件
    
    Returns:
        配置完成的 FastAPI 实例
    """
    
    app = FastAPI(
        title=settings.APP_NAME,
        version=settings.APP_VERSION,
        description="""
        ## 车牌识别训练监控系统 API
        
        提供以下核心功能：
        
        ### 📊 训练监控
        - 实时训练状态查询
        - 训练指标获取（loss、mAP 等）
        - 训练进度追踪
        
        ### 📁 数据集管理
        - 数据集统计信息
        - 样本图片浏览
        - 数据分布分析
        
        ### 🚗 模型推理
        - 图片上传检测
        - 车牌识别结果返回
        - 模型下载与管理
        
        ---
        
        **注意**: 使用前请确保已配置好数据集目录和训练输出目录。
        """,
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json"
    )
    
    # ==================== CORS 中间件配置 ====================
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.CORS_ORIGINS,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    
    # ==================== 请求处理时间中间件 ====================
    @app.middleware("http")
    async def add_process_time_header(request: Request, call_next):
        """
        记录每个请求的处理耗时
        
        在响应头中添加 X-Process-Time 字段，方便性能监控
        """
        start_time = time.time()
        response = await call_next(request)
        process_time = time.time() - start_time
        response.headers["X-Process-Time"] = str(round(process_time * 1000, 2))
        return response
    
    # ==================== 全局异常处理 ====================
    @app.exception_handler(Exception)
    async def global_exception_handler(request: Request, exc: Exception):
        """
        全局异常处理器
        
        捕获所有未处理的异常，返回统一格式的错误响应
        """
        logger.error(f"未处理的异常: {exc}", exc_info=True)
        return JSONResponse(
            status_code=500,
            content={
                "code": 500,
                "message": "服务器内部错误",
                "detail": str(exc) if settings.DEBUG else "请联系管理员"
            }
        )
    
    # ==================== 静态文件挂载 ====================
    
    # 确保静态目录存在
    ensure_directories()
    
    static_dir = settings.STATIC_DIR
    if static_dir.exists():
        app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")
        logger.info(f"静态文件目录已挂载: /static -> {static_dir}")
    
    # 如果存在数据集图片目录，也挂载为静态资源
    dataset_images_dir = settings.DATASET_DIR / "images"
    if dataset_images_dir.exists():
        app.mount("/dataset/images", StaticFiles(directory=str(dataset_images_dir)), name="dataset_images")
        logger.info(f"数据集图片目录已挂载: /dataset/images -> {dataset_images_dir}")
    
    # ==================== 注册路由 ====================
    
    # 训练监控路由
    app.include_router(training_router)
    logger.info("✅ 训练监控 API 已注册: /api/training/*")
    
    # 数据集管理路由
    app.include_router(dataset_router)
    logger.info("✅ 数据集管理 API 已注册: /api/dataset/*")
    
    # 模型推理路由
    app.include_router(model_router)
    logger.info("✅ 模型推理 API 已注册: /api/model/*")
    
    # ==================== 健康检查端点 ====================
    
    @app.get("/health", tags=["system"])
    async def health_check():
        """
        系统健康检查端点
        
        用于负载均衡器和容器编排系统检查服务健康状态。
        
        Returns:
            健康状态信息
        """
        return {
            "status": "healthy",
            "service": settings.APP_NAME,
            "version": settings.APP_VERSION,
            "timestamp": time.time()
        }
    
    @app.get("/", tags=["system"])
    async def root():
        """
        API 根路径
        
        返回服务基本信息和可用端点列表。
        """
        return {
            "service": settings.APP_NAME,
            "version": settings.APP_VERSION,
            "status": "running",
            "docs": "/docs",
            "endpoints": {
                "training": "/api/training",
                "dataset": "/api/dataset",
                "model": "/api/model"
            }
        }
    
    return app


# 创建应用实例
app = create_application()


# ==================== 应用启动事件 ====================

@app.on_event("startup")
async def startup_event():
    """
    应用启动时执行的操作
    
    包括：
    - 初始化必要的目录结构
    - 预加载模型（可选）
    - 打印启动信息
    """
    logger.info("=" * 60)
    logger.info(f"🚀 {settings.APP_NAME} v{settings.APP_VERSION} 正在启动...")
    logger.info("=" * 60)
    
    ensure_directories()
    
    logger.info(f"📂 数据集目录: {settings.DATASET_DIR}")
    logger.info(f"📂 训练输出目录: {settings.TRAIN_OUTPUT_DIR}")
    logger.info(f"🌐 服务地址: http://{settings.HOST}:{settings.PORT}")
    logger.info(f"📖 API 文档: http://{settings.HOST}:{settings.PORT}/docs")
    logger.info("=" * 60)


@app.on_event("shutdown")
async def shutdown_event():
    """
    应用关闭时执行的操作
    
    清理资源、释放连接等
    """
    logger.info("🛑 服务正在关闭...")
    
    from services.model_service import model_service
    model_service.unload_model()
    
    logger.info("✅ 资源清理完成")


if __name__ == "__main__":
    import uvicorn
    
    uvicorn.run(
        "main:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=settings.DEBUG,
        log_level="info"
    )

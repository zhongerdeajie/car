"""
全局配置管理
支持环境变量、.env 文件、多环境配置
"""

import os
import logging
from pathlib import Path
from typing import Optional, List
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """应用全局配置，支持环境变量覆盖"""

    # ==================== 基础配置 ====================
    APP_NAME: str = "智慧车牌识别系统"
    APP_VERSION: str = "2.0.0"
    ENVIRONMENT: str = "development"  # development / staging / production
    DEBUG: bool = True

    # ==================== 服务器配置 ====================
    HOST: str = "0.0.0.0"
    PORT: int = 8002
    WORKERS: int = 1

    # ==================== CORS 配置 ====================
    CORS_ORIGINS: List[str] = [
        "http://localhost:3001",
        "http://127.0.0.1:3001",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ]
    CORS_ALLOW_CREDENTIALS: bool = True

    # ==================== 路径配置 ====================
    BASE_DIR: Path = Path(__file__).parent.parent.parent
    MODELS_DIR: Path = BASE_DIR / "models"
    YOLO_V3_PATH: str = "models/ccpd2019_detector/weights/best.pt"
    YOLO_GREEN_PATH: str = "models/yolo_plate_detector/ccpd2020_green_detector-4/weights/best.pt"
    CCT_MODEL_PATH: str = "models/cct_mixed_recognizer"
    DATASET_DIR: Path = BASE_DIR / "datasets"
    UPLOAD_DIR: Path = BASE_DIR / "uploads"
    RESULTS_DIR: Path = BASE_DIR / "results"
    LOG_DIR: Path = BASE_DIR / "logs"

    # ==================== 检测配置 ====================
    YOLO_CONFIDENCE_THRESHOLD: float = 0.25
    YOLO_IOU_THRESHOLD: float = 0.2
    YOLO_IMG_SIZE: int = 640
    YOLO_V3_IMG_SIZE: int = 160

    # ==================== 识别配置 ====================
    CCT_INPUT_WIDTH: int = 128
    CCT_INPUT_HEIGHT: int = 64

    # ==================== 质量评估配置 ====================
    ENABLE_QUALITY_ASSESSMENT: bool = True
    QUALITY_THRESHOLD: float = 0.4

    # ==================== 语言模型配置 ====================
    ENABLE_LM_CORRECTION: bool = True
    LM_NGRAM_ORDER: int = 4
    LM_BEAM_WIDTH: int = 5
    LM_RULE_WEIGHT: float = 2.0

    # ==================== 追踪配置（视频流） ====================
    ENABLE_TRACKING: bool = False
    TRACK_BUFFER_SIZE: int = 30
    TRACK_CONFIDENCE_THRESHOLD: float = 0.5

    # ==================== 数据库配置 ====================
    DATABASE_URL: Optional[str] = None
    REDIS_URL: Optional[str] = None

    # ==================== 日志配置 ====================
    LOG_LEVEL: str = "INFO"
    LOG_FORMAT: str = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
    LOG_FILE_MAX_BYTES: int = 50 * 1024 * 1024
    LOG_FILE_BACKUP_COUNT: int = 10

    # ==================== 限流配置 ====================
    RATE_LIMIT_REQUESTS: int = 100
    RATE_LIMIT_WINDOW: int = 60

    # ==================== 安全配置 ====================
    API_KEY: Optional[str] = None
    ENABLE_AUTH: bool = False

    # ==================== 性能配置 ====================
    MAX_UPLOAD_SIZE_MB: int = 20
    MAX_BATCH_SIZE: int = 50
    REQUEST_TIMEOUT_SECONDS: int = 30
    MODEL_LOAD_TIMEOUT_SECONDS: int = 120

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = True

    def get_database_url(self) -> Optional[str]:
        if self.DATABASE_URL:
            return self.DATABASE_URL
        db_path = self.BASE_DIR / "data" / "lpr.db"
        db_path.parent.mkdir(parents=True, exist_ok=True)
        return f"sqlite:///{db_path}"

    def get_log_path(self) -> Path:
        self.LOG_DIR.mkdir(parents=True, exist_ok=True)
        return self.LOG_DIR / "lpr.log"


settings = Settings()


def setup_logging() -> logging.Logger:
    """配置结构化日志"""
    from logging.handlers import RotatingFileHandler

    log_level = getattr(logging, settings.LOG_LEVEL.upper(), logging.INFO)
    logger = logging.getLogger("lpr")
    logger.setLevel(log_level)

    if not logger.handlers:
        formatter = logging.Formatter(settings.LOG_FORMAT)

        console_handler = logging.StreamHandler()
        console_handler.setLevel(log_level)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

        file_handler = RotatingFileHandler(
            str(settings.get_log_path()),
            maxBytes=settings.LOG_FILE_MAX_BYTES,
            backupCount=settings.LOG_FILE_BACKUP_COUNT,
            encoding="utf-8",
        )
        file_handler.setLevel(log_level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    logging.getLogger("ultralytics").setLevel(logging.WARNING)
    logging.getLogger("tensorflow").setLevel(logging.WARNING)
    return logger


def ensure_directories():
    """确保必要目录存在"""
    for dir_path in [
        settings.UPLOAD_DIR,
        settings.RESULTS_DIR,
        settings.LOG_DIR,
    ]:
        dir_path.mkdir(parents=True, exist_ok=True)

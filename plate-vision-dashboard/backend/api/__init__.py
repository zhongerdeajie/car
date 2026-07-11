"""
API 路由初始化
导出所有路由模块
"""

from api.training import router as training_router
from api.dataset import router as dataset_router
from api.model import router as model_router

__all__ = [
    "training_router",
    "dataset_router",
    "model_router"
]

"""
数据集 API 路由
提供数据集统计、样本浏览等接口
"""

from fastapi import APIRouter, Query, HTTPException, Path as FastAPIPath
from fastapi.responses import FileResponse
from pathlib import Path
from typing import Optional

from services.dataset_service import dataset_service
from core.config import settings
from models.schemas import DatasetStats, SampleListResponse, ResponseBase

router = APIRouter(
    prefix="/api/dataset",
    tags=["dataset"],
    responses={404: {"description": "Not found"}}
)


@router.get("/stats", response_model=ResponseBase)
async def get_dataset_stats():
    """
    获取数据集完整统计信息
    
    返回数据集的总图片数、各划分数量、标注数、类别信息、
    数据集大小、图片格式分布等信息。
    
    Returns:
        DatasetStats: 数据集统计信息
    """
    try:
        stats = dataset_service.get_dataset_stats()
        
        return ResponseBase(
            code=200,
            message="获取数据集统计成功",
            data=stats
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"获取数据集统计失败: {str(e)}")


@router.get("/samples", response_model=ResponseBase)
async def get_dataset_samples(
    page: int = Query(
        default=1, 
        ge=1, 
        description="页码（从1开始）"
    ),
    limit: int = Query(
        default=20, 
        ge=1, 
        le=settings.MAX_PAGE_SIZE,
        description=f"每页数量（最大{settings.MAX_PAGE_SIZE}）"
    ),
    split: Optional[str] = Query(
        default=None,
        regex="^(train|val|test)$",
        description="数据划分过滤（train/val/test）"
    )
):
    """
    获取样本图片列表（分页）
    
    Args:
        page: 页码（从1开始）
        limit: 每页数量（1-100）
        split: 可选的数据划分过滤
    
    Returns:
        SampleListResponse: 分页的样本列表
        
    示例:
        GET /api/dataset/samples?page=1&limit=20  # 第一页，每页20条
        GET /api/dataset/samples?split=train      # 只看训练集
    """
    try:
        result = dataset_service.get_samples(
            page=page,
            page_size=limit,
            split=split
        )
        
        return ResponseBase(
            code=200,
            message="获取样本列表成功",
            data=result
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"获取样本列表失败: {str(e)}")


@router.get("/samples/{split}/{filename}")
async def get_sample_image(
    split: str = FastAPIPath(
        ..., 
        description="数据划分（train/val/test）"
    ),
    filename: str = FastAPIPath(
        ..., 
        description="文件名"
    )
):
    """
    获取样本图片文件
    
    返回指定样本的原始图片文件，用于前端展示。
    
    Args:
        split: 数据划分（train/val/test）
        filename: 图片文件名
    
    Returns:
        FileResponse: 图片文件响应
        
    Raises:
        404: 文件不存在时
    """
    image_path = dataset_service.get_sample_image_path(filename, split)
    
    if image_path is None or not image_path.exists():
        raise HTTPException(
            status_code=404, 
            detail=f"图片文件不存在: {split}/{filename}"
        )
    
    return FileResponse(
        path=str(image_path),
        media_type="image/jpeg",
        filename=filename
    )


@router.get("/classes")
async def get_dataset_classes():
    """
    获取数据集类别定义
    
    返回当前数据集支持的所有检测类别及其 ID 映射。
    
    Returns:
        dict: 类别信息 {"classes": [...], "count": N}
    """
    try:
        stats = dataset_service.get_dataset_stats()
        
        return {
            "code": 200,
            "message": "获取类别信息成功",
            "data": {
                "classes": [
                    {"id": i, "name": name} 
                    for i, name in enumerate(stats["class_names"])
                ],
                "count": stats["num_classes"]
            }
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/distribution")
async def get_data_distribution():
    """
    获取数据集分布信息
    
    返回训练集、验证集、测试集的详细分布比例，
    以及各类别的样本数量分布。
    
    Returns:
        dict: 分布统计信息
    """
    try:
        stats = dataset_service.get_dataset_stats()
        
        total = stats["total_images"]
        
        distribution = {
            "splits": {
                "train": {
                    "count": stats["train_images"],
                    "percentage": round(stats["train_images"] / total * 100, 2) if total > 0 else 0
                },
                "val": {
                    "count": stats["val_images"],
                    "percentage": round(stats["val_images"] / total * 100, 2) if total > 0 else 0
                },
                "test": {
                    "count": stats["test_images"],
                    "percentage": round(stats["test_images"] / total * 100, 2) if total > 0 else 0
                }
            },
            "formats": stats["image_formats"],
            "annotations_per_image": round(
                stats["total_annotations"] / total, 2
            ) if total > 0 else 0
        }
        
        return ResponseBase(
            code=200,
            message="获取数据分布成功",
            data=distribution
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

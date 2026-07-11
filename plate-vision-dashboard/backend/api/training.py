"""
训练监控 API 路由
提供训练状态查询、指标获取等接口
"""

from fastapi import APIRouter, Query, HTTPException
from typing import Optional

from services.training_service import training_service
from models.schemas import TrainingStatus, EpochMetrics, MetricsResponse, ResponseBase

router = APIRouter(
    prefix="/api/training",
    tags=["training"],
    responses={404: {"description": "Not found"}}
)


@router.get("/status", response_model=ResponseBase)
async def get_training_status():
    """
    获取当前训练状态
    
    返回训练是否正在进行、当前 epoch、总 epoch 数、
    已用时间、预计剩余时间以及最佳指标等信息。
    
    Returns:
        TrainingStatus: 训练状态信息
    """
    try:
        status = training_service.get_training_status()
        
        return ResponseBase(
            code=200,
            message="获取训练状态成功",
            data=status
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"获取训练状态失败: {str(e)}")


@router.get("/metrics", response_model=ResponseBase)
async def get_training_metrics(
    epochs: int = Query(
        default=10, 
        ge=1, 
        le=500,
        description="要获取的最近 epoch 数量"
    )
):
    """
    获取最近 N 个 epoch 的训练指标
    
    Args:
        epochs: 要返回的 epoch 数量（1-500）
    
    Returns:
        MetricsResponse: 包含指标列表的响应
        
    示例:
        GET /api/training/metrics?epochs=20  # 获取最近20个epoch的指标
    """
    try:
        metrics_list = training_service.get_recent_metrics(epochs)
        
        current_epoch = len(metrics_list) if metrics_list else 0
        
        return ResponseBase(
            code=200,
            message=f"获取最近 {len(metrics_list)} 个 epoch 的指标成功",
            data={
                "metrics": metrics_list,
                "total_epochs": current_epoch,
                "current_epoch": current_epoch
            }
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"获取训练指标失败: {str(e)}")


@router.get("/summary", response_model=ResponseBase)
async def get_training_summary():
    """
    获取训练指标的摘要统计
    
    返回所有 epoch 的最小值、最大值、平均值和最新值，
    用于生成趋势图表的统计数据。
    
    Returns:
        dict: 摘要统计信息
    """
    try:
        summary = training_service.get_all_metrics_summary()
        
        return ResponseBase(
            code=200,
            message="获取训练摘要成功",
            data=summary
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"获取训练摘要失败: {str(e)}")


@router.get("/latest-epoch")
async def get_latest_epoch_info():
    """
    获取最新一个 epoch 的详细信息
    
    用于实时更新仪表盘显示的最新数据点。
    
    Returns:
        dict: 最新 epoch 的完整指标
    """
    try:
        metrics_list = training_service.get_recent_metrics(1)
        
        if not metrics_list:
            return {
                "code": 200,
                "message": "暂无训练数据",
                "data": None
            }
        
        return {
            "code": 200,
            "message": "获取最新 epoch 成功",
            "data": metrics_list[0]
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

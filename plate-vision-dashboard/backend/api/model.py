"""
模型推理 API 路由
提供图片上传推理、模型下载、模型管理等接口
"""

from fastapi import APIRouter, Query, HTTPException, UploadFile, File, Form
from fastapi.responses import FileResponse
from pathlib import Path
from typing import Optional

from services.model_service import model_service
from core.config import settings
from models.schemas import PredictResponse, ModelInfo, ResponseBase

router = APIRouter(
    prefix="/api/model",
    tags=["model"],
    responses={404: {"description": "Not found"}}
)


@router.post("/predict", response_model=PredictResponse)
async def predict_image(
    file: UploadFile = File(
        ..., 
        description="待检测的图片文件（支持 jpg/png/bmp/webp）"
    ),
    confidence: Optional[float] = Form(
        default=None,
        ge=0.0,
        le=1.0,
        description="置信度阈值（0-1，默认使用模型配置）"
    ),
    iou_threshold: Optional[float] = Form(
        default=None,
        ge=0.0,
        le=1.0,
        description="IoU 阈值（0-1，默认使用模型配置）"
    )
):
    """
    车牌检测推理接口
    
    上传图片进行车牌识别检测，返回检测结果包括：
    - 检测到的车牌边界框坐标
    - 置信度分数
    - 类别信息
    - 推理耗时统计
    
    Args:
        file: 图片文件（支持 jpg/png/bmp/webp 格式）
        confidence: 置信度阈值过滤（可选）
        iou_threshold: NMS IoU 阈值（可选）
    
    Returns:
        PredictResponse: 推理结果
        
    示例请求:
        POST /api/model/predict
        Content-Type: multipart/form-data
        
        file: <image_file>
        confidence: 0.5
    
    响应示例:
        {
            "success": true,
            "result": {
                "filename": "test.jpg",
                "detections": [...],
                "plate_count": 1,
                "inference_time_ms": 45.2
            }
        }
    """
    # 验证文件类型
    allowed_types = ["image/jpeg", "image/png", "image/bmp", "image/webp"]
    
    if file.content_type not in allowed_types:
        ext = Path(file.filename).suffix.lower() if file.filename else ""
        
        if ext not in settings.SUPPORTED_IMAGE_FORMATS:
            raise HTTPException(
                status_code=400,
                detail=f"不支持的文件格式。支持: {', '.join(settings.SUPPORTED_IMAGE_FORMATS)}"
            )
    
    # 读取文件内容
    try:
        content = await file.read()
        
        if len(content) == 0:
            raise HTTPException(status_code=400, detail="上传的文件为空")
        
        # 检查文件大小
        size_mb = len(content) / (1024 * 1024)
        if size_mb > settings.MAX_UPLOAD_SIZE_MB:
            raise HTTPException(
                status_code=413,
                detail=f"文件大小超过限制（最大 {settings.MAX_UPLOAD_SIZE_MB}MB）"
            )
        
        # 执行推理
        result = model_service.predict_from_upload(
            file_content=content,
            filename=file.filename or "upload.jpg",
            confidence=confidence,
            iou_threshold=iou_threshold
        )
        
        return result
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"处理图片时发生错误: {str(e)}"
        )


@router.get("/download")
async def download_model(
    type: str = Query(
        ..., 
        regex="^(best|last)$",
        description="模型类型：best（最佳模型）或 last（最新模型）"
    )
):
    """
    下载模型权重文件
    
    提供训练好的 YOLO 模型权重下载。
    
    Args:
        type: 模型类型 ("best" 或 "last")
    
    Returns:
        FileResponse: 模型文件下载响应
        
    Raises:
        404: 模型文件不存在时
    """
    from core.config import get_model_path
    
    model_path = get_model_path(type)
    
    if model_path is None or not model_path.exists():
        available = model_service.get_available_models()
        types = [m["type"] for m in available]
        
        raise HTTPException(
            status_code=404,
            detail=f"未找到 {type} 模型文件。可用模型: {types if types else '无'}"
        )
    
    return FileResponse(
        path=str(model_path),
        media_type="application/octet-stream",
        filename=f"{type}_plate_model.pt"
    )


@router.get("/models", response_model=ResponseBase)
async def list_models():
    """
    获取可用的模型列表
    
    返回所有已训练模型的详细信息，
    包括名称、类型、大小、修改时间等。
    
    Returns:
        dict: 模型列表和当前加载模型信息
    """
    try:
        models = model_service.get_available_models()
        current = model_service.get_current_model_info()
        
        return ResponseBase(
            code=200,
            message="获取模型列表成功",
            data={
                "models": models,
                "current_model": current["name"] if current else None
            }
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/info")
async def get_current_model_info():
    """
    获取当前加载模型的信息
    
    返回当前正在使用的模型的详细状态信息，
    包括是否已加载、模型路径、大小等。
    
    Returns:
        dict: 当前模型状态
    """
    info = model_service.get_current_model_info()
    
    if info is None:
        return {
            "code": 200,
            "message": "当前未加载任何模型",
            "data": {
                "loaded": False,
                "model": None
            }
        }
    
    return {
        "code": 200,
        "message": "获取模型信息成功",
        "data": {
            "loaded": True,
            "model": info
        }
    }


@router.post("/reload")
async def reload_model(
    type: str = Form(
        default="best",
        regex="^(best|last)$",
        description="要加载的模型类型"
    )
):
    """
    重新加载模型
    
    强制重新加载指定类型的模型，用于切换 best/last 模型或更新后刷新。
    
    Args:
        type: 模型类型 ("best" 或 "last")
    
    Returns:
        dict: 操作结果
    """
    success = model_service.load_model(type)
    
    if success:
        info = model_service.get_current_model_info()
        return {
            "code": 200,
            "message": f"模型 {type} 加载成功",
            "data": info
        }
    else:
        raise HTTPException(
            status_code=500,
            detail=f"加载 {type} 模型失败，请检查模型文件是否存在"
        )


@router.post("/unload")
async def unload_model():
    """
    卸载当前模型
    
    释放模型占用的显存和内存资源。
    在不需要推理时调用以节省资源。
    
    Returns:
        dict: 操作结果
    """
    model_service.unload_model()
    
    return {
        "code": 200,
        "message": "模型已卸载",
        "data": {"loaded": False}
    }


@router.get("/health")
async def model_health_check():
    """
    模型服务健康检查
    
    检查模型服务是否正常工作，包括：
    - 是否有可用的模型文件
    - 当前是否已加载模型
    
    Returns:
        dict: 健康状态信息
    """
    available_models = model_service.get_available_models()
    current_model = model_service.get_current_model_info()
    
    return {
        "code": 200,
        "status": "healthy",
        "data": {
            "has_models": len(available_models) > 0,
            "available_count": len(available_models),
            "is_loaded": current_model is not None,
            "current_model": current_model["name"] if current_model else None
        }
    }

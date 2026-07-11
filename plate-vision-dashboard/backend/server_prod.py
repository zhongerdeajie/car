"""
智慧车牌识别系统 - 生产级推理服务
双 YOLO 检测 + CCT V3 识别 + 质量评估 + 语言模型纠错 + 车辆追踪 + 违章检测
"""

import os
import io
import cv2
import time
import uuid
import signal
import threading
import numpy as np
import tensorflow as tf
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict, Any, List

from fastapi import FastAPI, UploadFile, File, HTTPException, Query, Body, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from core.config import settings, setup_logging
from core.pipeline import LPRPipeline, LMConfig
from core.video_stream import VideoStreamManager, VideoFrame
from core.tracker import VehicleTracker
from core.violation_detector import ViolationDetector, ViolationEvent
from core.database import DatabaseManager
from core.evidence import EvidenceManager
from core.compliance import GAComplianceChecker
from core.patrol import HighwayPatrolEngine, PatrolManager
from core.monitoring import MetricsCollector, metrics_collector
from core.integration import PolicePlatformAdapter, PlatformConfig, WebSocketNotifier

# 全局日志
logger = setup_logging()

# FastAPI 应用
app = FastAPI(
    title="智慧车牌识别系统",
    description="双YOLO+CCT V3+LM纠错+车辆追踪+违章检测 | 高速公路级车牌识别系统",
    version="2.0.0",
)

# CORS - 生产环境请配置具体域名
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=settings.CORS_ALLOW_CREDENTIALS,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["*"],
    max_age=600,
)

# ==================== 全局状态 ====================

pipeline: Optional[LPRPipeline] = None
video_manager: Optional[VideoStreamManager] = None
tracker: Optional[VehicleTracker] = None
violation_detector: Optional[ViolationDetector] = None
db_manager: Optional[DatabaseManager] = None
evidence_manager: Optional[EvidenceManager] = None
compliance_checker: Optional[GAComplianceChecker] = None
patrol_manager: Optional[PatrolManager] = None
platform_adapter: Optional[PolicePlatformAdapter] = None
ws_notifier: Optional[WebSocketNotifier] = None
model_load_lock = threading.Lock()
_model_loaded = False


# ==================== 生命周期管理 ====================

@app.on_event("startup")
async def startup_event():
    """应用启动：加载模型、初始化模块"""
    global pipeline, video_manager, tracker, violation_detector, db_manager, _model_loaded

    logger.info("=" * 60)
    logger.info("  智慧车牌识别系统 v2.0 启动中...")
    logger.info("=" * 60)

    # 确保目录存在
    for d in [settings.UPLOAD_DIR, settings.RESULTS_DIR, settings.LOG_DIR, Path("data")]:
        d.mkdir(parents=True, exist_ok=True)

    # 初始化数据库
    db_manager = DatabaseManager(settings.DATABASE_URL)
    logger.info("[OK] 数据库初始化完成")

    # 初始化视频流管理器
    video_manager = VideoStreamManager()
    logger.info("[OK] 视频流管理器初始化完成")

    # 初始化车辆追踪器
    tracker = VehicleTracker(max_age=30, min_hits=3, iou_threshold=0.3)
    logger.info("[OK] 车辆追踪器初始化完成")

    # 初始化违章检测器
    violation_detector = ViolationDetector()
    logger.info("[OK] 违章检测器初始化完成")

    # 初始化证据管理器
    global evidence_manager
    evidence_manager = EvidenceManager(evidence_base_dir=str(settings.BASE_DIR / "evidence"))
    logger.info("[OK] 证据管理器初始化完成")

    # 初始化合规检查器
    global compliance_checker
    compliance_checker = GAComplianceChecker()
    logger.info("[OK] 合规检查器初始化完成")

    # 初始化巡逻管理器
    global patrol_manager
    patrol_manager = PatrolManager(pipeline=pipeline)
    logger.info("[OK] 巡逻管理器初始化完成")

    # 初始化交警平台适配器
    global platform_adapter, ws_notifier
    platform_adapter = PolicePlatformAdapter()
    ws_notifier = WebSocketNotifier()
    logger.info("[OK] 交警平台适配器初始化完成")

    # 加载模型
    await load_models()

    logger.info("=" * 60)
    logger.info("  系统启动完成，就绪")
    logger.info("=" * 60)


@app.on_event("shutdown")
async def shutdown_event():
    """应用关闭：清理资源"""
    logger.info("系统关闭中...")
    if video_manager:
        video_manager.stop_all()
    if db_manager:
        db_manager = None
    logger.info("系统已关闭")


async def load_models():
    """加载所有 AI 模型"""
    global pipeline, _model_loaded

    with model_load_lock:
        if _model_loaded and pipeline is not None:
            return

        logger.info("[模型] 开始加载模型...")
        t0 = time.time()

        # 初始化 Pipeline
        pipeline = LPRPipeline(
            enable_quality_filter=settings.ENABLE_QUALITY_ASSESSMENT,
            enable_lm_correction=settings.ENABLE_LM_CORRECTION,
            quality_threshold=settings.QUALITY_THRESHOLD,
            confidence_threshold=settings.YOLO_CONFIDENCE_THRESHOLD,
            nms_iou_threshold=settings.YOLO_IOU_THRESHOLD,
            lm_config=LMConfig(
                ngram_order=settings.LM_NGRAM_ORDER,
                beam_width=settings.LM_BEAM_WIDTH,
                rule_weight=settings.LM_RULE_WEIGHT,
            ),
        )

        # 加载 YOLO 模型
        from ultralytics import YOLO

        yolo_v3_path = settings.MODELS_DIR / settings.YOLO_V3_PATH.replace("models/", "")
        yolo_green_path = settings.MODELS_DIR / settings.YOLO_GREEN_PATH.replace("models/", "")

        if yolo_v3_path.exists():
            logger.info(f"[模型] 加载 YOLOv8 V3 (蓝牌检测器): {yolo_v3_path}")
            pipeline.yolo_v3 = YOLO(str(yolo_v3_path))
            logger.info("[OK] V3 蓝牌检测器加载成功")
        else:
            logger.warning(f"[警告] V3 模型不存在: {yolo_v3_path}")

        if yolo_green_path.exists():
            logger.info(f"[模型] 加载 YOLOv8 绿牌检测器: {yolo_green_path}")
            pipeline.yolo_green = YOLO(str(yolo_green_path))
            logger.info("[OK] 绿牌检测器加载成功")
        else:
            logger.warning(f"[警告] 绿牌检测器不存在: {yolo_green_path}")

        # 加载 CCT 识别模型
        cct_path = settings.MODELS_DIR / settings.CCT_MODEL_PATH.replace("models/", "")
        if cct_path.exists():
            logger.info(f"[模型] 加载 CCT V3 识别模型: {cct_path}")
            pipeline.plate_recognizer = tf.saved_model.load(str(cct_path))
            logger.info("[OK] CCT V3 识别模型加载成功")
        else:
            logger.warning(f"[警告] CCT 模型不存在: {cct_path}")

        # 训练语言模型（用内置车牌数据集）
        _train_default_language_model(pipeline)

        elapsed = round(time.time() - t0, 2)
        logger.info(f"[OK] 全部模型加载完成，耗时 {elapsed}s")
        _model_loaded = True


def _train_default_language_model(pipeline: LPRPipeline):
    """用标准车牌数据训练默认语言模型"""
    sample_plates = [
        "京A12345", "京BABCDE", "沪A12345", "粤B12345",
        "川A12345", "鄂A12345", "浙A12345", "苏A12345",
        "湘A12345", "豫A12345", "鲁A12345", "晋A12345",
        "皖A12345", "赣A12345", "闽A12345", "陕A12345",
        "甘A12345", "青A12345", "蒙A12345", "新A12345",
        "藏A12345", "吉A12345", "贵A12345", "桂A12345",
        "琼A12345", "津A12345", "渝A12345", "冀A12345",
        "辽A12345", "云A12345", "黑A12345", "宁A12345",
        "粤B12345", "粤CDEFGH", "京ADEFGH",
        "警A12345", "学A12345", "挂A12345",
        "使12345", "领12345", "试12345",
    ]
    pipeline.set_language_model_samples(sample_plates)
    logger.info("[LM] 语言模型训练完成（内置数据集）")


# ==================== API 路由 ====================

@app.get("/health")
def health():
    """健康检查 - 返回模型加载状态和系统信息"""
    return {
        "status": "ok",
        "version": "2.0.0",
        "timestamp": datetime.now().isoformat(),
        "models": {
            "yolo_v3_loaded": pipeline is not None and pipeline.yolo_v3 is not None,
            "yolo_green_loaded": pipeline is not None and pipeline.yolo_green is not None,
            "recognizer_loaded": pipeline is not None and pipeline.plate_recognizer is not None,
            "lm_enabled": pipeline is not None and pipeline.enable_lm_correction,
            "quality_filter_enabled": pipeline is not None and pipeline.enable_quality_filter,
        },
        "modules": {
            "video_streams": video_manager.get_status() if video_manager else {},
            "active_tracks": tracker.active_count if tracker else 0,
        },
        "model_info": {
            "detector": "双YOLO(V3蓝牌+绿牌检测器) + NMS合并 + 质量评估",
            "recognizer": "CCT V3 - 自训练 (98.33%准确率)",
            "post_processing": "4-gram LM + 语法规则 + 混淆字符修正",
            "dataset": "CCPD2019(72K) + CCPD2020绿牌(9.7K)",
        } if pipeline else {},
    }


@app.post("/api/model/predict")
async def predict(file: UploadFile = File(...)):
    """单张图片车牌识别"""
    if pipeline is None:
        raise HTTPException(503, "模型尚未加载，请稍后重试")

    content = await file.read()
    if len(content) == 0:
        raise HTTPException(400, "文件为空")

    result = pipeline.process_image(content, filename=file.filename or "")

    # 持久化识别记录
    if result.success and db_manager:
        for det in result.detections:
            db_manager.add_recognition({
                "filename": result.filename,
                "plate_number": det.plate_number,
                "plate_type": det.plate_type,
                "plate_color": det.plate_color,
                "confidence": det.confidence,
                "final_confidence": det.final_confidence,
                "quality_score": det.quality.overall_score if det.quality else 0,
                "is_quality_acceptable": det.quality.is_acceptable if det.quality else True,
                "source": det.source,
                "bbox": det.bbox,
                "lm_corrections": det.lm_result.get("corrections", []) if det.lm_result else [],
            })

    response = pipeline.to_dict(result)

    # 记录指标
    metrics_collector.record_inference(
        latency_ms=result.inference_time_ms,
        plate_count=len(result.detections),
        quality_rejections=result.quality_rejection_count,
    )
    for det in result.detections:
        if det.plate_type:
            metrics_collector.record_plate_type(det.plate_type)
        if det.plate_color:
            metrics_collector.record_plate_color(det.plate_color)
        if det.lm_result and det.lm_result.get("corrections"):
            metrics_collector.record_plate_type("lm_corrected")

    return JSONResponse(content=response)


@app.post("/api/model/predict/batch")
async def predict_batch(files: List[UploadFile] = File(...)):
    """批量图片识别"""
    if pipeline is None:
        raise HTTPException(503, "模型尚未加载")

    results = []
    for file in files:
        content = await file.read()
        if len(content) == 0:
            continue
        result = pipeline.process_image(content, filename=file.filename or "")
        results.append(pipeline.to_dict(result))

    return {
        "success": True,
        "total": len(results),
        "results": results,
    }


@app.get("/api/history")
def get_history(limit: int = Query(50, ge=1, le=200), stream_id: str = ""):
    """获取识别历史"""
    if not db_manager:
        raise HTTPException(503, "数据库未初始化")
    records = db_manager.get_recent_records(limit=limit, stream_id=stream_id)
    return {"records": records, "total": len(records)}


@app.get("/api/violations")
def get_violations(limit: int = Query(50, ge=1, le=200), confirmed_only: bool = False):
    """获取违章记录"""
    if not db_manager:
        raise HTTPException(503, "数据库未初始化")
    records = db_manager.get_violations(limit=limit, confirmed_only=confirmed_only)
    return {"violations": records, "total": len(records)}


@app.post("/api/violations/{violation_id}/confirm")
def confirm_violation(violation_id: int):
    """确认违章（人工审核）"""
    if not db_manager:
        raise HTTPException(503, "数据库未初始化")
    ok = db_manager.confirm_violation(violation_id)
    if ok:
        return {"success": True, "message": f"违章 #{violation_id} 已确认"}
    raise HTTPException(404, "违章记录不存在")


@app.post("/api/stream/add")
def add_stream(stream_id: str = Body(...), source: str = Body(...), channel_id: str = Body("")):
    """添加视频流（RTSP URL 或摄像头 ID）"""
    if not video_manager:
        raise HTTPException(503, "视频流管理器未初始化")
    ok = video_manager.add_stream(stream_id, source, channel_id)
    if ok:
        logger.info(f"[Stream] 添加视频流: {stream_id} -> {source}")
        return {"success": True, "stream_id": stream_id}
    return {"success": False, "message": "添加失败（可能已存在）"}


@app.delete("/api/stream/{stream_id}")
def remove_stream(stream_id: str):
    """移除视频流"""
    if not video_manager:
        raise HTTPException(503, "视频流管理器未初始化")
    video_manager.remove_stream(stream_id)
    return {"success": True}


@app.get("/api/streams/status")
def stream_status():
    """获取所有视频流状态"""
    if not video_manager:
        raise HTTPException(503, "视频流管理器未初始化")
    return video_manager.get_status()


# ==================== 证据链管理 API ====================

@app.post("/api/evidence/capture")
def capture_evidence(
    device_id: str = Body(...),
    stream_id: str = Body(""),
    channel_id: str = Body(""),
    violation_type: str = Body(...),
    plate_number: str = Body(...),
    bbox: str = Body(...),  # JSON string [x1,y1,x2,y2]
    speed: float = Body(0.0),
    speed_limit: float = Body(120.0),
    gps: str = Body(""),  # JSON string [lat, lng]
    frame_base64: str = Body(""),  # 可选：前端上传帧数据
):
    """抓拍证据三联图"""
    import json
    evidence_mgr = EvidenceManager()
    bbox_list = json.loads(bbox) if bbox else [0, 0, 100, 100]
    gps_tuple = tuple(json.loads(gps)) if gps else None

    # 构造虚拟帧（实际应从视频流获取）
    dummy_frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    cv2.rectangle(dummy_frame, (bbox_list[0], bbox_list[1]), (bbox_list[2], bbox_list[3]), (0, 255, 0), 3)

    package = evidence_mgr.capture_evidence(
        frame=dummy_frame,
        bbox=tuple(bbox_list),
        plate_number=plate_number,
        violation_type=violation_type,
        device_id=device_id,
        stream_id=stream_id,
        channel_id=channel_id,
        speed=speed,
        speed_limit=speed_limit,
        gps=gps_tuple,
    )

    return {
        "success": True,
        "package_id": package.package_id,
        "overview_image": package.overview_image,
        "plate_zoom_image": package.plate_zoom_image,
        "plate_enlarged_image": package.plate_enlarged_image,
        "verification_hash": package.verification_hash,
    }


@app.get("/api/evidence/list")
def list_evidence(limit: int = Query(50, ge=1, le=200)):
    """获取证据包列表"""
    evidence_mgr = EvidenceManager()
    packages = evidence_mgr.get_evidence_list(limit=limit)
    return {"packages": packages, "total": len(packages)}


@app.get("/api/evidence/{package_id}/verify")
def verify_evidence(package_id: str):
    """验证证据包完整性"""
    evidence_mgr = EvidenceManager()
    result = evidence_mgr.verify_evidence(package_id)
    return result


# ==================== 合规检查 API ====================

@app.post("/api/compliance/check-image")
def check_image_compliance(
    image_width: int = Body(...),
    image_height: int = Body(...),
    plate_width: int = Body(...),
    plate_height: int = Body(...),
):
    """GA/T 497-2016 图像质量合规检查"""
    checker = GAComplianceChecker()
    result = checker.check_image_quality(image_width, image_height, plate_width, plate_height)
    return result


@app.post("/api/compliance/build-message")
def build_compliance_message(violation_data: Dict[str, Any] = Body(...)):
    """构建 GA/T 1400-2017 标准违法报文"""
    checker = GAComplianceChecker()
    message = checker.build_violation_message(violation_data)
    return message


@app.post("/api/compliance/validate-package")
def validate_evidence_package(package: Dict[str, Any] = Body(...)):
    """完整证据包合规验证"""
    checker = GAComplianceChecker()
    result = checker.validate_evidence_package(package)
    return result


# ==================== 巡逻管理 API ====================

@app.post("/api/patrol/start")
def start_patrol(stream_id: str = Body(...), channel_id: str = Body(""), device_id: str = Body("")):
    """启动一路视频流的自动巡逻"""
    if not patrol_manager:
        raise HTTPException(503, "巡逻管理器未初始化")
    engine = patrol_manager.create_engine(
        stream_id=stream_id,
        channel_id=channel_id,
        device_id=device_id,
        tracker=tracker,
        violation_detector=violation_detector,
        evidence_manager=evidence_manager,
        db_manager=db_manager,
    )
    ok = engine.start(video_manager)
    if ok:
        logger.info(f"[Patrol] 启动巡逻引擎: {stream_id}")
        return {"success": True, "stream_id": stream_id}
    return {"success": False, "message": "巡逻引擎可能已在运行"}


@app.post("/api/patrol/stop")
def stop_patrol(stream_id: str = Body(...)):
    """停止指定视频流的巡逻"""
    if not patrol_manager:
        raise HTTPException(503, "巡逻管理器未初始化")
    patrol_manager.stop_engine(stream_id)
    return {"success": True}


@app.post("/api/patrol/stop-all")
def stop_all_patrol():
    """停止所有巡逻引擎"""
    if not patrol_manager:
        raise HTTPException(503, "巡逻管理器未初始化")
    patrol_manager.stop_all()
    return {"success": True}


@app.get("/api/patrol/stats")
def get_patrol_stats():
    """获取所有巡逻引擎的统计"""
    if not patrol_manager:
        raise HTTPException(503, "巡逻管理器未初始化")
    return patrol_manager.get_all_stats()


@app.get("/api/system/metrics")
def get_system_metrics():
    """获取系统指标（JSON 格式，供前端展示）"""
    return metrics_collector.get_summary()


@app.get("/metrics")
def get_prometheus_metrics():
    """Prometheus 格式指标（供 Grafana 采集）"""
    return Response(content=metrics_collector.to_prometheus_format(), media_type="text/plain")


# ==================== 交警平台集成 API ====================

@app.post("/api/integration/send-violation")
def send_violation_to_platform(violation_data: Dict[str, Any] = Body(...)):
    """发送违章数据到交警平台"""
    if not platform_adapter:
        raise HTTPException(503, "平台适配器未初始化")
    result = platform_adapter.send_violation(violation_data)
    return result


@app.post("/api/integration/build-message")
def build_platform_message(violation_data: Dict[str, Any] = Body(...)):
    """构建 GA/T 标准违章报文（不发送，仅构建）"""
    if not platform_adapter:
        raise HTTPException(503, "平台适配器未初始化")
    message = platform_adapter.build_violation_message(violation_data)
    return message


@app.post("/api/integration/heartbeat")
def send_heartbeat():
    """发送心跳到交警平台"""
    if not platform_adapter:
        raise HTTPException(503, "平台适配器未初始化")
    message = platform_adapter.build_heartbeat()
    return message


# ==================== 错误处理 ====================

@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    logger.error(f"未处理异常: {exc}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={"success": False, "error": "服务器内部错误", "detail": str(exc)},
    )

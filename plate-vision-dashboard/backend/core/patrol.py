"""
高速公路巡逻引擎
核心业务模块：将视频流、车牌识别、车辆追踪、违章检测、证据链打包整合

工作流程：
1. 从 VideoStreamManager 读取帧
2. 双 YOLO 检测车牌
3. CCT 识别车牌号 + LM 纠错
4. 车辆追踪（卡尔曼滤波 + 匈牙利匹配）
5. 违章检测（超速、应急车道、无牌等）
6. 证据三联图抓拍
7. 结果存入数据库
"""

import time
import threading
import cv2
import numpy as np
from typing import Optional, Dict, Any, List
from dataclasses import dataclass
from datetime import datetime

from core.video_stream import VideoStreamManager, VideoFrame
from core.pipeline import LPRPipeline
from core.tracker import VehicleTracker
from core.violation_detector import ViolationDetector, ViolationEvent
from core.evidence import EvidenceManager
from core.database import DatabaseManager


@dataclass
class PatrolStats:
    """巡逻统计"""
    frames_processed: int = 0
    plates_detected: int = 0
    violations_detected: int = 0
    evidence_captured: int = 0
    start_time: float = 0.0
    last_frame_time: float = 0.0
    avg_fps: float = 0.0
    stream_stats: Dict[str, int] = None

    def __post_init__(self):
        if self.stream_stats is None:
            self.stream_stats = {}


class HighwayPatrolEngine:
    """
    高速公路巡逻引擎
    
    每个实例管理一路视频流的完整识别-追踪-违章-取证流水线
    """

    def __init__(
        self,
        pipeline: LPRPipeline,
        tracker: VehicleTracker,
        violation_detector: ViolationDetector,
        evidence_manager: EvidenceManager,
        db_manager: DatabaseManager,
        stream_id: str,
        channel_id: str = "",
        device_id: str = "",
        enable_tracking: bool = True,
        enable_violation_detection: bool = True,
        enable_evidence: bool = True,
        process_interval: float = 0.1,  # 最小处理间隔（秒）
    ):
        self.pipeline = pipeline
        self.tracker = tracker if enable_tracking else None
        self.violation_detector = violation_detector if enable_violation_detection else None
        self.evidence_manager = evidence_manager if enable_evidence else None
        self.db_manager = db_manager

        self.stream_id = stream_id
        self.channel_id = channel_id
        self.device_id = device_id
        self.process_interval = process_interval

        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self.stats = PatrolStats()
        self._last_process_time = 0.0
        self._frame_count = 0

        # 回调
        self._on_violation: Optional[callable] = None
        self._on_plate_detected: Optional[callable] = None

    def set_callbacks(self, on_violation=None, on_plate_detected=None):
        """设置事件回调"""
        self._on_violation = on_violation
        self._on_plate_detected = on_plate_detected

    def start(self, video_manager: VideoStreamManager) -> bool:
        """启动巡逻引擎"""
        with self._lock:
            if self._running:
                return False
            self._running = True
            self.stats.start_time = time.time()
            self._thread = threading.Thread(
                target=self._patrol_loop,
                args=(video_manager,),
                daemon=True,
            )
            self._thread.start()
            return True

    def stop(self):
        """停止巡逻引擎"""
        with self._lock:
            self._running = False
        if self._thread:
            self._thread.join(timeout=5.0)

    def _patrol_loop(self, video_manager: VideoStreamManager):
        """后台巡逻主循环"""
        while True:
            with self._lock:
                if not self._running:
                    break

            # 读取最新帧
            frame = video_manager.read_frame(self.stream_id, timeout=1.0)
            if frame is None:
                time.sleep(0.1)
                continue

            self._last_process_time = time.time()
            self._frame_count += 1

            try:
                self._process_frame(frame)
            except Exception as e:
                print(f"[Patrol] 处理帧失败: {e}")

    def _process_frame(self, frame: VideoFrame):
        """处理单帧"""
        # 编码为 JPEG 字节
        _, buf = cv2.imencode('.jpg', frame.frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        image_bytes = buf.tobytes()

        # 车牌识别
        result = self.pipeline.process_image(image_bytes, filename=f"stream_{self.stream_id}")
        if not result.success:
            return

        self.stats.frames_processed += 1
        self.stats.plates_detected += len(result.detections)
        self.stats.stream_stats[self.stream_id] = self.stats.stream_stats.get(self.stream_id, 0) + 1

        # 构建追踪输入
        track_inputs = []
        for det in result.detections:
            track_inputs.append({
                "bbox": det.bbox,
                "confidence": det.confidence,
                "plate_number": det.plate_number,
            })

        # 车辆追踪
        tracks = []
        if self.tracker:
            tracks = self.tracker.update(track_inputs)
            # 更新车牌信息
            for i, det in enumerate(result.detections):
                if i < len(tracks):
                    self.tracker.update_plate_info(
                        tracks[i].track_id,
                        det.plate_number,
                        det.final_confidence,
                    )

        # 违章检测
        violations = []
        if self.violation_detector and tracks:
            violations = self.violation_detector.detect_violations(
                tracks=tracks,
                frame=frame.frame,
                stream_id=self.stream_id,
                channel_id=self.channel_id,
                frame_index=frame.frame_index,
            )

        # 处理违章
        for violation in violations:
            self._handle_violation(violation, frame.frame, tracks)

        # 回调
        if violations and self._on_violation:
            self._on_violation(violations)

        if result.detections and self._on_plate_detected:
            self._on_plate_detected(result.detections)

        # 更新统计
        if violations:
            self.stats.violations_detected += len(violations)

    def _handle_violation(self, violation: ViolationEvent, frame: np.ndarray, tracks: List):
        """处理单条违章：取证 + 入库"""
        self.stats.violations_detected += 1

        # 查找对应的追踪目标
        track = None
        for t in tracks:
            if t.plate_text == violation.plate_number or (not violation.plate_number and t.track_id == tracks[0].track_id):
                track = t
                break

        bbox = track.bbox if track is not None else violation.bbox
        bbox_tuple = (int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3]))

        # 证据抓拍
        evidence_pkg = None
        if self.evidence_manager:
            try:
                evidence_pkg = self.evidence_manager.capture_evidence(
                    frame=frame,
                    bbox=bbox_tuple,
                    plate_number=violation.plate_number,
                    violation_type=violation.violation_type,
                    device_id=self.device_id,
                    stream_id=self.stream_id,
                    channel_id=self.channel_id,
                    speed=violation.speed,
                    speed_limit=violation.speed_limit,
                )
                self.stats.evidence_captured += 1
            except Exception as e:
                print(f"[Patrol] 证据抓拍失败: {e}")

        # 入库
        if self.db_manager:
            try:
                # 先存识别记录
                rec_id = self.db_manager.add_recognition({
                    "filename": f"stream_{self.stream_id}",
                    "plate_number": violation.plate_number,
                    "plate_type": "未知",
                    "plate_color": "未知",
                    "confidence": violation.confidence,
                    "stream_id": self.stream_id,
                    "channel_id": self.channel_id,
                    "bbox": bbox_tuple,
                })

                # 再存违章记录
                violation_dict = {
                    "violation_type": violation.violation_type,
                    "plate_number": violation.plate_number,
                    "confidence": violation.confidence,
                    "timestamp": violation.timestamp,
                    "stream_id": self.stream_id,
                    "channel_id": self.channel_id,
                    "frame_index": violation.frame_index,
                    "speed": violation.speed,
                    "speed_limit": violation.speed_limit,
                    "description": violation.description,
                    "image_path": evidence_pkg.package_id if evidence_pkg else "",
                }
                if rec_id:
                    violation_dict["recognition_id"] = rec_id
                self.db_manager.add_violation(violation_dict)
            except Exception as e:
                print(f"[Patrol] 入库失败: {e}")

    def get_stats(self) -> Dict[str, Any]:
        """获取巡逻统计"""
        elapsed = time.time() - self.stats.start_time if self.stats.start_time > 0 else 0
        return {
            "stream_id": self.stream_id,
            "channel_id": self.channel_id,
            "frames_processed": self.stats.frames_processed,
            "plates_detected": self.stats.plates_detected,
            "violations_detected": self.stats.violations_detected,
            "evidence_captured": self.stats.evidence_captured,
            "elapsed_seconds": round(elapsed, 1),
            "avg_fps": round(self.stats.frames_processed / elapsed, 1) if elapsed > 0 else 0,
            "running": self._running,
        }


class PatrolManager:
    """管理多个巡逻引擎（多车道）"""

    def __init__(self, pipeline: LPRPipeline):
        self.pipeline = pipeline
        self.engines: Dict[str, HighwayPatrolEngine] = {}
        self._lock = threading.Lock()

    def create_engine(
        self,
        stream_id: str,
        channel_id: str = "",
        device_id: str = "",
        **kwargs,
    ) -> HighwayPatrolEngine:
        """创建并注册巡逻引擎"""
        with self._lock:
            if stream_id in self.engines:
                return self.engines[stream_id]

            engine = HighwayPatrolEngine(
                pipeline=self.pipeline,
                tracker=kwargs.get("tracker"),
                violation_detector=kwargs.get("violation_detector"),
                evidence_manager=kwargs.get("evidence_manager"),
                db_manager=kwargs.get("db_manager"),
                stream_id=stream_id,
                channel_id=channel_id,
                device_id=device_id,
            )
            self.engines[stream_id] = engine
            return engine

    def start_engine(self, stream_id: str, video_manager: VideoStreamManager) -> bool:
        """启动指定巡逻引擎"""
        with self._lock:
            engine = self.engines.get(stream_id)
        if engine:
            return engine.start(video_manager)
        return False

    def stop_engine(self, stream_id: str):
        """停止指定巡逻引擎"""
        with self._lock:
            engine = self.engines.get(stream_id)
        if engine:
            engine.stop()

    def stop_all(self):
        """停止所有巡逻引擎"""
        with self._lock:
            for engine in self.engines.values():
                engine.stop()
            self.engines.clear()

    def get_all_stats(self) -> Dict[str, Any]:
        """获取所有引擎统计"""
        with self._lock:
            return {sid: engine.get_stats() for sid, engine in self.engines.items()}

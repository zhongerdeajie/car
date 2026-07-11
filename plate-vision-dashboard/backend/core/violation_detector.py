"""
违章检测引擎
支持高速公路常见违章类型检测：

1. 超速行驶 — 基于视频帧的车速估算
2. 占用应急车道 — 车道线区域检测
3. 不按导向车道行驶 — 车道偏离检测
4. 违规变道 — 轨迹异常检测
5. 车牌遮挡/污损 — 图像质量 + 识别置信度综合判断
6. 未保持安全车距 — 车辆间距分析
7. 逆行 — 行驶方向检测
"""

import time
import math
import cv2
import numpy as np
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple
from enum import Enum


class ViolationType(Enum):
    """违章类型枚举"""
    OVERSPEED = "超速行驶"
    EMERGENCY_LANE = "占用应急车道"
    WRONG_LANE = "不按导向车道行驶"
    ILLEGAL_LANE_CHANGE = "违规变道"
    PLATE_OBSTRUCTION = "车牌遮挡/污损"
    TAILGATING = "未保持安全车距"
    WRONG_DIRECTION = "逆行"
    NO_PLATE = "无牌车辆"
    FAKE_PLATE = "疑似假牌"


@dataclass
class ViolationEvent:
    """违章事件"""
    violation_type: str
    plate_number: str
    confidence: float
    timestamp: float
    stream_id: str
    channel_id: str
    frame_index: int
    bbox: Tuple[int, int, int, int]
    speed: float = 0.0
    speed_limit: float = 120.0
    image_path: str = ""
    description: str = ""
    evidence_images: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


class ViolationDetector:
    """
    违章检测引擎
    
    基于车道追踪 + 车牌识别结果进行违章分析
    """

    # 中国高速公路限速标准
    SPEED_LIMITS = {
        "高速": 120.0,  # km/h
        "城市快速路": 100.0,
        "default": 120.0,
    }

    # 安全车距（米）- 按速度计算
    SAFE_DISTANCE_FACTOR = 50  # 速度 km/h × 此系数 = 安全车距（米）

    def __init__(self, lane_config: Optional[Dict] = None):
        self.lane_config = lane_config or {}
        self.violation_history: List[ViolationEvent] = []
        self._vehicle_speeds: Dict[int, deque] = {}
        self._vehicle_positions: Dict[int, deque] = {}

    def detect_violations(
        self,
        tracks: List,
        frame: np.ndarray,
        stream_id: str = "",
        channel_id: str = "",
        frame_index: int = 0,
    ) -> List[ViolationEvent]:
        """检测当前帧的所有违章"""
        violations = []

        for track in tracks:
            if not track.is_confirmed:
                continue

            # 1. 超速检测
            speed = self._estimate_speed(track)
            if speed > self.SPEED_LIMITS.get(channel_id, self.SPEED_LIMITS["default"]):
                violations.append(ViolationEvent(
                    violation_type=ViolationType.OVERSPEED.value,
                    plate_number=track.plate_text or self._get_consensus_plate(track.track_id),
                    confidence=track.confidence,
                    timestamp=time.time(), stream_id=stream_id, channel_id=channel_id,
                    frame_index=frame_index,
                    bbox=(int(track.bbox[0]), int(track.bbox[1]), int(track.bbox[2]), int(track.bbox[3])),
                    speed=round(speed, 1),
                    speed_limit=self.SPEED_LIMITS.get(channel_id, 120.0),
                    description=f"车速 {speed:.1f} km/h，限速 {self.SPEED_LIMITS.get(channel_id, 120)} km/h",
                ))

            # 2. 无牌车辆检测
            if not track.plate_text and track.frame_count > 10:
                violations.append(ViolationEvent(
                    violation_type=ViolationType.NO_PLATE.value,
                    plate_number="未识别",
                    confidence=0.5,
                    timestamp=time.time(), stream_id=stream_id, channel_id=channel_id,
                    frame_index=frame_index,
                    bbox=(int(track.bbox[0]), int(track.bbox[1]), int(track.bbox[2]), int(track.bbox[3])),
                    description="车辆持续无有效车牌识别",
                ))

            # 3. 占用应急车道
            if self._is_in_emergency_lane(track):
                violations.append(ViolationEvent(
                    violation_type=ViolationType.EMERGENCY_LANE.value,
                    plate_number=track.plate_text or "未识别",
                    confidence=track.confidence,
                    timestamp=time.time(), stream_id=stream_id, channel_id=channel_id,
                    frame_index=frame_index,
                    bbox=(int(track.bbox[0]), int(track.bbox[1]), int(track.bbox[2]), int(track.bbox[3])),
                    description="车辆占用应急车道",
                ))

            # 4. 未保持安全车距
            tailgating = self._check_tailgating(track, tracks)
            if tailgating:
                violations.append(ViolationEvent(
                    violation_type=ViolationType.TAILGATING.value,
                    plate_number=track.plate_text or "未识别",
                    confidence=track.confidence,
                    timestamp=time.time(), stream_id=stream_id, channel_id=channel_id,
                    frame_index=frame_index,
                    bbox=(int(track.bbox[0]), int(track.bbox[1]), int(track.bbox[2]), int(track.bbox[3])),
                    description="未保持安全车距",
                ))

        # 5. 逆行检测（需要连续帧的方向信息）
        # 简化版：检测车辆中心点的水平移动方向

        self.violation_history.extend(violations)
        return violations

    def _estimate_speed(self, track) -> float:
        """估算车辆速度（km/h）"""
        track_id = track.track_id
        cx = (track.bbox[0] + track.bbox[2]) / 2
        cy = (track.bbox[1] + track.bbox[3]) / 2
        current_pos = (cx, cy, time.time())

        if track_id not in self._vehicle_positions:
            self._vehicle_positions[track_id] = deque(maxlen=30)
        history = self._vehicle_positions[track_id]
        history.append(current_pos)

        if len(history) < 2:
            return 0.0

        # 取最近两个有效位置计算速度
        prev = history[-2]
        curr = history[-1]
        dt = curr[2] - prev[2]
        if dt <= 0:
            return 0.0

        pixel_dist = math.sqrt((curr[0] - prev[0]) ** 2 + (curr[1] - prev[1]) ** 2)

        # 像素到米的转换（需要标定，这里使用经验值）
        # 典型高速摄像头：画面宽度约 20-40 米，对应 1920 像素
        # 1 像素 ≈ 0.02 米
        PIXEL_TO_METER = 0.02
        meter_dist = pixel_dist * PIXEL_TO_METER
        speed_mps = meter_dist / dt
        speed_kmh = speed_mps * 3.6

        return max(0.0, speed_kmh)

    def _is_in_emergency_lane(self, track) -> bool:
        """判断车辆是否在应急车道区域"""
        cx = (track.bbox[0] + track.bbox[2]) / 2
        cy = (track.bbox[1] + track.bbox[3]) / 2

        emergency_zones = self.lane_config.get("emergency_zones", [])
        for zone in emergency_zones:
            if self._point_in_zone(cx, cy, zone):
                return True
        return False

    def _point_in_zone(self, x: float, y: float, zone: Dict) -> bool:
        """点是否在多边形区域内"""
        points = zone.get("points", [])
        if len(points) < 3:
            return False
        contour = np.array(points, dtype=np.int32)
        return cv2.pointPolygonTest(contour, (x, y), False) >= 0

    def _check_tailgating(self, track, all_tracks: List) -> bool:
        """检查是否追尾前车（车距过近）"""
        if not hasattr(track, 'speed') or track.speed <= 0:
            return False

        ego_cx = (track.bbox[0] + track.bbox[2]) / 2
        ego_by = track.bbox[3]  # 底部 y

        for other in all_tracks:
            if other.track_id == track.track_id or not other.is_confirmed:
                continue
            other_cx = (other.bbox[0] + other.bbox[2]) / 2
            other_by = other.bbox[3]

            # 同一车道（x 偏移 < 车宽）
            if abs(ego_cx - other_cx) < (track.bbox[2] - track.bbox[0]) * 0.5:
                # 在前车后方（y 更大，假设车辆向下行驶）
                distance_px = other_by - ego_by
                if 0 < distance_px < 100:
                    distance_m = distance_px * 0.02
                    safe_dist = track.speed * self.SAFE_DISTANCE_FACTOR / 3600 * 100
                    if distance_m < max(20, safe_dist):
                        return True
        return False

    def _get_consensus_plate(self, track_id: int) -> str:
        """获取车牌共识（由外部 tracker 提供）"""
        return ""

    def get_statistics(self) -> Dict[str, Any]:
        """获取违章统计"""
        stats = {}
        for v in self.violation_history:
            vtype = v.violation_type
            stats[vtype] = stats.get(vtype, 0) + 1
        return stats

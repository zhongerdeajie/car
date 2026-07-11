"""
车辆追踪模块
基于 SORT (Simple Online and Realtime Tracking) 算法
为高速公路场景提供车辆级追踪能力
"""

import numpy as np
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any
from collections import deque
import math


@dataclass
class Track:
    """追踪目标"""
    track_id: int
    bbox: np.ndarray          # [x1, y1, x2, y2]
    confidence: float
    plate_text: str = ""
    plate_history: deque = field(default_factory=deque)
    frame_count: int = 0
    age: int = 0              # 存活帧数
    hit_streak: int = 0       # 连续命中帧数
    time_since_update: int = 0
    lane_id: str = ""
    speed: float = 0.0        # km/h
    direction: str = ""       # up/down
    first_seen_time: float = 0.0
    last_seen_time: float = 0.0
    is_confirmed: bool = False
    violation_flags: List[str] = field(default_factory=list)


def iou_batch(bb_test: np.ndarray, bb_gt: np.ndarray) -> np.ndarray:
    """计算两组框的 IoU 矩阵"""
    bb_gt = np.expand_dims(bb_gt, 0)
    bb_test = np.expand_dims(bb_test, 1)

    xx1 = np.maximum(bb_test[..., 0], bb_gt[..., 0])
    yy1 = np.maximum(bb_test[..., 1], bb_gt[..., 1])
    xx2 = np.minimum(bb_test[..., 2], bb_gt[..., 2])
    yy2 = np.minimum(bb_test[..., 3], bb_gt[..., 3])

    w = np.maximum(0., xx2 - xx1)
    h = np.maximum(0., yy2 - yy1)
    wh = w * h

    area_gt = (bb_gt[..., 2] - bb_gt[..., 0]) * (bb_gt[..., 3] - bb_gt[..., 1])
    area_test = (bb_test[..., 2] - bb_test[..., 0]) * (bb_test[..., 3] - bb_test[..., 1])
    union = area_test + area_gt - wh
    iou = np.where(union > 0, wh / union, 0.0)
    return iou


class KalmanBoxTracker:
    """卡尔曼滤波追踪器"""

    count = 0

    def __init__(self, bbox: np.ndarray):
        self.kalman = self._init_kalman()
        self.kalman.statePre = np.array([
            bbox[0], bbox[1], bbox[2], bbox[3],
            0, 0, 0, 0
        ]).reshape(8, 1)

        self.kalman.statePost = self.kalman.statePre.copy()
        self.bbox = bbox.copy()
        self.time_since_update = 0
        self.id = KalmanBoxTracker.count
        KalmanBoxTracker.count += 1
        self.history = []
        self.hits = 0
        self.hit_streak = 0
        self.age = 0

    def _init_kalman(self):
        kf = cv2.KalmanFilter(dynamParams=8, measureParams=4)
        # 状态转移矩阵
        dt = 1.0
        kf.transitionMatrix = np.array([
            [1, 0, 0, 0, dt, 0, 0, 0],
            [0, 1, 0, 0, 0, dt, 0, 0],
            [0, 0, 1, 0, 0, 0, dt, 0],
            [0, 0, 0, 1, 0, 0, 0, dt],
            [0, 0, 0, 0, 1, 0, 0, 0],
            [0, 0, 0, 0, 0, 1, 0, 0],
            [0, 0, 0, 0, 0, 0, 1, 0],
            [0, 0, 0, 0, 0, 0, 0, 1],
        ], dtype=np.float32)
        # 测量矩阵
        kf.measurementMatrix = np.array([
            [1, 0, 0, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 0, 0, 0],
            [0, 0, 0, 1, 0, 0, 0, 0],
        ], dtype=np.float32)
        # 过程噪声
        kf.processNoiseCov = np.eye(8, dtype=np.float32) * 0.05
        # 测量噪声
        kf.measurementNoiseCov = np.eye(4, dtype=np.float32) * 0.1
        # 后验误差
        kf.errorCovPost = np.eye(8, dtype=np.float32) * 1.0
        return kf

    def update(self, bbox: np.ndarray):
        self.kalman.correct(bbox.reshape(4, 1).astype(np.float32))
        self.hit_streak += 1
        self.hits += 1
        self.time_since_update = 0
        self.bbox = bbox.copy()

    def predict(self) -> np.ndarray:
        prediction = self.kalman.predict()
        self.age += 1
        self.time_since_update += 1
        if self.time_since_update > 0:
            self.hit_streak = 0
        self.bbox = prediction[:4].reshape(-1).copy()
        return self.bbox.copy()

    def get_state(self) -> np.ndarray:
        return self.bbox.copy()


class VehicleTracker:
    """
    车辆追踪器

    基于卡尔曼滤波 + 匈牙利匹配的 SORT 算法
    为每个追踪到的车辆维护车牌识别历史
    """

    def __init__(
        self,
        max_age: int = 30,           # 最大未更新帧数
        min_hits: int = 3,           # 确认追踪所需的最小命中数
        iou_threshold: float = 0.3,  # IOU 匹配阈值
        max_plate_history: int = 10, # 车牌识别历史长度
    ):
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.max_plate_history = max_plate_history

        self.trackers: List[KalmanBoxTracker] = []
        self.tracks: Dict[int, Track] = {}
        self._next_id = 0
        self._frame_count = 0

    def update(self, detections: List[Dict]) -> List[Track]:
        """
        更新追踪状态

        Args:
            detections: 检测列表，每项含 bbox, confidence, plate_number

        Returns:
            当前活跃的追踪列表
        """
        self._frame_count += 1
        det_boxes = np.array([d["bbox"] for d in detections]) if detections else np.empty((0, 4))

        # 预测所有追踪器的新位置
        for trk in self.trackers:
            trk.predict()

        # 匹配
        if len(det_boxes) > 0 and len(self.trackers) > 0:
            trk_boxes = np.array([trk.get_state() for trk in self.trackers])
            iou_matrix = iou_batch(det_boxes, trk_boxes)

            matched_indices = self._linear_assignment(-iou_matrix, iou_threshold=self.iou_threshold)
        else:
            matched_indices = np.empty((0, 2), dtype=int)

        # 更新已匹配的追踪器
        unmatched_trackers = set(range(len(self.trackers)))
        matched_dets = set()

        for trk_idx, det_idx in matched_indices:
            self.trackers[trk_idx].update(det_boxes[det_idx])
            unmatched_trackers.discard(trk_idx)
            matched_dets.add(det_idx)

        # 为未匹配的检测创建新追踪器
        for det_idx in range(len(detections)):
            if det_idx not in matched_dets:
                bbox = det_boxes[det_idx]
                new_trk = KalmanBoxTracker(bbox)
                self.trackers.append(new_trk)

        # 清理过期追踪器
        self.trackers = [
            trk for trk in self.trackers
            if trk.time_since_update < self.max_age
        ]
        # 清理过期的 tracks
        active_ids = {trk.id for trk in self.trackers}
        expired = [tid for tid in self.tracks if tid not in active_ids]
        for tid in expired:
            del self.tracks[tid]

        # 构建 Track 对象
        result = []
        for trk in self.trackers:
            is_confirmed = trk.hit_streak >= self.min_hits
            track = self.tracks.get(trk.id)
            if track is None:
                track = Track(
                    track_id=trk.id,
                    bbox=trk.get_state(),
                    confidence=0.0,
                    first_seen_time=time.time(),
                )
                self.tracks[trk.id] = track

            track.bbox = trk.get_state()
            track.age = trk.age
            track.hit_streak = trk.hit_streak
            track.time_since_update = trk.time_since_update
            track.is_confirmed = is_confirmed
            track.last_seen_time = time.time()

            if is_confirmed:
                result.append(track)

        return result

    def _linear_assignment(self, cost_matrix: np.ndarray, iou_threshold: float):
        """匈牙利匹配算法"""
        from scipy.optimize import linear_sum_assignment
        try:
            row_ind, col_ind = linear_sum_assignment(cost_matrix)
            matches = []
            for r, c in zip(row_ind, col_ind):
                if cost_matrix[r, c] < -iou_threshold:
                    matches.append([r, c])
            return np.array(matches) if matches else np.empty((0, 2), dtype=int)
        except Exception:
            return np.empty((0, 2), dtype=int)

    def update_plate_info(self, track_id: int, plate_text: str, confidence: float):
        """更新追踪车辆的车牌识别信息"""
        if track_id in self.tracks:
            track = self.tracks[track_id]
            track.plate_text = plate_text
            track.plate_history.append({
                "text": plate_text, "confidence": confidence,
                "time": time.time(),
            })
            # 保留最近 N 条
            while len(track.plate_history) > self.max_plate_history:
                track.plate_history.popleft()
            track.confidence = confidence

    def get_consensus_plate(self, track_id: int) -> str:
        """获取追踪车辆的车牌共识（投票最多的车牌号）"""
        if track_id not in self.tracks:
            return ""
        history = self.tracks[track_id].plate_history
        if not history:
            return ""
        counter = {}
        for entry in history:
            if entry["text"] and entry["text"] != "未识别":
                counter[entry["text"]] = counter.get(entry["text"], 0) + 1
        if not counter:
            return ""
        return max(counter, key=counter.get)

    def get_stable_plate(self, track_id: int, min_consensus: int = 3) -> str:
        """获取稳定车牌（至少 min_consensus 次一致）"""
        if track_id not in self.tracks:
            return ""
        consensus = self.get_consensus_plate(track_id)
        if not consensus:
            return ""
        count = sum(1 for e in self.tracks[track_id].plate_history
                    if e["text"] == consensus)
        if count >= min_consensus:
            return consensus
        return ""

    def get_track(self, track_id: int) -> Optional[Track]:
        return self.tracks.get(track_id)

    @property
    def active_count(self) -> int:
        return len(self.tracks)

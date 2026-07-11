"""
系统监控与指标采集模块
提供 Prometheus 格式指标、性能监控、告警功能
"""

import time
import threading
from collections import deque, defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any
from datetime import datetime


@dataclass
class MetricSnapshot:
    """指标快照"""
    timestamp: float
    inference_count: int = 0
    inference_total_ms: float = 0.0
    plate_count: int = 0
    violation_count: int = 0
    error_count: int = 0
    quality_rejection_count: int = 0
    active_streams: int = 0
    active_tracks: int = 0
    queue_depth: int = 0


class MetricsCollector:
    """
    指标采集器
    
    采集维度：
    1. 推理性能 — 延迟、吞吐量、QPS
    2. 识别质量 — 各类型车牌识别率、置信度分布
    3. 系统资源 — CPU、内存、GPU、队列深度
    4. 业务指标 — 违章率、证据抓拍成功率
    """

    def __init__(self, max_history: int = 3600):
        self._lock = threading.Lock()
        self._max_history = max_history

        # 时序数据（滑动窗口）
        self.inference_times: deque = deque(maxlen=max_history)
        self.inference_counts: deque = deque(maxlen=max_history)
        self.plate_counts: deque = deque(maxlen=max_history)
        self.violation_counts: deque = deque(maxlen=max_history)
        self.error_counts: deque = deque(maxlen=max_history)
        self.quality_rejections: deque = deque(maxlen=max_history)
        self.timestamps: deque = deque(maxlen=max_history)

        # 累计计数器
        self.total_inferences = 0
        self.total_plates = 0
        self.total_violations = 0
        self.total_errors = 0
        self.total_quality_rejections = 0

        # 分类统计
        self.plate_type_stats: Dict[str, int] = defaultdict(int)
        self.violation_type_stats: Dict[str, int] = defaultdict(int)
        self.plate_color_stats: Dict[str, int] = defaultdict(int)

        # 延迟分位数
        self.latency_p50 = 0.0
        self.latency_p95 = 0.0
        self.latency_p99 = 0.0

        # 错误日志
        self.recent_errors: deque = deque(maxlen=100)

        # 启动时间
        self.start_time = time.time()

    def record_inference(self, latency_ms: float, plate_count: int = 0,
                         violations: int = 0, errors: int = 0,
                         quality_rejections: int = 0):
        """记录一次推理"""
        now = time.time()
        with self._lock:
            self.total_inferences += 1
            self.total_plates += plate_count
            self.total_violations += violations
            self.total_errors += errors
            self.total_quality_rejections += quality_rejections

            self.inference_times.append(latency_ms)
            self.inference_counts.append(1)
            self.plate_counts.append(plate_count)
            self.violation_counts.append(violations)
            self.error_counts.append(errors)
            self.quality_rejections.append(quality_rejections)
            self.timestamps.append(now)

            # 更新分位数
            self._update_percentiles()

    def record_plate_type(self, plate_type: str):
        """记录车牌类型"""
        with self._lock:
            self.plate_type_stats[plate_type] += 1

    def record_violation_type(self, violation_type: str):
        """记录违章类型"""
        with self._lock:
            self.violation_type_stats[violation_type] += 1

    def record_plate_color(self, plate_color: str):
        """记录车牌颜色"""
        with self._lock:
            self.plate_color_stats[plate_color] += 1

    def record_error(self, error_msg: str, module: str = ""):
        """记录错误"""
        with self._lock:
            self.recent_errors.append({
                "time": datetime.now().isoformat(),
                "message": error_msg,
                "module": module,
            })

    def _update_percentiles(self):
        """更新延迟分位数"""
        if not self.inference_times:
            return
        sorted_times = sorted(self.inference_times)
        n = len(sorted_times)
        self.latency_p50 = sorted_times[int(n * 0.5)]
        self.latency_p95 = sorted_times[int(n * 0.95)]
        self.latency_p99 = sorted_times[int(n * 0.99)]

    def get_summary(self) -> Dict[str, Any]:
        """获取指标摘要"""
        elapsed = time.time() - self.start_time
        with self._lock:
            avg_latency = sum(self.inference_times) / len(self.inference_times) if self.inference_times else 0
            qps = self.total_inferences / elapsed if elapsed > 0 else 0
            return {
                "uptime_seconds": round(elapsed, 1),
                "total_inferences": self.total_inferences,
                "total_plates": self.total_plates,
                "total_violations": self.total_violations,
                "total_errors": self.total_errors,
                "total_quality_rejections": self.total_quality_rejections,
                "qps": round(qps, 2),
                "avg_latency_ms": round(avg_latency, 2),
                "latency_p50_ms": round(self.latency_p50, 2),
                "latency_p95_ms": round(self.latency_p95, 2),
                "latency_p99_ms": round(self.latency_p99, 2),
                "plate_type_stats": dict(self.plate_type_stats),
                "violation_type_stats": dict(self.violation_type_stats),
                "plate_color_stats": dict(self.plate_color_stats),
                "recent_errors": list(self.recent_errors)[-10:],
            }

    def to_prometheus_format(self) -> str:
        """导出 Prometheus 格式指标"""
        summary = self.get_summary()
        lines = [
            "# HELP lpr_inferences_total Total number of LPR inferences",
            f"lpr_inferences_total {summary['total_inferences']}",
            "",
            "# HELP lpr_plates_total Total number of plates detected",
            f"lpr_plates_total {summary['total_plates']}",
            "",
            "# HELP lpr_violations_total Total number of violations detected",
            f"lpr_violations_total {summary['total_violations']}",
            "",
            "# HELP lpr_errors_total Total number of errors",
            f"lpr_errors_total {summary['total_errors']}",
            "",
            "# HELP lpr_inference_duration_ms Inference latency in milliseconds",
            f"lpr_inference_duration_ms{{quantile=\"0.5\"}} {summary['latency_p50_ms']}",
            f"lpr_inference_duration_ms{{quantile=\"0.95\"}} {summary['latency_p95_ms']}",
            f"lpr_inference_duration_ms{{quantile=\"0.99\"}} {summary['latency_p99_ms']}",
            "",
            "# HELP lpr_qps Queries per second",
            f"lpr_qps {summary['qps']}",
            "",
        ]
        for ptype, count in summary.get("plate_type_stats", {}).items():
            lines.append(f'lpr_plates_by_type{{type="{ptype}"}} {count}')
        for vtype, count in summary.get("violation_type_stats", {}).items():
            lines.append(f'lpr_violations_by_type{{type="{vtype}"}} {count}')
        return "\n".join(lines)


# 全局指标采集器
metrics_collector = MetricsCollector()

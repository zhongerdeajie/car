"""
核心模块包
集成检测、识别、追踪、违章检测、证据链、合规检查、巡逻引擎、监控、交警集成
"""

from .quality import (
    PlateQualityAssessor, QualityReport, assess_plate_quality,
)
from .language_model import (
    CharacterLanguageModel, PlatePostProcessor, LMConfig,
    CONFUSION_PAIRS, build_post_processor_from_samples,
)
from .plate_classifier import (
    EnhancedPlateClassifier, PlateClassificationResult, classify_plate,
)
from .pipeline import (
    LPRPipeline, PlateDetection, PipelineResult,
)
from .video_stream import (
    VideoStream, VideoStreamManager, VideoFrame,
)
from .tracker import (
    VehicleTracker, KalmanBoxTracker, Track, iou_batch,
)
from .violation_detector import (
    ViolationDetector, ViolationEvent, ViolationType,
)
from .evidence import (
    EvidenceManager, EvidencePackage, EvidenceMetadata,
)
from .compliance import (
    GAComplianceChecker, GAComplianceConfig,
)
from .patrol import (
    HighwayPatrolEngine, PatrolManager, PatrolStats,
)
from .monitoring import (
    MetricsCollector, metrics_collector, MetricSnapshot,
)
from .integration import (
    PolicePlatformAdapter, PlatformConfig, MessageType, WebSocketNotifier,
)

__all__ = [
    "PlateQualityAssessor", "QualityReport", "assess_plate_quality",
    "CharacterLanguageModel", "PlatePostProcessor", "LMConfig",
    "CONFUSION_PAIRS", "build_post_processor_from_samples",
    "EnhancedPlateClassifier", "PlateClassificationResult", "classify_plate",
    "LPRPipeline", "PlateDetection", "PipelineResult",
    "VideoStream", "VideoStreamManager", "VideoFrame",
    "VehicleTracker", "KalmanBoxTracker", "Track", "iou_batch",
    "ViolationDetector", "ViolationEvent", "ViolationType",
    "EvidenceManager", "EvidencePackage", "EvidenceMetadata",
    "GAComplianceChecker", "GAComplianceConfig",
    "HighwayPatrolEngine", "PatrolManager", "PatrolStats",
    "MetricsCollector", "metrics_collector", "MetricSnapshot",
    "PolicePlatformAdapter", "PlatformConfig", "MessageType", "WebSocketNotifier",
]

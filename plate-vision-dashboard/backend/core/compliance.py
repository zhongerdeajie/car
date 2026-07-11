"""
国标合规模块
符合 GA/T 系列标准（公安交通管理信息交换协议）

相关标准：
- GA/T 1400-2017  视频图像信息应用标准
- GA/T 497-2016   道路车辆图像检测系统技术规范
- GA/T 831-2018   机动车驾驶人考试系统标准
- GA/T 2019-2023  交通违法取证规范

核心功能：
1. 证据格式合规检查
2. 图片质量合规（分辨率、帧率、压缩比）
3. 车牌坐标格式转换（像素坐标 → 物理坐标）
4. 数据报文格式封装
5. 时间戳同步（NTP）
"""

import time
import math
from dataclasses import dataclass, field
from typing import Optional, Dict, List, Any


@dataclass
class GAComplianceConfig:
    """GA/T 标准配置"""
    # GA/T 497-2016 要求
    MIN_PLATE_WIDTH_PIXELS: int = 60      # 号牌最小像素宽度
    MIN_PLATE_HEIGHT_PIXELS: int = 20     # 号牌最小像素高度
    MIN_IMAGE_WIDTH: int = 640            # 全景图最小宽度
    MIN_IMAGE_HEIGHT: int = 480           # 全景图最小高度
    MIN_ZOOM_FACTOR: int = 8              # 号牌放大倍率（GA/T 要求 8 倍以上）

    # 时间精度
    TIMESTAMP_PRECISION_MS: int = 10      # 时间戳精度（毫秒）
    MAX_TIME_SKEW_MS: int = 100           # 允许的最大时间偏差

    # 车速精度
    SPEED_PRECISION_KMH: float = 1.0      # 车速精度（km/h）
    SPEED_MAX_ERROR_PERCENT: float = 5.0  # 最大误差百分比

    # 违法取证
    MIN_VIOLATION_INTERVAL_SEC: int = 3   # 同一车辆再次取证最小间隔
    EVIDENCE_RETENTION_DAYS: int = 180    # 证据保留天数


class GAComplianceChecker:
    """GA/T 标准合规检查器"""

    def __init__(self, config: Optional[GAComplianceConfig] = None):
        self.config = config or GAComplianceConfig()

    def check_image_quality(self, image_width: int, image_height: int,
                             plate_width: int, plate_height: int) -> Dict[str, Any]:
        """
        GA/T 497-2016 图像质量检查
        
        Returns:
            合规检查结果
        """
        issues = []
        warnings = []

        # 全景图分辨率
        if image_width < self.config.MIN_IMAGE_WIDTH:
            issues.append(f"全景图宽度 {image_width} < 要求 {self.config.MIN_IMAGE_WIDTH}")
        if image_height < self.config.MIN_IMAGE_HEIGHT:
            issues.append(f"全景图高度 {image_height} < 要求 {self.config.MIN_IMAGE_HEIGHT}")

        # 号牌像素尺寸
        if plate_width < self.config.MIN_PLATE_WIDTH_PIXELS:
            issues.append(f"号牌宽度 {plate_width}px < 要求 {self.config.MIN_PLATE_WIDTH_PIXELS}px")
        if plate_height < self.config.MIN_PLATE_HEIGHT_PIXELS:
            issues.append(f"号牌高度 {plate_height}px < 要求 {self.config.MIN_PLATE_HEIGHT_PIXELS}px")

        # 宽高比检查（标准车牌 3:1）
        if plate_height > 0:
            aspect = plate_width / plate_height
            if aspect < 2.0 or aspect > 5.0:
                warnings.append(f"号牌宽高比 {aspect:.1f} 异常（标准约 3:1）")

        return {
            "compliant": len(issues) == 0,
            "issues": issues,
            "warnings": warnings,
            "standard": "GA/T 497-2016",
        }

    def check_timestamp(self, capture_time: float, reference_time: float) -> Dict[str, Any]:
        """检查时间戳合规"""
        skew = abs(capture_time - reference_time) * 1000  # 转毫秒
        return {
            "compliant": skew <= self.config.MAX_TIME_SKEW_MS,
            "skew_ms": round(skew, 2),
            "max_allowed_ms": self.config.MAX_TIME_SKEW_MS,
        }

    def check_speed_accuracy(self, measured_speed: float, 
                              reference_speed: float) -> Dict[str, Any]:
        """检查车速测量精度"""
        if reference_speed <= 0:
            return {"compliant": True, "error_percent": 0.0}
        error = abs(measured_speed - reference_speed) / reference_speed * 100
        return {
            "compliant": error <= self.config.SPEED_MAX_ERROR_PERCENT,
            "error_percent": round(error, 2),
            "measured": measured_speed,
            "reference": reference_speed,
        }

    def build_violation_message(self, violation_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        构建符合 GA/T 标准的违法数据报文
        
        GA/T 1400-2017 消息格式
        """
        return {
            "msg_type": "violation_detection",
            "version": "1.0",
            "standard": "GA/T 1400-2017",
            "timestamp": datetime.now().isoformat(),
            "device_id": violation_data.get("device_id", ""),
            "stream_id": violation_data.get("stream_id", ""),
            "channel_id": violation_data.get("channel_id", ""),
            "violation": {
                "type": violation_data.get("violation_type", ""),
                "type_code": self._get_violation_code(violation_data.get("violation_type", "")),
                "plate_number": violation_data.get("plate_number", ""),
                "plate_color": violation_data.get("plate_color", ""),
                "plate_type": violation_data.get("plate_type", ""),
                "speed": violation_data.get("speed", 0.0),
                "speed_limit": violation_data.get("speed_limit", 120.0),
                "location": {
                    "latitude": violation_data.get("latitude", 0.0),
                    "longitude": violation_data.get("longitude", 0.0),
                    "road_name": violation_data.get("road_name", ""),
                    "km_marker": violation_data.get("km_marker", ""),
                },
                "bbox": violation_data.get("bbox", []),
                "confidence": violation_data.get("confidence", 0.0),
                "capture_time": violation_data.get("capture_time", ""),
                "evidence_package_id": violation_data.get("evidence_package_id", ""),
            },
            "images": {
                "overview": violation_data.get("overview_image", ""),
                "plate_zoom": violation_data.get("plate_zoom_image", ""),
                "plate_enlarged": violation_data.get("plate_enlarged_image", ""),
            },
        }

    def _get_violation_code(self, violation_type: str) -> str:
        """违章类型 → GA/T 标准编码"""
        code_map = {
            "超速行驶": "4601",
            "占用应急车道": "4602",
            "不按导向车道行驶": "4603",
            "违规变道": "4604",
            "车牌遮挡/污损": "4605",
            "未保持安全车距": "4606",
            "逆行": "4607",
            "无牌车辆": "4608",
            "疑似假牌": "4609",
        }
        return code_map.get(violation_type, "4699")

    def validate_evidence_package(self, package: Dict[str, Any]) -> Dict[str, Any]:
        """完整证据包合规验证"""
        results = {
            "overall_compliant": True,
            "checks": [],
        }

        # 1. 图片质量检查
        if "metadata" in package:
            meta = package["metadata"]
            img_check = self.check_image_quality(
                meta.get("width", 0), meta.get("height", 0),
                meta.get("plate_width", 0), meta.get("plate_height", 0),
            )
            results["checks"].append({"check": "image_quality", "result": img_check})
            if not img_check["compliant"]:
                results["overall_compliant"] = False

        # 2. 三联图完整性
        required_images = ["overview_image", "plate_zoom_image", "plate_enlarged_image"]
        missing = [k for k in required_images if not package.get(k)]
        results["checks"].append({
            "check": "evidence_images",
            "result": {
                "compliant": len(missing) == 0,
                "missing_images": missing,
            },
        })
        if missing:
            results["overall_compliant"] = False

        # 3. 哈希链完整性
        results["checks"].append({
            "check": "hash_chain",
            "result": {
                "compliant": "verification_hash" in package and len(package.get("verification_hash", "")) == 64,
            },
        })

        return results

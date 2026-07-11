"""
车牌类型与颜色分类模块
增强版：文本启发式 + HSV色彩统计 + 综合置信度评估
"""

import cv2
import numpy as np
from dataclasses import dataclass, field
from typing import Optional, Dict, Tuple


@dataclass
class PlateClassificationResult:
    """车牌分类结果"""
    plate_type: str          # 普通车 / 新能源 / 特殊车辆 / 出入境 / 未知
    plate_color: str         # 蓝牌 / 黄牌 / 绿牌 / 白牌 / 未知
    type_confidence: float   # 类型判断置信度
    color_confidence: float  # 颜色判断置信度
    color_ratios: Dict[str, float] = field(default_factory=dict)  # 各颜色占比
    is_consistent: bool = True  # 类型与颜色是否一致


class EnhancedPlateClassifier:
    """
    增强版车牌分类器
    
    分类维度：
    1. 车牌类型 — 基于首字符规则 + 车牌长度 + 新能源格式特征
    2. 车牌颜色 — HSV 像素统计 + Lab 空间辅助判断
    
    一致性校验：
    - 新能源车牌应为绿牌
    - 普通车应为蓝牌或黄牌
    - 特殊车辆应为白牌
    """
    
    # 省份简称集合
    PROVINCE_CHARS = set("京沪粤渝冀鲁豫云辽黑湘皖闽赣苏浙川鄂桂陕甘青宁新蒙藏吉贵晋琼津")
    SPECIAL_CHARS = set("警学挂使领试超")
    HONG_KONG_MACAU = set("港澳")
    NEW_ENERGY_LETTERS = set("ABCDEF")
    ALPHANUMERIC = set("ABCDEFGHJKLMNPQRSTUVWXYZ0123456789")
    
    # HSV 颜色范围
    HSV_RANGES = {
        "蓝牌": {
            "lower": np.array([95, 50, 50]),
            "upper": np.array([130, 255, 255]),
            "weight": 1.0,
        },
        "黄牌": {
            "lower": np.array([15, 50, 50]),
            "upper": np.array([40, 255, 255]),
            "weight": 1.0,
        },
        "绿牌": {
            "lower": np.array([35, 30, 30]),
            "upper": np.array([90, 255, 255]),
            "weight": 1.0,
        },
        "白牌": {
            "lower": np.array([0, 0, 180]),
            "upper": np.array([180, 30, 255]),
            "weight": 0.8,  # 白牌在 HSV 中 V 高 S 低，容易被误判
        },
    }
    
    # 蓝牌白牌在 HSV 中的 V 通道阈值
    WHITE_V_THRESHOLD = 200
    WHITE_S_THRESHOLD = 40
    
    def __init__(self):
        pass
    
    def classify(self, plate_text: str, plate_image: np.ndarray) -> PlateClassificationResult:
        """
        综合分类车牌类型和颜色
        
        Args:
            plate_text: 识别出的车牌文字
            plate_image: 车牌区域 BGR 图像
            
        Returns:
            PlateClassificationResult
        """
        # 1. 类型判断
        plate_type, type_conf = self._classify_type(plate_text)
        
        # 2. 颜色判断
        plate_color, color_conf, color_ratios = self._classify_color(plate_image)
        
        # 3. 一致性校验
        is_consistent = self._check_consistency(plate_type, plate_color)
        
        # 如果不一致，根据置信度选择更可信的结果
        if not is_consistent:
            plate_type, plate_color = self._resolve_conflict(
                plate_type, plate_color, type_conf, color_conf
            )
        
        return PlateClassificationResult(
            plate_type=plate_type,
            plate_color=plate_color,
            type_confidence=round(type_conf, 4),
            color_confidence=round(color_conf, 4),
            color_ratios=color_ratios,
            is_consistent=is_consistent,
        )
    
    def _classify_type(self, plate_text: str) -> Tuple[str, float]:
        """判断车牌类型"""
        if not plate_text or plate_text == "未识别":
            return "未知", 0.0
        
        first = plate_text[0]
        
        # 省份简称 → 进一步判断新能源
        if first in self.PROVINCE_CHARS:
            if len(plate_text) >= 8 and len(plate_text) > 1 and plate_text[1] in self.NEW_ENERGY_LETTERS:
                # 验证后续字符
                rest = plate_text[2:]
                if all(c in self.ALPHANUMERIC for c in rest):
                    return "新能源", 0.95
                else:
                    return "新能源", 0.6  # 格式可能不完整
            else:
                return "普通车", 0.9
        
        # 特殊车辆
        elif first in self.SPECIAL_CHARS:
            return "特殊车辆", 0.85
        
        # 港澳出入境
        elif first in self.HONG_KONG_MACAU:
            return "出入境", 0.8
        
        return "未知", 0.1
    
    def _classify_color(self, plate_image: np.ndarray) -> Tuple[str, float, Dict[str, float]]:
        """
        判断车牌颜色
        
        方法：HSV 像素统计 + 自适应阈值
        
        Returns:
            (颜色, 置信度, 各颜色占比字典)
        """
        if plate_image is None or plate_image.size == 0:
            return "未知", 0.0, {}
        
        h, w = plate_image.shape[:2]
        
        # 提取中间 60% 区域，避免边框/铆钉干扰
        y_start = max(0, int(h * 0.15))
        y_end = min(h, int(h * 0.85))
        x_start = max(0, int(w * 0.08))
        x_end = min(w, int(w * 0.92))
        roi = plate_image[y_start:y_end, x_start:x_end]
        
        if roi.size == 0:
            return "未知", 0.0, {}
        
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        
        # 计算各颜色掩码的占比
        ratios = {}
        for color_name, range_cfg in self.HSV_RANGES.items():
            mask = cv2.inRange(hsv, range_cfg["lower"], range_cfg["upper"])
            ratio = np.count_nonzero(mask) / mask.size
            ratios[color_name] = round(ratio, 4)
        
        # 白牌特殊处理：V 高 + S 低
        v_channel = hsv[:, :, 2]
        s_channel = hsv[:, :, 1]
        white_pixels = np.sum((v_channel > self.WHITE_V_THRESHOLD) & (s_channel < self.WHITE_S_THRESHOLD))
        white_ratio = white_pixels / (hsv.shape[0] * hsv.shape[1])
        ratios["白牌"] = round(white_ratio, 4)
        
        # 取占比最高的颜色
        best_color = max(ratios, key=ratios.get)
        best_ratio = ratios[best_color]
        
        # 自适应阈值：根据颜色类型调整
        threshold_map = {
            "蓝牌": 0.12,
            "黄牌": 0.12,
            "绿牌": 0.10,
            "白牌": 0.15,
            "未知": 0.20,
        }
        threshold = threshold_map.get(best_color, 0.15)
        
        if best_ratio >= threshold:
            confidence = min(1.0, best_ratio / threshold)
            return best_color, round(confidence, 4), ratios
        else:
            return "未知", 0.0, ratios
    
    def _check_consistency(self, plate_type: str, plate_color: str) -> bool:
        """检查车牌类型与颜色是否一致"""
        consistency_rules = {
            "新能源": ["绿牌"],
            "普通车": ["蓝牌", "黄牌"],
            "特殊车辆": ["白牌"],
            "出入境": ["蓝牌", "黑牌"],
            "未知": ["蓝牌", "黄牌", "绿牌", "白牌", "未知"],
        }
        allowed = consistency_rules.get(plate_type, [])
        return plate_color in allowed or plate_color == "未知"
    
    def _resolve_conflict(
        self, plate_type: str, plate_color: str,
        type_conf: float, color_conf: float
    ) -> Tuple[str, str]:
        """当类型与颜色不一致时，根据置信度选择更可信的结果"""
        if type_conf > color_conf * 1.5:
            # 类型判断更可信，修正颜色
            color_hints = {
                "新能源": "绿牌",
                "特殊车辆": "白牌",
                "普通车": "蓝牌",
            }
            return plate_type, color_hints.get(plate_type, plate_color)
        else:
            # 颜色判断更可信，修正类型
            type_hints = {
                "绿牌": "新能源",
                "白牌": "特殊车辆",
                "蓝牌": "普通车",
                "黄牌": "普通车",
            }
            return type_hints.get(plate_color, plate_type), plate_color


def classify_plate(plate_text: str, plate_image: np.ndarray) -> Tuple[str, str]:
    """
    便捷函数：车牌类型+颜色分类
    兼容旧接口，返回 (plate_type, plate_color)
    """
    result = EnhancedPlateClassifier().classify(plate_text, plate_image)
    return result.plate_type, result.plate_color

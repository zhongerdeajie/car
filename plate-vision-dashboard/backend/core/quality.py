"""
车牌图像质量评估模块
在识别前评估图像质量，低质量图像拒绝识别或标记预警
"""

import cv2
import numpy as np
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class QualityReport:
    """单张车牌图像的质量评估报告"""
    blur_score: float = 0.0          # 清晰度分数 [0, 1]，1=最清晰
    brightness_score: float = 0.0    # 亮度适宜度 [0, 1]，1=最佳
    contrast_score: float = 0.0      # 对比度分数 [0, 1]，1=最佳
    angle_score: float = 0.0         # 角度评分 [0, 1]，1=正对
    aspect_score: float = 0.0        # 宽高比合理性 [0, 1]
    overall_score: float = 0.0       # 综合质量分 [0, 1]
    is_acceptable: bool = False       # 是否满足识别要求
    rejection_reason: str = ""        # 拒绝原因
    detail: dict = field(default_factory=dict)  # 详细指标


class PlateQualityAssessor:
    """
    车牌图像质量评估器
    
    评估维度：
    1. 清晰度 — 使用 Laplacian 方差（Variance of Laplacian）
    2. 亮度 — 灰度均值是否在合理范围
    3. 对比度 — 灰度标准差
    4. 倾斜角度 — 基于 Hough 直线检测或边缘方向分析
    5. 宽高比 — 车牌标准比例检查
    """
    
    # 中国车牌标准宽高比约 3:1（440mm × 140mm）
    STANDARD_ASPECT_RATIO = 3.14
    ASPECT_TOLERANCE = 1.5  # 允许偏差范围
    
    # 亮度合理范围（灰度均值）
    BRIGHTNESS_MIN = 40
    BRIGHTNESS_MAX = 220
    BRIGHTNESS_OPTIMAL = 120
    
    # 清晰度阈值（Laplacian 方差）
    # 经验值：> 500 清晰，100-500 一般，< 100 模糊
    BLUR_SHARP_THRESHOLD = 500
    BLUR_ACCEPTABLE_THRESHOLD = 150
    
    # 综合质量权重
    WEIGHT_BLUR = 0.35
    WEIGHT_BRIGHTNESS = 0.20
    WEIGHT_CONTRAST = 0.20
    WEIGHT_ANGLE = 0.15
    WEIGHT_ASPECT = 0.10
    
    def __init__(self):
        pass
    
    def assess(self, plate_image: np.ndarray) -> QualityReport:
        """
        对车牌裁剪图像进行全面质量评估
        
        Args:
            plate_image: BGR 格式车牌图像 (numpy array)
            
        Returns:
            QualityReport 包含各维度分数和综合结论
        """
        if plate_image is None or plate_image.size == 0:
            return QualityReport(
                is_acceptable=False,
                rejection_reason="图像为空"
            )
        
        h, w = plate_image.shape[:2]
        if h < 10 or w < 20:
            return QualityReport(
                is_acceptable=False,
                rejection_reason=f"图像尺寸过小: {w}x{h}"
            )
        
        gray = cv2.cvtColor(plate_image, cv2.COLOR_BGR2GRAY)
        
        # 1. 清晰度评估（Laplacian 方差法）
        blur_score = self._assess_blur(gray)
        
        # 2. 亮度评估
        brightness_score = self._assess_brightness(gray)
        
        # 3. 对比度评估
        contrast_score = self._assess_contrast(gray)
        
        # 4. 倾斜角度评估
        angle_score, angle_deg = self._assess_angle(gray)
        
        # 5. 宽高比评估
        aspect_score = self._assess_aspect_ratio(w, h)
        
        # 综合评分（加权平均）
        overall = (
            blur_score * self.WEIGHT_BLUR +
            brightness_score * self.WEIGHT_BRIGHTNESS +
            contrast_score * self.WEIGHT_CONTRAST +
            angle_score * self.WEIGHT_ANGLE +
            aspect_score * self.WEIGHT_ASPECT
        )
        
        # 判定是否可识别
        is_acceptable, reason = self._determine_acceptability(
            blur_score, brightness_score, contrast_score, angle_score
        )
        
        detail = {
            "laplacian_variance": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
            "gray_mean": float(np.mean(gray)),
            "gray_std": float(np.std(gray)),
            "angle_deg": angle_deg,
            "width": w,
            "height": h,
            "aspect_ratio": round(w / h, 2) if h > 0 else 0,
        }
        
        return QualityReport(
            blur_score=round(blur_score, 4),
            brightness_score=round(brightness_score, 4),
            contrast_score=round(contrast_score, 4),
            angle_score=round(angle_score, 4),
            aspect_score=round(aspect_score, 4),
            overall_score=round(overall, 4),
            is_acceptable=is_acceptable,
            rejection_reason=reason,
            detail=detail,
        )
    
    def _assess_blur(self, gray: np.ndarray) -> float:
        """使用 Laplacian 方差评估图像清晰度"""
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        variance = float(laplacian.var())
        
        if variance >= self.BLUR_SHARP_THRESHOLD:
            return 1.0
        elif variance >= self.BLUR_ACCEPTABLE_THRESHOLD:
            # 线性插值
            t = (variance - self.BLUR_ACCEPTABLE_THRESHOLD) / (
                self.BLUR_SHARP_THRESHOLD - self.BLUR_ACCEPTABLE_THRESHOLD
            )
            return max(0.3, t)
        else:
            # 模糊到完全不可用的映射
            t = variance / self.BLUR_ACCEPTABLE_THRESHOLD
            return max(0.0, min(0.3, t))
    
    def _assess_brightness(self, gray: np.ndarray) -> float:
        """评估亮度是否在合理范围"""
        mean_brightness = float(np.mean(gray))
        
        if self.BRIGHTNESS_MIN <= mean_brightness <= self.BRIGHTNESS_MAX:
            # 在合理范围内，越接近最优值分数越高
            dist_from_optimal = abs(mean_brightness - self.BRIGHTNESS_OPTIMAL)
            max_dist = max(
                abs(self.BRIGHTNESS_MIN - self.BRIGHTNESS_OPTIMAL),
                abs(self.BRIGHTNESS_MAX - self.BRIGHTNESS_OPTIMAL)
            )
            return max(0.3, 1.0 - (dist_from_optimal / max_dist) * 0.7)
        else:
            # 超出范围，严重过曝或过暗
            return 0.0
    
    def _assess_contrast(self, gray: np.ndarray) -> float:
        """评估对比度"""
        std = float(np.std(gray))
        
        # 对比度标准差合理范围：30-100
        if std >= 60:
            return 1.0
        elif std >= 20:
            t = (std - 20) / 40
            return max(0.2, t)
        else:
            return max(0.0, std / 20 * 0.2)
    
    def _assess_angle(self, gray: np.ndarray) -> tuple[float, float]:
        """
        评估车牌倾斜角度
        使用 Sobel + Hough 直线检测近似角度
        """
        # 使用 Sobel 边缘方向估计
        sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        
        # 统计主要边缘方向
        angles = np.arctan2(sobely, sobelx) * 180 / np.pi
        # 取接近水平（0°或180°）的边缘
        horizontal = np.abs(angles) < 30
        if np.sum(horizontal) > 10:
            mean_angle = float(np.mean(np.abs(angles[horizontal])))
        else:
            mean_angle = 45.0  # 无法检测，保守估计
        
        angle_deg = round(mean_angle, 1)
        
        # 角度评分：0°=1.0, 30°=0.3, >45°=0.0
        if mean_angle <= 5:
            return 1.0, angle_deg
        elif mean_angle <= 30:
            t = 1.0 - (mean_angle - 5) / 25 * 0.7
            return max(0.3, t), angle_deg
        else:
            return max(0.0, 0.3 - (mean_angle - 30) / 15 * 0.3), angle_deg
    
    def _assess_aspect_ratio(self, width: int, height: int) -> float:
        """评估宽高比是否接近标准车牌比例"""
        if height <= 0:
            return 0.0
        
        ratio = width / height
        diff = abs(ratio - self.STANDARD_ASPECT_RATIO)
        
        if diff <= 0.5:
            return 1.0
        elif diff <= 2.0:
            t = 1.0 - (diff - 0.5) / 1.5 * 0.7
            return max(0.3, t)
        else:
            return 0.0
    
    def _determine_acceptability(
        self, blur: float, brightness: float, contrast: float, angle: float
    ) -> tuple[bool, str]:
        """判定图像是否满足最低识别要求"""
        reasons = []
        
        if blur < 0.15:
            reasons.append(f"图像模糊(清晰度{blur:.2f})")
        if brightness < 0.15:
            reasons.append(f"亮度异常(分数{brightness:.2f})")
        if contrast < 0.15:
            reasons.append(f"对比度不足(分数{contrast:.2f})")
        if angle < 0.2:
            reasons.append(f"倾斜角度过大(分数{angle:.2f})")
        
        if reasons:
            return False, "; ".join(reasons)
        return True, ""


def assess_plate_quality(plate_image: np.ndarray) -> QualityReport:
    """便捷函数：评估单张车牌图像质量"""
    return PlateQualityAssessor().assess(plate_image)

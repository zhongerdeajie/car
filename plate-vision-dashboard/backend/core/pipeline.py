"""
车牌识别核心流水线模块
集成检测 → 质量评估 → 字符识别 → 语言模型纠错 → 类型/颜色分类
"""

import time
import threading
import numpy as np
import cv2
import tensorflow as tf
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any, Tuple

from .quality import QualityReport, PlateQualityAssessor
from .language_model import PlatePostProcessor, LMConfig
from .plate_classifier import EnhancedPlateClassifier, PlateClassificationResult


@dataclass
class PlateDetection:
    bbox: Tuple[int, int, int, int]
    confidence: float
    plate_number: str
    plate_type: str
    plate_color: str
    source: str
    quality: Optional[QualityReport] = None
    lm_result: Optional[Dict] = None
    classification: Optional[PlateClassificationResult] = None
    recognition_confidence: float = 0.0
    final_confidence: float = 0.0


@dataclass
class PipelineResult:
    success: bool
    filename: str
    image_width: int
    image_height: int
    detections: List[PlateDetection]
    plate_count: int
    inference_time_ms: float
    quality_rejection_count: int = 0
    error: Optional[str] = None
    model_info: Dict[str, Any] = field(default_factory=dict)


class LPRPipeline:
    def __init__(
        self,
        yolo_v3=None,
        yolo_green=None,
        plate_recognizer=None,
        enable_quality_filter=True,
        enable_lm_correction=True,
        quality_threshold=0.4,
        confidence_threshold=0.15,
        nms_iou_threshold=0.2,
        lm_config=None,
    ):
        self.yolo_v3 = yolo_v3
        self.yolo_green = yolo_green
        self.plate_recognizer = plate_recognizer
        self.enable_quality_filter = enable_quality_filter
        self.enable_lm_correction = enable_lm_correction
        self.quality_threshold = quality_threshold
        self.confidence_threshold = confidence_threshold
        self.nms_iou_threshold = nms_iou_threshold
        self.quality_assessor = PlateQualityAssessor()
        self.classifier = EnhancedPlateClassifier()
        self.lm_config = lm_config or LMConfig()
        self.post_processor = PlatePostProcessor(self.lm_config)
        self.chars = '_0123456789ABCDEFGHJKLMNPQRSTUVWXYZ京沪粤渝冀鲁豫云辽黑湘皖闽赣苏浙川鄂桂陕甘青宁新蒙藏吉贵晋琼津警学港澳挂使领试超'

    def set_language_model_samples(self, sample_plates: List[str]) -> None:
        self.post_processor.train_language_model(sample_plates)

    def process_image(self, image_bytes: bytes, filename: str = "") -> PipelineResult:
        start_time = time.time()
        img_bgr = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img_bgr is None:
            return PipelineResult(success=False, filename=filename, image_width=0, image_height=0, detections=[], plate_count=0, inference_time_ms=0, error="无法解码图片")
        h, w = img_bgr.shape[:2]
        if self.yolo_v3 is None and self.yolo_green is None:
            return PipelineResult(success=False, filename=filename, image_width=w, image_height=h, detections=[], plate_count=0, inference_time_ms=0, error="YOLO 检测模型未加载")
        try:
            raw_detections = self._run_detection(img_bgr)
            merged = self._nms_merge(raw_detections)
            detections = []
            quality_rejections = 0
            for det in merged:
                x1, y1, x2, y2 = det["bbox"]
                conf = det["confidence"]
                plate_img = img_bgr[y1:y2, x1:x2]
                if plate_img.size == 0:
                    continue
                quality = self.quality_assessor.assess(plate_img)
                if self.enable_quality_filter and not quality.is_acceptable:
                    quality_rejections += 1
                plate_text, rec_conf, char_probs = self._run_recognition(plate_img)
                if not plate_text:
                    plate_text = "未识别"
                lm_result = None
                if self.enable_lm_correction and plate_text != "未识别":
                    lm_result = self.post_processor.correct(plate_text, char_probs)
                    if lm_result and lm_result.get("corrected"):
                        plate_text = lm_result["corrected"]
                classification = self.classifier.classify(plate_text, plate_img)
                plate_type = classification.plate_type
                plate_color = classification.plate_color
                final_conf = conf * 0.3 + rec_conf * 0.5 + quality.overall_score * 0.2
                detections.append(PlateDetection(
                    bbox=(int(x1), int(y1), int(x2), int(y2)),
                    confidence=round(float(conf), 4),
                    plate_number=plate_text, plate_type=plate_type, plate_color=plate_color,
                    source=det["source"], quality=quality, lm_result=lm_result,
                    classification=classification,
                    recognition_confidence=round(float(rec_conf), 4),
                    final_confidence=round(float(final_conf), 4),
                ))
            elapsed_ms = round((time.time() - start_time) * 1000, 2)
            return PipelineResult(
                success=True, filename=filename, image_width=w, image_height=h,
                detections=detections, plate_count=len(detections),
                inference_time_ms=elapsed_ms, quality_rejection_count=quality_rejections,
                model_info={"detector": "双YOLO + NMS + 质量评估", "recognizer": "CCT V3 + LM纠错", "post_processing": "4-gram LM + 语法规则"},
            )
        except Exception as e:
            import traceback
            traceback.print_exc()
            return PipelineResult(success=False, filename=filename, image_width=w, image_height=h, detections=[], plate_count=0, inference_time_ms=round((time.time() - start_time) * 1000, 2), error=f"识别失败: {str(e)}")

    def _run_detection(self, img_bgr: np.ndarray) -> List[Dict]:
        results_map = {}
        def _thread_target(key, model):
            if model is None:
                results_map[key] = []
                return
            dets = []
            try:
                results = model(img_bgr, verbose=False)
                for result in results:
                    if result.boxes is None:
                        continue
                    for box in result.boxes:
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                        dets.append({"bbox": (x1, y1, x2, y2), "confidence": float(box.conf[0].cpu().numpy()), "source": key})
            except Exception as e:
                print(f"[WARN] {key} 检测失败: {e}")
            results_map[key] = dets
        threads = []
        if self.yolo_v3 is not None:
            t = threading.Thread(target=_thread_target, args=("v3", self.yolo_v3))
            threads.append(t)
        if self.yolo_green is not None:
            t = threading.Thread(target=_thread_target, args=("green", self.yolo_green))
            threads.append(t)
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        return results_map.get("v3", []) + results_map.get("green", [])

    def _nms_merge(self, raw_detections: List[Dict]) -> List[Dict]:
        filtered = [d for d in raw_detections if d["confidence"] >= self.confidence_threshold]
        filtered.sort(key=lambda x: x["confidence"], reverse=True)
        merged = []
        for det in filtered:
            is_duplicate = False
            for kept in merged:
                if self._iou(det["bbox"], kept["bbox"]) > self.nms_iou_threshold:
                    is_duplicate = True
                    break
            if not is_duplicate:
                merged.append(det)
        return merged

    def _iou(self, box1: Tuple, box2: Tuple) -> float:
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])
        inter = max(0, x2 - x1) * max(0, y2 - y1)
        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        union = area1 + area2 - inter
        return inter / union if union > 0 else 0.0

    def _run_recognition(self, plate_img: np.ndarray) -> Tuple[str, float, Optional[np.ndarray]]:
        if self.plate_recognizer is None:
            return "", 0.0, None
        try:
            resized = cv2.resize(plate_img, (128, 64))
            rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
            plate_input = np.expand_dims(rgb.astype(np.float32), axis=0)
            infer = self.plate_recognizer.signatures["serving_default"]
            output = infer(inputs=tf.constant(plate_input))
            plate_probs = output['plate'].numpy()[0]
            plate_text = self._decode_plate(plate_probs)
            non_pad = []
            for row in plate_probs:
                max_prob = float(np.max(row))
                if np.argmax(row) > 0:
                    non_pad.append(max_prob)
            rec_conf = float(np.mean(non_pad)) if non_pad else 0.0
            return plate_text, rec_conf, plate_probs
        except Exception as e:
            print(f"[WARN] 识别失败: {e}")
            return "", 0.0, None

    def _decode_plate(self, pred_probs: np.ndarray) -> str:
        indices = np.argmax(pred_probs, axis=-1)
        result = []
        for idx in indices:
            if idx < len(self.chars):
                char = self.chars[idx]
                if char != '_':
                    result.append(char)
        return ''.join(result)

    def to_dict(self, result: PipelineResult) -> Dict[str, Any]:
        return {
            "success": result.success,
            "result": {
                "filename": result.filename,
                "image_width": result.image_width,
                "image_height": result.image_height,
                "detections": [
                    {
                        "x1": d.bbox[0], "y1": d.bbox[1], "x2": d.bbox[2], "y2": d.bbox[3],
                        "confidence": d.confidence, "plate_number": d.plate_number,
                        "plate_type": d.plate_type, "plate_color": d.plate_color,
                        "source": d.source, "final_confidence": d.final_confidence,
                        "recognition_confidence": d.recognition_confidence,
                        "quality_score": d.quality.overall_score if d.quality else 0,
                        "is_quality_acceptable": d.quality.is_acceptable if d.quality else False,
                        "lm_corrections": d.lm_result.get("corrections", []) if d.lm_result else [],
                    }
                    for d in result.detections
                ],
                "plate_count": result.plate_count,
                "quality_rejection_count": result.quality_rejection_count,
                "inference_time_ms": result.inference_time_ms,
                "error": result.error,
                "model_info": result.model_info,
            }
        }

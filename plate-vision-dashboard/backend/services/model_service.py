"""
模型推理服务
集成 Ultralytics YOLO 进行车牌检测推理
提供图片上传、模型加载、结果解析等功能
"""

import os
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Optional, List

from core.config import get_model_path, get_latest_run_dir, settings


class ModelInferenceService:
    """
    模型推理服务类
    
    功能：
    - 加载 YOLO 模型权重
    - 执行车牌检测推理
    - 解析和格式化检测结果
    - 管理模型生命周期
    """
    
    def __init__(self):
        self.model = None
        self.current_model_path: Optional[Path] = None
        self.class_names = ["license_plate"]
    
    def load_model(self, model_type: str = "best") -> bool:
        """
        加载指定类型的模型
        
        Args:
            model_type: 模型类型 ("best" 或 "last")
            
        Returns:
            是否加载成功
        """
        model_path = get_model_path(model_type)
        
        if model_path is None:
            print(f"未找到 {model_type} 模型文件")
            return False
        
        try:
            from ultralytics import YOLO
            
            # 如果已经加载了相同模型，不重复加载
            if self.current_model_path == model_path and self.model is not None:
                return True
            
            print(f"正在加载模型: {model_path}")
            self.model = YOLO(str(model_path))
            self.current_model_path = model_path
            
            # 更新类别名称（从模型配置获取）
            if hasattr(self.model, 'names') and self.model.names:
                self.class_names = list(self.model.names.values())
            
            print("模型加载成功")
            return True
            
        except ImportError:
            print("错误: 未安装 ultralytics 库，请执行 pip install ultralytics")
            return False
        except Exception as e:
            print(f"模型加载失败: {e}")
            return False
    
    def predict_from_file(self, image_path: Path, 
                          confidence: float = None,
                          iou_threshold: float = None) -> dict:
        """
        对图片文件进行推理
        
        Args:
            image_path: 图片文件路径
            confidence: 置信度阈值（使用默认值如果为 None）
            iou_threshold: IoU 阈值（使用默认值如果为 None）
            
        Returns:
            推理结果字典
        """
        if not image_path.exists():
            return {
                "success": False,
                "result": None,
                "model_used": "",
                "error": f"图片文件不存在: {image_path}"
            }
        
        if self.model is None:
            if not self.load_model():
                return {
                    "success": False,
                    "result": None,
                    "model_used": "",
                    "error": "模型未加载且无法自动加载"
                }
        
        conf = confidence or settings.YOLO_CONFIDENCE_THRESHOLD
        iou = iou_threshold or settings.YOLO_IOU_THRESHOLD
        
        try:
            import time
            start_time = time.time()
            
            results = self.model(
                str(image_path),
                conf=conf,
                iou=iou,
                device=settings.INFERENCE_DEVICE,
                verbose=False
            )
            
            inference_time = (time.time() - start_time) * 1000
            
            result_data = self._parse_results(results[0], image_path)
            result_data["inference_time_ms"] = round(inference_time, 2)
            
            return {
                "success": True,
                "result": result_data,
                "model_used": str(self.current_model_path) if self.current_model_path else "",
                "error": None
            }
            
        except Exception as e:
            return {
                "success": False,
                "result": None,
                "model_used": str(self.current_model_path) if self.current_model_path else "",
                "error": f"推理失败: {str(e)}"
            }
    
    def predict_from_upload(self, file_content: bytes, 
                            filename: str,
                            confidence: float = None,
                            iou_threshold: float = None) -> dict:
        """
        从上传的文件内容进行推理
        
        Args:
            file_content: 文件字节数据
            filename: 原始文件名
            confidence: 置信度阈值
            iou_threshold: IoU 阈值
            
        Returns:
            推理结果字典
        """
        if self.model is None:
            if not self.load_model():
                return {
                    "success": False,
                    "result": None,
                    "model_used": "",
                    "error": "模型未加载"
                }
        
        conf = confidence or settings.YOLO_CONFIDENCE_THRESHOLD
        iou = iou_threshold or settings.YOLO_IOU_THRESHOLD
        
        temp_path = None
        
        try:
            import time
            
            # 保存上传的文件到临时目录
            suffix = Path(filename).suffix
            with tempfile.NamedTemporaryFile(
                delete=False, 
                suffix=suffix,
                dir=settings.TEMP_DIR
            ) as tmp:
                tmp.write(file_content)
                temp_path = Path(tmp.name)
            
            start_time = time.time()
            
            results = self.model(
                str(temp_path),
                conf=conf,
                iou=iou,
                device=settings.INFERENCE_DEVICE,
                verbose=False
            )
            
            total_time = (time.time() - start_time) * 1000
            
            result_data = self._parse_results(results[0], Path(filename))
            result_data["inference_time_ms"] = round(total_time, 2)
            
            return {
                "success": True,
                "result": result_data,
                "model_used": str(self.current_model_path) if self.current_model_path else "",
                "error": None
            }
            
        except Exception as e:
            return {
                "success": False,
                "result": None,
                "model_used": "",
                "error": f"推理失败: {str(e)}"
            }
        finally:
            if temp_path and temp_path.exists():
                try:
                    temp_path.unlink()
                except Exception:
                    pass
    
    def _parse_results(self, result, original_path: Path) -> dict:
        """
        解析 YOLO 推理结果
        
        Args:
            result: ultralytics Results 对象
            original_path: 原始图片路径
            
        Returns:
            格式化的结果字典
        """
        detections = []
        
        if result.boxes is not None:
            boxes = result.boxes
            
            for i in range(len(boxes)):
                box = boxes.xyxy[i].tolist()  # [x1, y1, x2, y2]
                conf = float(boxes.conf[i])
                cls_id = int(boxes.cls[i])
                
                class_name = self.class_names[cls_id] if cls_id < len(self.class_names) else f"class_{cls_id}"
                
                detections.append({
                    "x1": round(box[0], 2),
                    "y1": round(box[1], 2),
                    "x2": round(box[2], 2),
                    "y3": round(box[3], 2),
                    "confidence": round(conf, 4),
                    "class_id": cls_id,
                    "class_name": class_name
                })
        
        img_shape = result.orig_shape if hasattr(result, 'orig_shape') else (0, 0)
        
        return {
            "filename": original_path.name,
            "image_width": int(img_shape[1]) if len(img_shape) > 1 else 0,
            "image_height": int(img_shape[0]) if len(img_shape) > 0 else 0,
            "detections": detections,
            "inference_time_ms": 0,
            "preprocess_time_ms": getattr(result, 'speed', {}).get('preprocess', 0) if hasattr(result, 'speed') else 0,
            "postprocess_time_ms": getattr(result, 'speed', {}).get('postprocess', 0) if hasattr(result, 'speed') else 0,
            "plate_count": len(detections)
        }
    
    def get_available_models(self) -> List[dict]:
        """
        获取所有可用的模型列表
        
        Returns:
            模型信息列表
        """
        models = []
        run_dir = get_latest_run_dir()
        
        if run_dir is None:
            return models
        
        weights_dir = run_dir / "weights"
        
        if not weights_dir.exists():
            return models
        
        for model_type in ["best", "last"]:
            model_file = weights_dir / f"{model_type}.pt"
            
            if model_file.exists():
                try:
                    stat = model_file.stat()
                    size_mb = round(stat.st_size / (1024 * 1024), 2)
                    
                    models.append({
                        "name": f"{run_dir.name}/{model_type}.pt",
                        "type": model_type,
                        "path": str(model_file),
                        "size_mb": size_mb,
                        "modified_time": datetime.fromtimestamp(stat.st_mtime).isoformat(),
                        "exists": True
                    })
                except Exception:
                    pass
        
        return models
    
    def get_current_model_info(self) -> Optional[dict]:
        """
        获取当前加载的模型信息
        
        Returns:
            当前模型信息字典，如果没有加载则返回 None
        """
        if self.current_model_path is None or not self.current_model_path.exists():
            return None
        
        try:
            stat = self.current_model_path.stat()
            
            return {
                "name": self.current_model_path.name,
                "path": str(self.current_model_path),
                "size_mb": round(stat.st_size / (1024 * 1024), 2),
                "modified_time": datetime.fromtimestamp(stat.st_mtime).isoformat(),
                "loaded": True
            }
        except Exception:
            return None
    
    def unload_model(self):
        """卸载当前模型，释放内存"""
        if self.model is not None:
            del self.model
            self.model = None
            self.current_model_path = None
            print("模型已卸载")


# 创建全局服务实例
model_service = ModelInferenceService()

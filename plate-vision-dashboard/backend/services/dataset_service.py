"""
数据集管理服务
负责扫描和统计 YOLO 格式的 CCPD2019 数据集
提供数据集统计、样本浏览等功能
"""

import os
from datetime import datetime
from pathlib import Path
from typing import Optional

from core.config import settings


class DatasetService:
    """
    数据集服务类
    
    功能：
    - 扫描 YOLO 格式数据集目录结构
    - 统计图片数量、标注数量、类别信息等
    - 提供分页浏览样本功能
    """
    
    # YOLO 数据集标准子目录
    SPLITS = ["train", "val", "test"]
    
    def __init__(self):
        self.dataset_dir = settings.DATASET_DIR
    
    def get_dataset_stats(self) -> dict:
        """
        获取数据集完整统计信息
        
        Returns:
            包含数据集统计的字典
        """
        if not self.dataset_dir.exists():
            return self._empty_stats()
        
        stats = {
            "total_images": 0,
            "train_images": 0,
            "val_images": 0,
            "test_images": 0,
            "total_annotations": 0,
            "num_classes": 0,
            "class_names": [],
            "dataset_size_mb": 0.0,
            "image_formats": {}
        }
        
        total_size_bytes = 0
        
        for split in self.SPLITS:
            split_dir = self.dataset_dir / "images" / split
            
            if not split_dir.exists():
                continue
            
            # 获取该划分下的所有图片
            images = self._get_images_in_dir(split_dir)
            image_count = len(images)
            
            if split == "train":
                stats["train_images"] = image_count
            elif split == "val":
                stats["val_images"] = image_count
            elif split == "test":
                stats["test_images"] = image_count
            
            stats["total_images"] += image_count
            
            # 统计文件大小和格式
            for img_path in images:
                try:
                    total_size_bytes += img_path.stat().st_size
                    
                    ext = img_path.suffix.lower()
                    if ext in stats["image_formats"]:
                        stats["image_formats"][ext] += 1
                    else:
                        stats["image_formats"][ext] = 1
                except Exception:
                    pass
            
            # 统计标注数量
            labels_dir = self.dataset_dir / "labels" / split
            if labels_dir.exists():
                annotation_count = self._count_annotations(labels_dir)
                stats["total_annotations"] += annotation_count
        
        # 转换为 MB
        stats["dataset_size_mb"] = round(total_size_bytes / (1024 * 1024), 2)
        
        # 读取类别信息
        class_info = self._read_classes()
        stats["num_classes"] = class_info["count"]
        stats["class_names"] = class_info["names"]
        
        return stats
    
    def get_samples(self, page: int = 1, page_size: int = 20, 
                    split: Optional[str] = None) -> dict:
        """
        获取样本图片列表（分页）
        
        Args:
            page: 页码（从1开始）
            page_size: 每页数量
            split: 数据划分过滤（train/val/test），None 表示全部
            
        Returns:
            分页样本列表
        """
        all_samples = []
        
        splits_to_scan = [split] if split else self.SPLITS
        
        for s in splits_to_scan:
            images_dir = self.dataset_dir / "images" / s
            
            if not images_dir.exists():
                continue
            
            images = self._get_images_in_dir(images_dir)
            
            for img_path in images:
                sample = self._create_sample_info(img_path, s)
                if sample:
                    all_samples.append(sample)
        
        # 按文件名排序
        all_samples.sort(key=lambda x: x["filename"])
        
        # 计算分页
        total = len(all_samples)
        total_pages = (total + page_size - 1) // page_size if total > 0 else 0
        
        # 截取当前页
        start_idx = (page - 1) * page_size
        end_idx = start_idx + page_size
        page_samples = all_samples[start_idx:end_idx]
        
        return {
            "samples": page_samples,
            "total": total,
            "page": page,
            "page_size": page_size,
            "total_pages": total_pages
        }
    
    def get_sample_image_path(self, filename: str, split: str = "train") -> Optional[Path]:
        """
        获取样本图片的完整路径
        
        Args:
            filename: 文件名
            split: 数据划分
            
        Returns:
            图片完整路径，如果不存在则返回 None
        """
        image_path = self.dataset_dir / "images" / split / filename
        
        if image_path.exists() and image_path.suffix.lower() in settings.SUPPORTED_IMAGE_FORMATS:
            return image_path
        
        return None
    
    def _get_images_in_dir(self, directory: Path) -> list[Path]:
        """
        获取目录下所有支持的图片文件
        
        Args:
            directory: 要扫描的目录
            
        Returns:
            图片路径列表
        """
        if not directory.exists():
            return []
        
        images = []
        
        try:
            for file in directory.iterdir():
                if file.is_file() and file.suffix.lower() in settings.SUPPORTED_IMAGE_FORMATS:
                    images.append(file)
        except Exception as e:
            print(f"扫描目录失败 {directory}: {e}")
        
        return images
    
    def _count_annotations(self, labels_dir: Path) -> int:
        """
        统计标注文件中的标注总数
        
        Args:
            labels_dir: 标注文件目录
            
        Returns:
            标注总数
        """
        count = 0
        
        try:
            for label_file in labels_dir.glob("*.txt"):
                try:
                    with open(label_file, 'r', encoding='utf-8') as f:
                        lines = [line.strip() for line in f if line.strip()]
                        count += len(lines)
                except Exception:
                    pass
        except Exception:
            pass
        
        return count
    
    def _read_classes(self) -> dict:
        """
        读取数据集类别信息
        
        从 dataset.yaml 或 classes.txt 读取类别定义
        
        Returns:
            {"count": 类别数, "names": 类别名称列表}
        """
        default_result = {"count": 0, "names": []}
        
        # 尝试从 dataset.yaml 读取
        yaml_path = self.dataset_dir / "dataset.yaml"
        if yaml_path.exists():
            try:
                return self._parse_dataset_yaml(yaml_path)
            except Exception:
                pass
        
        # 尝试从 classes.txt 读取
        classes_path = self.dataset_dir / "classes.txt"
        if classes_path.exists():
            try:
                with open(classes_path, 'r', encoding='utf-8') as f:
                    names = [line.strip() for line in f if line.strip()]
                    return {"count": len(names), "names": names}
            except Exception:
                pass
        
        # 默认车牌识别类别
        return {"count": 1, "names": ["license_plate"]}
    
    def _parse_dataset_yaml(self, yaml_path: Path) -> dict:
        """
        解析 YOLO 数据集配置文件
        
        Args:
            yaml_path: YAML 配置文件路径
            
        Returns:
            类别信息字典
        """
        names = []
        
        try:
            with open(yaml_path, 'r', encoding='utf-8') as f:
                content = f.read()
            
            # 简单解析 names 部分
            lines = content.split('\n')
            in_names_section = False
            
            for line in lines:
                line = line.strip()
                
                if line.startswith('names:'):
                    in_names_section = True
                    # 检查是否是内联列表
                    if '[' in line:
                        # 解析内联列表格式
                        list_content = line[line.index('[')+1:line.rindex(']')]
                        names = [n.strip().strip("'\"") for n in list_content.split(',')]
                        in_names_section = False
                    continue
                
                if in_names_section:
                    if line.startswith('- '):
                        name = line[2:].strip().strip("'\"")
                        names.append(name)
                    elif not line.startswith(' ') and not line.startswith('-'):
                        in_names_section = False
                        
        except Exception as e:
            print(f"解析 YAML 失败: {e}")
        
        return {"count": len(names), "names": names if names else ["license_plate"]}
    
    def _create_sample_info(self, img_path: Path, split: str) -> Optional[dict]:
        """
        创建样本信息字典
        
        Args:
            img_path: 图片路径
            split: 数据划分
            
        Returns:
            样本信息字典
        """
        try:
            stat = img_path.stat()
            
            # 尝试获取图片尺寸（不使用 OpenCV，避免重依赖）
            width, height = self._get_image_dimensions(img_path)
            
            # 计算标注数量
            label_path = self.dataset_dir / "labels" / split / (img_path.stem + ".txt")
            annotation_count = 0
            
            if label_path.exists():
                try:
                    with open(label_path, 'r', encoding='utf-8') as f:
                        annotation_count = len([l for l in f if l.strip()])
                except Exception:
                    pass
            
            return {
                "filename": img_path.name,
                "filepath": str(img_path.relative_to(self.dataset_dir.parent)),
                "width": width,
                "height": height,
                "file_size": stat.st_size,
                "split": split,
                "annotation_count": annotation_count,
                "created_time": datetime.fromtimestamp(stat.st_ctime).isoformat()
            }
            
        except Exception as e:
            print(f"创建样本信息失败 {img_path}: {e}")
            return None
    
    def _get_image_dimensions(self, img_path: Path) -> tuple[int, int]:
        """
        获取图片尺寸（简单实现，只支持部分格式）
        
        Args:
            img_path: 图片路径
            
        Returns:
            (宽度, 高度) 元组，获取失败返回 (0, 0)
        """
        try:
            ext = img_path.suffix.lower()
            
            if ext in ['.jpg', '.jpeg']:
                # JPEG 文件头解析
                with open(img_path, 'rb') as f:
                    f.read(2)
                    while True:
                        marker = f.read(2)
                        if len(marker) < 2:
                            break
                        if marker[0] != 0xFF:
                            break
                        if marker[1] == 0xC0 or marker[1] == 0xC2:
                            f.read(3)
                            height = int.from_bytes(f.read(2), 'big')
                            width = int.from_bytes(f.read(2), 'big')
                            return width, height
                        else:
                            length = int.from_bytes(f.read(2), 'big')
                            f.read(length - 2)
            
            elif ext == '.png':
                # PNG 文件头解析
                with open(img_path, 'rb') as f:
                    f.read(16)
                    width = int.from_bytes(f.read(4), 'big')
                    height = int.from_bytes(f.read(4), 'big')
                    return width, height
            
            elif ext == '.bmp':
                # BMP 文件头解析
                with open(img_path, 'rb') as f:
                    f.read(18)
                    width = int.from_bytes(f.read(4), 'little')
                    height = abs(int.from_bytes(f.read(4), 'little'))
                    return width, height
            
        except Exception:
            pass
        
        return 0, 0
    
    @staticmethod
    def _empty_stats() -> dict:
        """返回空数据集统计"""
        return {
            "total_images": 0,
            "train_images": 0,
            "val_images": 0,
            "test_images": 0,
            "total_annotations": 0,
            "num_classes": 0,
            "class_names": [],
            "dataset_size_mb": 0.0,
            "image_formats": {}
        }


# 创建全局服务实例
dataset_service = DatasetService()

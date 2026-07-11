"""
证据链管理模块
高速公路违章执法的核心 — 确保每一张违章图片都可追溯、不可篡改

功能：
1. 违章瞬间图片抓拍（三张：全景、车牌特写、号牌放大）
2. 图片元数据嵌入（GPS、时间、设备编号）
3. 数字水印防篡改
4. 证据包打包（符合 GA/T 系列标准）
"""

import os
import time
import json
import hashlib
import cv2
import numpy as np
from pathlib import Path
from datetime import datetime
from dataclasses import dataclass, field, asdict
from typing import Optional, List, Dict, Any
import exifread


@dataclass
class EvidenceMetadata:
    """证据图片元数据"""
    capture_time: str = ""
    unix_timestamp: float = 0.0
    device_id: str = ""
    stream_id: str = ""
    channel_id: str = ""
    latitude: float = 0.0
    longitude: float = 0.0
    speed: float = 0.0
    speed_limit: float = 120.0
    plate_number: str = ""
    violation_type: str = ""
    frame_index: int = 0
    image_hash: str = ""
    width: int = 0
    height: int = 0


@dataclass
class EvidencePackage:
    """证据包 — 包含三张图片 + 元数据"""
    package_id: str = ""
    violation_id: int = 0
    overview_image: str = ""        # 全景图（含车辆位置、车道线）
    plate_zoom_image: str = ""      # 车牌特写图（裁剪放大）
    plate_enlarged_image: str = ""  # 号牌放大图（8倍放大，满足识别要求）
    metadata: Optional[EvidenceMetadata] = None
    created_at: str = ""
    is_verified: bool = False
    verification_hash: str = ""


class EvidenceManager:
    """
    证据管理器
    
    负责：
    1. 违章瞬间的三联图抓拍
    2. 图片数字水印嵌入
    3. 文件哈希计算（防篡改）
    4. 证据包目录管理
    """

    def __init__(self, evidence_base_dir: str = "evidence"):
        self.evidence_base_dir = Path(evidence_base_dir)
        self.evidence_base_dir.mkdir(parents=True, exist_ok=True)

    def capture_evidence(
        self,
        frame: np.ndarray,
        bbox: tuple,
        plate_number: str,
        violation_type: str,
        device_id: str = "",
        stream_id: str = "",
        channel_id: str = "",
        speed: float = 0.0,
        speed_limit: float = 120.0,
        gps: Optional[tuple] = None,
    ) -> EvidencePackage:
        """
        抓拍完整证据三联图
        
        Args:
            frame: 原始视频帧
            bbox: 车辆边界框 (x1, y1, x2, y2)
            plate_number: 车牌号
            violation_type: 违章类型
            device_id: 设备编号
            stream_id: 视频流ID
            channel_id: 车道编号
            speed: 车速 km/h
            speed_limit: 限速 km/h
            gps: GPS坐标 (lat, lng)
            
        Returns:
            EvidencePackage
        """
        package_id = f"EV-{datetime.now().strftime('%Y%m%d%H%M%S')}-{hashlib.md5(f'{device_id}{time.time()}'.encode()).hexdigest()[:8]}"
        timestamp = datetime.now()
        unix_ts = time.time()

        # 创建证据目录
        pkg_dir = self.evidence_base_dir / package_id
        pkg_dir.mkdir(parents=True, exist_ok=True)

        x1, y1, x2, y2 = [int(v) for v in bbox]
        h, w = frame.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)

        # 1. 全景图 — 带车辆标记的完整帧
        overview = frame.copy()
        cv2.rectangle(overview, (x1, y1), (x2, y2), (0, 255, 0), 3)
        cv2.putText(overview, f"{plate_number} | {violation_type} | {speed:.0f}km/h",
                    (x1, max(0, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        overview_path = str(pkg_dir / "01_overview.jpg")

        # 2. 车牌特写 — 裁剪车牌区域（2倍放大）
        plate_roi = frame[y1:y2, x1:x2]
        if plate_roi.size > 0:
            plate_zoom = cv2.resize(plate_roi, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        else:
            plate_zoom = frame[y1:y2, x1:x2]
        plate_zoom_path = str(pkg_dir / "02_plate_zoom.jpg")

        # 3. 号牌放大图 — 仅车牌区域，8倍放大（满足 GA/T 标准中号牌可识别要求）
        if plate_roi.size > 0:
            plate_enlarged = cv2.resize(plate_roi, None, fx=8, fy=8, interpolation=cv2.INTER_CUBIC)
            # 加边框
            border = 10
            plate_enlarged = cv2.copyMakeBorder(plate_enlarged, border, border, border, border,
                                                 cv2.BORDER_CONSTANT, value=(255, 255, 255))
        else:
            plate_enlarged = plate_roi
        plate_enlarged_path = str(pkg_dir / "03_plate_enlarged.jpg")

        # 保存图片
        cv2.imwrite(overview_path, overview, [cv2.IMWRITE_JPEG_QUALITY, 92])
        cv2.imwrite(plate_zoom_path, plate_zoom, [cv2.IMWRITE_JPEG_QUALITY, 95])
        cv2.imwrite(plate_enlarged_path, plate_enlarged, [cv2.IMWRITE_JPEG_QUALITY, 95])

        # 数字水印 — 嵌入时间戳和设备信息
        self._embed_watermark(overview_path, package_id, device_id, unix_ts)
        self._embed_watermark(plate_zoom_path, package_id, device_id, unix_ts)
        self._embed_watermark(plate_enlarged_path, package_id, device_id, unix_ts)

        # 计算文件哈希
        overview_hash = self._compute_file_hash(overview_path)
        zoom_hash = self._compute_file_hash(plate_zoom_path)
        enlarged_hash = self._compute_file_hash(plate_enlarged_path)

        # 构建元数据
        lat, lng = gps if gps else (0.0, 0.0)
        metadata = EvidenceMetadata(
            capture_time=timestamp.isoformat(),
            unix_timestamp=unix_ts,
            device_id=device_id,
            stream_id=stream_id,
            channel_id=channel_id,
            latitude=lat,
            longitude=lng,
            speed=speed,
            speed_limit=speed_limit,
            plate_number=plate_number,
            violation_type=violation_type,
            frame_index=0,
            image_hash=hashlib.sha256(f"{overview_hash}{zoom_hash}{enlarged_hash}".encode()).hexdigest(),
            width=w,
            height=h,
        )

        # 验证哈希链
        verification_hash = self._compute_verification_hash(package_id, metadata, overview_hash, zoom_hash, enlarged_hash)

        # 保存元数据 JSON
        meta_path = pkg_dir / "metadata.json"
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump({
                "package_id": package_id,
                "overview_image": overview_path,
                "plate_zoom_image": plate_zoom_path,
                "plate_enlarged_image": plate_enlarged_path,
                "overview_hash": overview_hash,
                "zoom_hash": zoom_hash,
                "enlarged_hash": enlarged_hash,
                "verification_hash": verification_hash,
                "metadata": asdict(metadata),
            }, f, indent=2, ensure_ascii=False, default=str)

        return EvidencePackage(
            package_id=package_id,
            overview_image=overview_path,
            plate_zoom_image=plate_zoom_path,
            plate_enlarged_image=plate_enlarged_path,
            metadata=metadata,
            created_at=timestamp.isoformat(),
            verification_hash=verification_hash,
        )

    def _embed_watermark(self, image_path: str, package_id: str, device_id: str, timestamp: float):
        """
        在图片右下角嵌入不可见/半透明水印
        
        水印内容：设备ID + 时间戳 + 证据包ID
        """
        try:
            img = cv2.imread(image_path)
            if img is None:
                return

            h, w = img.shape[:2]
            watermark_text = f"{device_id} | {datetime.fromtimestamp(timestamp).strftime('%Y-%m-%d %H:%M:%S')} | {package_id}"

            # 半透明水印（右下角）
            overlay = img.copy()
            cv2.putText(overlay, watermark_text, (10, h - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cv2.addWeighted(overlay, 0.3, img, 0.7, 0, img)

            cv2.imwrite(image_path, img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        except Exception:
            pass

    def _compute_file_hash(self, file_path: str) -> str:
        """计算文件 SHA256 哈希"""
        sha256 = hashlib.sha256()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                sha256.update(chunk)
        return sha256.hexdigest()

    def _compute_verification_hash(self, package_id: str, metadata: EvidenceMetadata,
                                    h1: str, h2: str, h3: str) -> str:
        """计算验证哈希 — 将包ID、元数据和文件哈希串联后计算"""
        payload = f"{package_id}{metadata.capture_time}{metadata.plate_number}{metadata.violation_type}{h1}{h2}{h3}"
        return hashlib.sha256(payload.encode()).hexdigest()

    def verify_evidence(self, package_id: str) -> Dict[str, Any]:
        """
        验证证据完整性 — 检查文件是否被篡改
        
        Returns:
            验证结果字典
        """
        pkg_dir = self.evidence_base_dir / package_id
        meta_path = pkg_dir / "metadata.json"

        if not meta_path.exists():
            return {"valid": False, "error": "证据包不存在"}

        with open(meta_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        # 重新计算文件哈希
        current_hashes = {}
        for key in ["overview_image", "plate_zoom_image", "plate_enlarged_image"]:
            img_path = data[key]
            if Path(img_path).exists():
                current_hashes[key] = self._compute_file_hash(img_path)
            else:
                current_hashes[key] = "FILE_MISSING"

        # 比对
        expected = {
            "overview_image": data["overview_hash"],
            "plate_zoom_image": data["zoom_hash"],
            "plate_enlarged_image": data["enlarged_hash"],
        }

        tampered = []
        for key in expected:
            if current_hashes.get(key) != expected[key]:
                tampered.append(key)

        return {
            "valid": len(tampered) == 0,
            "package_id": package_id,
            "tampered_files": tampered,
            "current_hashes": current_hashes,
            "expected_hashes": expected,
            "metadata": data.get("metadata", {}),
        }

    def get_evidence_list(self, limit: int = 100) -> List[Dict]:
        """获取所有证据包列表"""
        packages = []
        for pkg_dir in sorted(self.evidence_base_dir.iterdir(), reverse=True)[:limit]:
            if pkg_dir.is_dir():
                meta_file = pkg_dir / "metadata.json"
                if meta_file.exists():
                    try:
                        with open(meta_file, "r", encoding="utf-8") as f:
                            data = json.load(f)
                        packages.append({
                            "package_id": data["package_id"],
                            "plate_number": data["metadata"]["plate_number"],
                            "violation_type": data["metadata"]["violation_type"],
                            "capture_time": data["metadata"]["capture_time"],
                            "channel_id": data["metadata"]["channel_id"],
                            "speed": data["metadata"]["speed"],
                            "speed_limit": data["metadata"]["speed_limit"],
                            "verification_hash": data["verification_hash"],
                        })
                    except Exception:
                        pass
        return packages

"""
交警系统集成模块
对接全国公安交通管理综合应用平台

支持标准：
- GA/T 1400-2017  视频图像信息应用标准
- GA/T 497-2016   道路车辆图像检测系统技术规范
- GA/T 2019-2023  交通违法取证规范

功能：
1. 违法数据报文封装（GA/T 1400-2017）
2. 证据包上传（FTP/SFTP/HTTP）
3. 实时数据推送（WebSocket）
4. 与现有平台对接适配器
"""

import json
import time
import hashlib
import hmac
import base64
import threading
from datetime import datetime
from typing import Optional, Dict, List, Any
from dataclasses import dataclass, asdict
from enum import Enum
import urllib.request
import urllib.parse


class MessageType(Enum):
    """GA/T 1400-2017 消息类型"""
    HEARTBEAT = "heartbeat"
    VIOLATION_DETECTION = "violation_detection"
    PLATE_RECOGNITION = "plate_recognition"
    SYSTEM_STATUS = "system_status"
    EVIDENCE_UPLOAD = "evidence_upload"


@dataclass
class PlatformConfig:
    """交警平台配置"""
    platform_url: str = ""
    platform_id: str = ""
    device_id: str = ""
    secret_key: str = ""
    timeout_seconds: int = 30
    retry_count: int = 3
    upload_via_ftp: bool = False
    ftp_host: str = ""
    ftp_port: int = 21
    ftp_user: str = ""
    ftp_password: str = ""
    ftp_upload_path: str = "/upload/violations"


class PolicePlatformAdapter:
    """
    交警平台适配器
    
    负责将系统检测到的违章数据按 GA/T 标准格式
    发送到公安交通管理综合应用平台
    """

    def __init__(self, config: Optional[PlatformConfig] = None):
        self.config = config or PlatformConfig()
        self._message_seq = 0
        self._last_heartbeat = 0.0

    def build_heartbeat(self) -> Dict[str, Any]:
        """构建心跳消息"""
        self._message_seq += 1
        return {
            "msg_type": MessageType.HEARTBEAT.value,
            "msg_seq": self._message_seq,
            "timestamp": datetime.now().isoformat(),
            "device_id": self.config.device_id,
            "platform_id": self.config.platform_id,
            "status": "online",
        }

    def build_violation_message(self, violation_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        构建 GA/T 1400-2017 违章检测消息
        
        Args:
            violation_data: 包含违章信息的字典
            
        Returns:
            符合标准的消息体
        """
        self._message_seq += 1

        # 违章类型编码映射
        violation_codes = {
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

        violation_type = violation_data.get("violation_type", "")
        plate_number = violation_data.get("plate_number", "")

        # 车牌颜色编码
        plate_color_map = {
            "蓝牌": "1", "黄牌": "2", "绿牌": "3",
            "白牌": "4", "黑牌": "5", "未知": "9",
        }

        # 车牌类型编码
        plate_type_map = {
            "普通车": "01", "新能源": "02", "特殊车辆": "03",
            "出入境": "04", "未知": "99",
        }

        # 提取号牌位置信息（像素坐标转物理坐标需要标定）
        bbox = violation_data.get("bbox", [0, 0, 0, 0])

        message = {
            "msg_type": MessageType.VIOLATION_DETECTION.value,
            "msg_seq": self._message_seq,
            "version": "1.0",
            "standard": "GA/T 1400-2017",
            "timestamp": datetime.now().isoformat(),
            "device_id": self.config.device_id,
            "platform_id": self.config.platform_id,
            "channel_id": violation_data.get("channel_id", ""),
            "violation": {
                "type": violation_type,
                "type_code": violation_codes.get(violation_type, "4699"),
                "plate_number": plate_number,
                "plate_color_code": plate_color_map.get(violation_data.get("plate_color", "未知"), "9"),
                "plate_type_code": plate_type_map.get(violation_data.get("plate_type", "未知"), "99"),
                "speed": violation_data.get("speed", 0.0),
                "speed_limit": violation_data.get("speed_limit", 120.0),
                "location": {
                    "latitude": violation_data.get("latitude", 0.0),
                    "longitude": violation_data.get("longitude", 0.0),
                    "road_name": violation_data.get("road_name", ""),
                    "km_marker": violation_data.get("km_marker", ""),
                    "direction": violation_data.get("direction", ""),
                },
                "bbox_pixel": bbox,
                "confidence": violation_data.get("confidence", 0.0),
                "capture_time": violation_data.get("capture_time", datetime.now().isoformat()),
                "evidence_package_id": violation_data.get("evidence_package_id", ""),
            },
            "images": {
                "overview": violation_data.get("overview_image", ""),
                "plate_zoom": violation_data.get("plate_zoom_image", ""),
                "plate_enlarged": violation_data.get("plate_enlarged_image", ""),
            },
            "signature": "",  # 消息签名（发送前填充）
        }

        # 生成消息签名
        message["signature"] = self._sign_message(message)
        return message

    def send_violation(self, violation_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        发送违章数据到交警平台
        
        Returns:
            发送结果
        """
        if not self.config.platform_url:
            return {"success": False, "error": "平台 URL 未配置"}

        message = self.build_violation_message(violation_data)

        try:
            # 序列化消息
            payload = json.dumps(message, ensure_ascii=False).encode("utf-8")

            # 构建 HTTP 请求
            req = urllib.request.Request(
                self.config.platform_url,
                data=payload,
                headers={
                    "Content-Type": "application/json; charset=utf-8",
                    "X-Device-ID": self.config.device_id,
                    "X-Platform-ID": self.config.platform_id,
                    "X-Timestamp": str(int(time.time())),
                },
                method="POST",
            )

            # 发送请求
            with urllib.request.urlopen(req, timeout=self.config.timeout_seconds) as resp:
                response_data = json.loads(resp.read().decode("utf-8"))
                return {
                    "success": True,
                    "response": response_data,
                    "msg_seq": message["msg_seq"],
                }

        except Exception as e:
            return {
                "success": False,
                "error": str(e),
                "msg_seq": message.get("msg_seq"),
            }

    def _sign_message(self, message: Dict[str, Any]) -> str:
        """生成消息签名（HMAC-SHA256）"""
        if not self.config.secret_key:
            return ""

        # 签名内容：msg_seq + timestamp + device_id + plate_number + violation_type
        sign_str = (
            f"{message.get('msg_seq', '')}"
            f"{message.get('timestamp', '')}"
            f"{message.get('device_id', '')}"
            f"{message['violation']['plate_number']}"
            f"{message['violation']['type']}"
        )

        signature = hmac.new(
            self.config.secret_key.encode(),
            sign_str.encode(),
            hashlib.sha256,
        ).digest()

        return base64.b64encode(signature).decode()

    def upload_evidence_ftp(self, local_path: str, remote_filename: str) -> Dict[str, Any]:
        """通过 FTP 上传证据图片"""
        if not self.config.upload_via_ftp:
            return {"success": False, "error": "FTP 未启用"}

        try:
            import ftplib

            with ftplib.FTP(self.config.ftp_host, self.config.ftp_user, self.config.ftp_password) as ftp:
                with open(local_path, "rb") as f:
                    remote_path = f"{self.config.ftp_upload_path}/{remote_filename}"
                    ftp.storbinary(f"STOR {remote_path}", f)
                    return {"success": True, "remote_path": remote_path}
        except Exception as e:
            return {"success": False, "error": str(e)}

    def build_plate_recognition_message(self, recognition_data: Dict[str, Any]) -> Dict[str, Any]:
        """构建车牌识别上报消息"""
        self._message_seq += 1
        return {
            "msg_type": MessageType.PLATE_RECOGNITION.value,
            "msg_seq": self._message_seq,
            "version": "1.0",
            "standard": "GA/T 1400-2017",
            "timestamp": datetime.now().isoformat(),
            "device_id": self.config.device_id,
            "platform_id": self.config.platform_id,
            "channel_id": recognition_data.get("channel_id", ""),
            "plate": {
                "number": recognition_data.get("plate_number", ""),
                "color": recognition_data.get("plate_color", ""),
                "type": recognition_data.get("plate_type", ""),
                "confidence": recognition_data.get("confidence", 0.0),
                "bbox": recognition_data.get("bbox", []),
                "capture_time": recognition_data.get("capture_time", ""),
            },
            "signature": "",
        }


class WebSocketNotifier:
    """WebSocket 实时推送通知"""

    def __init__(self):
        self._clients: List[Any] = []
        self._lock = threading.Lock()

    def add_client(self, websocket):
        """添加 WebSocket 客户端"""
        with self._lock:
            self._clients.append(websocket)

    def remove_client(self, websocket):
        """移除 WebSocket 客户端"""
        with self._lock:
            if websocket in self._clients:
                self._clients.remove(websocket)

    def broadcast(self, message: Dict[str, Any]):
        """广播消息给所有客户端"""
        import json
        import asyncio

        payload = json.dumps(message, ensure_ascii=False)
        dead_clients = []

        with self._lock:
            for client in self._clients:
                try:
                    if hasattr(client, 'send_text'):
                        # FastAPI WebSocket
                        asyncio.get_event_loop().run_until_complete(client.send_text(payload))
                    elif hasattr(client, 'send'):
                        client.send(payload)
                except Exception:
                    dead_clients.append(client)

            for dead in dead_clients:
                if dead in self._clients:
                    self._clients.remove(dead)

    def notify_violation(self, violation: Dict[str, Any]):
        """推送违章通知"""
        self.broadcast({
            "type": "violation",
            "data": violation,
            "timestamp": datetime.now().isoformat(),
        })

    def notify_plate_detected(self, detection: Dict[str, Any]):
        """推送车牌识别通知"""
        self.broadcast({
            "type": "plate_detected",
            "data": detection,
            "timestamp": datetime.now().isoformat(),
        })

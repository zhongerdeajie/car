"""
视频流处理模块
支持 RTSP 流、本地视频文件、摄像头实时捕获
"""

import cv2
import numpy as np
import threading
import time
from typing import Optional, Dict, Any
from datetime import datetime
import queue
from dataclasses import dataclass, field


@dataclass
class VideoFrame:
    frame: np.ndarray
    timestamp: float
    frame_index: int
    source_id: str = ""
    channel_id: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


class VideoStream:
    """视频流读取器"""

    def __init__(self, source: str, channel_id: str = "",
                 reconnect_interval: float = 5.0, max_reconnect_attempts: int = 10):
        self.source = source
        self.channel_id = channel_id
        self.reconnect_interval = reconnect_interval
        self.max_reconnect_attempts = max_reconnect_attempts
        self._cap = None
        self._running = False
        self._thread = None
        self._frame_queue = queue.Queue(maxsize=30)
        self._frame_index = 0
        self._reconnect_count = 0
        self._lock = threading.Lock()

    def start(self) -> bool:
        if not self._open():
            return False
        self._running = True
        self._thread = threading.Thread(target=self._read_loop, daemon=True)
        self._thread.start()
        return True

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=3.0)
        self._release()

    def _open(self) -> bool:
        try:
            if self.source.isdigit():
                cap = cv2.VideoCapture(int(self.source))
            else:
                cap = cv2.VideoCapture(self.source)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            if cap.isOpened():
                self._cap = cap
                self._reconnect_count = 0
                return True
        except Exception as e:
            print(f"[VideoStream] 打开失败 {self.source}: {e}")
        return False

    def _release(self):
        if self._cap:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None

    def _read_loop(self):
        while self._running:
            if self._cap is None or not self._cap.isOpened():
                self._reconnect()
                time.sleep(self.reconnect_interval)
                continue
            try:
                ret, frame = self._cap.read()
                if not ret:
                    self._reconnect()
                    continue
                if frame is not None and frame.size > 0:
                    vf = VideoFrame(
                        frame=frame, timestamp=time.time(),
                        frame_index=self._frame_index,
                        source_id=self.source, channel_id=self.channel_id,
                        metadata={"fps": self.get_fps()},
                    )
                    self._frame_index += 1
                    try:
                        self._frame_queue.put_nowait(vf)
                    except queue.Full:
                        try:
                            self._frame_queue.get_nowait()
                            self._frame_queue.put_nowait(vf)
                        except queue.Empty:
                            pass
            except Exception as e:
                print(f"[VideoStream] 读取异常: {e}")
                self._reconnect()
        self._release()

    def _reconnect(self):
        self._reconnect_count += 1
        if self._reconnect_count > self.max_reconnect_attempts:
            print(f"[VideoStream] 超过最大重连次数")
            self._running = False
            return
        self._release()
        time.sleep(self.reconnect_interval)
        self._open()

    def read(self, timeout: float = 1.0) -> Optional[VideoFrame]:
        try:
            return self._frame_queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def get_fps(self) -> float:
        if self._cap and self._cap.isOpened():
            return self._cap.get(cv2.CAP_PROP_FPS) or 30.0
        return 30.0

    def get_frame_size(self):
        if self._cap and self._cap.isOpened():
            return (int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                    int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        return (0, 0)

    @property
    def is_running(self):
        return self._running


class VideoStreamManager:
    """管理多个视频流（多车道）"""

    def __init__(self):
        self._streams: Dict[str, VideoStream] = {}
        self._lock = threading.Lock()

    def add_stream(self, stream_id: str, source: str, channel_id: str = "") -> bool:
        with self._lock:
            if stream_id in self._streams:
                return False
            vs = VideoStream(source=source, channel_id=channel_id)
            if vs.start():
                self._streams[stream_id] = vs
                return True
            return False

    def remove_stream(self, stream_id: str):
        with self._lock:
            if stream_id in self._streams:
                self._streams[stream_id].stop()
                del self._streams[stream_id]

    def read_frame(self, stream_id: str, timeout: float = 1.0) -> Optional[VideoFrame]:
        with self._lock:
            stream = self._streams.get(stream_id)
        if stream:
            return stream.read(timeout=timeout)
        return None

    def stop_all(self):
        with self._lock:
            for vs in self._streams.values():
                vs.stop()
            self._streams.clear()

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            return {
                sid: {"running": vs.is_running, "channel": vs.channel_id, "source": vs.source}
                for sid, vs in self._streams.items()
            }

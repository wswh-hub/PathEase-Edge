"""
视频接收器
HTTP 拉取 Zero 的 MJPEG 流，解码为 OpenCV 帧
"""

import threading
import time

import cv2
import numpy as np
import requests

import config
from utils import get_logger, FPSCounter

logger = get_logger(__name__)


class VideoReceiver:
    """从 Zero 端拉取 MJPEG 视频流并解码为 numpy 帧"""

    def __init__(self, url: str = config.ZERO_VIDEO_URL):
        self._url = url
        self._frame: np.ndarray | None = None
        self._lock = threading.Lock()
        self._running = False
        self._thread: threading.Thread | None = None
        self._fps = FPSCounter()

    @property
    def frame(self) -> np.ndarray | None:
        """获取最新一帧（线程安全）"""
        with self._lock:
            return self._frame.copy() if self._frame is not None else None

    @property
    def fps(self) -> float:
        return self._fps.fps

    def start(self) -> None:
        """启动后台拉流线程"""
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._stream_loop, daemon=True)
        self._thread.start()
        logger.info(f"视频接收已启动: {self._url}")

    def stop(self) -> None:
        """停止拉流"""
        self._running = False
        if self._thread:
            self._thread.join(timeout=5)
        logger.info("视频接收已停止")

    def _stream_loop(self) -> None:
        """持续从 MJPEG 流读取帧"""
        while self._running:
            try:
                resp = requests.get(self._url, stream=True, timeout=10)
                byte_buffer = b""
                for chunk in resp.iter_content(chunk_size=4096):
                    if not self._running:
                        break
                    byte_buffer += chunk
                    # 查找 JPEG 帧边界
                    start = byte_buffer.find(b"\xff\xd8")
                    end = byte_buffer.find(b"\xff\xd9")
                    if start != -1 and end != -1 and end > start:
                        jpg_data = byte_buffer[start : end + 2]
                        byte_buffer = byte_buffer[end + 2 :]
                        # 解码为 OpenCV 帧
                        frame = cv2.imdecode(
                            np.frombuffer(jpg_data, dtype=np.uint8),
                            cv2.IMREAD_COLOR,
                        )
                        if frame is not None:
                            with self._lock:
                                self._frame = frame
                            self._fps.tick()
            except requests.RequestException as e:
                logger.warning(f"视频流连接异常: {e}, 3秒后重试")
                time.sleep(3)
            except Exception as e:
                logger.error(f"视频接收异常: {e}")
                time.sleep(1)

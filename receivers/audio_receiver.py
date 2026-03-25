"""
音频接收器
UDP 接收 Zero 的 PCM 音频数据 (16kHz, 16bit, mono)
"""

import socket
import threading
import queue

import numpy as np

import config
from utils import get_logger

logger = get_logger(__name__)


class AudioReceiver:
    """UDP 接收 Zero 端的 PCM 音频流，按段切片供 ASR 使用"""

    def __init__(
        self,
        port: int = config.ZERO_AUDIO_PORT,
        sample_rate: int = config.AUDIO_SAMPLE_RATE,
        chunk_duration: int = config.AUDIO_CHUNK_DURATION,
    ):
        self._port = port
        self._sample_rate = sample_rate
        self._chunk_duration = chunk_duration
        self._chunk_size = sample_rate * config.AUDIO_SAMPLE_WIDTH * chunk_duration

        self._socket: socket.socket | None = None
        self._running = False
        self._thread: threading.Thread | None = None
        self._audio_queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=50)

    @property
    def audio_queue(self) -> queue.Queue[np.ndarray]:
        """外部通过此队列获取音频切片"""
        return self._audio_queue

    def start(self) -> None:
        """启动 UDP 监听线程"""
        if self._running:
            return
        self._socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._socket.bind((config.EDGE_HOST, self._port))
        self._socket.settimeout(2.0)

        self._running = True
        self._thread = threading.Thread(target=self._receive_loop, daemon=True)
        self._thread.start()
        logger.info(f"音频接收已启动: UDP :{self._port}")

    def stop(self) -> None:
        """停止接收"""
        self._running = False
        if self._thread:
            self._thread.join(timeout=5)
        if self._socket:
            self._socket.close()
        logger.info("音频接收已停止")

    def _receive_loop(self) -> None:
        """持续接收 UDP 数据并按段切片"""
        buffer = bytearray()
        while self._running:
            try:
                data, _ = self._socket.recvfrom(65535)
                buffer.extend(data)

                # 凑够一个完整切片后入队
                while len(buffer) >= self._chunk_size:
                    chunk_bytes = bytes(buffer[: self._chunk_size])
                    buffer = buffer[self._chunk_size :]

                    audio_np = np.frombuffer(chunk_bytes, dtype=np.int16).astype(
                        np.float32
                    )
                    audio_np /= 32768.0  # 归一化到 [-1, 1]

                    if not self._audio_queue.full():
                        self._audio_queue.put(audio_np)
                    else:
                        logger.warning("音频队列已满，丢弃旧数据")
                        try:
                            self._audio_queue.get_nowait()
                        except queue.Empty:
                            pass
                        self._audio_queue.put(audio_np)

            except socket.timeout:
                continue
            except Exception as e:
                logger.error(f"音频接收异常: {e}")

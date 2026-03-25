"""
PathEase-Edge 工具函数
工具函数：日志、帧率统计
"""

import time
import logging
from collections import deque

import config


def get_logger(name: str) -> logging.Logger:
    """获取统一格式的 Logger"""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(config.LOG_FORMAT))
        logger.addHandler(handler)
        logger.setLevel(getattr(logging, config.LOG_LEVEL, logging.INFO))
    return logger


class FPSCounter:
    """帧率统计器，滑动窗口计算实时 FPS"""

    def __init__(self, window_size: int = 30):
        self._timestamps: deque[float] = deque(maxlen=window_size)

    def tick(self) -> None:
        """记录一帧"""
        self._timestamps.append(time.monotonic())

    @property
    def fps(self) -> float:
        """当前 FPS"""
        if len(self._timestamps) < 2:
            return 0.0
        elapsed = self._timestamps[-1] - self._timestamps[0]
        if elapsed <= 0:
            return 0.0
        return (len(self._timestamps) - 1) / elapsed

    def __str__(self) -> str:
        return f"{self.fps:.1f} FPS"


class Timer:
    """上下文管理器，用于统计耗时"""

    def __init__(self, label: str = "", logger: logging.Logger | None = None):
        self.label = label
        self.logger = logger
        self.elapsed: float = 0.0

    def __enter__(self):
        self._start = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.elapsed = time.perf_counter() - self._start
        if self.logger:
            self.logger.debug(f"[{self.label}] 耗时 {self.elapsed * 1000:.1f}ms")
        return False

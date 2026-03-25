"""
文字识别模块
PaddleOCR 文字识别：图像 → 文字列表
"""

from dataclasses import dataclass

import numpy as np
from paddleocr import PaddleOCR

import config
from utils import get_logger, Timer

logger = get_logger(__name__)


@dataclass
class OCRResult:
    """单条 OCR 识别结果"""
    text: str
    confidence: float
    bbox: list[list[int]]   # 四点坐标


class OCREngine:
    """PaddleOCR 文字识别引擎"""

    def __init__(self):
        self._ocr: PaddleOCR | None = None

    def load(self) -> None:
        """初始化 PaddleOCR"""
        logger.info("加载 PaddleOCR 引擎...")
        self._ocr = PaddleOCR(
            use_angle_cls=True,
            lang="ch",
            use_gpu=(config.DEVICE == "cuda"),
            show_log=False,
        )
        logger.info("PaddleOCR 引擎已加载")

    def recognize(self, frame: np.ndarray) -> list[OCRResult]:
        """
        识别图像中的文字

        Args:
            frame: BGR 格式的 OpenCV 帧

        Returns:
            识别到的文字列表
        """
        if self._ocr is None:
            raise RuntimeError("OCR 引擎未加载，请先调用 load()")

        with Timer("OCR推理", logger):
            results = self._ocr.ocr(frame, cls=True)

        ocr_results: list[OCRResult] = []
        if results and results[0]:
            for line in results[0]:
                bbox = line[0]
                text = line[1][0]
                conf = line[1][1]
                ocr_results.append(
                    OCRResult(
                        text=text,
                        confidence=conf,
                        bbox=[[int(p[0]), int(p[1])] for p in bbox],
                    )
                )

        logger.debug(f"OCR 识别到 {len(ocr_results)} 段文字")
        return ocr_results

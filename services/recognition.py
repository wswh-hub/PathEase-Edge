"""
识别服务
OCR / 颜色 / 钱币 → 结果文案
"""

import numpy as np

from ai.ocr import OCREngine
from ai.classifier import Classifier
from ai.detector import Detector
from utils import get_logger

logger = get_logger(__name__)


class RecognitionService:
    """综合识别服务：文字、钱币、颜色"""

    def __init__(
        self,
        ocr_engine: OCREngine,
        classifier: Classifier,
        detector: Detector,
    ):
        self._ocr = ocr_engine
        self._classifier = classifier
        self._detector = detector

    def read_text(self, frame: np.ndarray | None) -> str:
        """
        读取画面中的文字

        Returns:
            播报文案
        """
        if frame is None:
            return "暂时无法获取画面。"

        results = self._ocr.recognize(frame)
        if not results:
            return "画面中没有检测到文字。"

        texts = [r.text for r in results if r.confidence > 0.6]
        if not texts:
            return "检测到文字但不够清晰，请调整角度。"

        combined = "，".join(texts)
        return f"画面中的文字是：{combined}"

    def recognize_coin(self, frame: np.ndarray | None) -> str:
        """
        识别钱币面值

        Returns:
            播报文案
        """
        if frame is None:
            return "暂时无法获取画面。"

        # 先用 YOLO 检测可能的钱币区域，再分类
        detections = self._detector.detect(frame)
        coin_regions = [
            d for d in detections
            if d.class_name in ("coin", "bill", "money", "banknote")
        ]

        if not coin_regions:
            # 无法检测到钱币目标，直接对整幅图分类
            result = self._classifier.classify_coin(frame)
            return f"识别结果是{result.label}，置信度{result.confidence:.0%}。"

        results_text: list[str] = []
        for det in coin_regions:
            crop = frame[det.y1:det.y2, det.x1:det.x2]
            if crop.size == 0:
                continue
            result = self._classifier.classify_coin(crop)
            results_text.append(f"{result.label}")

        if not results_text:
            return "无法识别钱币，请调整角度。"

        return f"识别到{len(results_text)}个钱币：{'、'.join(results_text)}。"

    def recognize_color(self, frame: np.ndarray | None) -> str:
        """
        识别物体颜色

        Returns:
            播报文案
        """
        if frame is None:
            return "暂时无法获取画面。"

        # 对画面中心区域进行颜色分类
        h, w = frame.shape[:2]
        margin_x, margin_y = w // 4, h // 4
        center_crop = frame[margin_y:h - margin_y, margin_x:w - margin_x]

        result = self._classifier.classify_color(center_crop)
        return f"画面中心物体的颜色是{result.label}。"

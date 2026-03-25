"""
目标检测模块
YOLOv8s 目标检测：加载模型、推理、返回 bbox
"""

from dataclasses import dataclass

import numpy as np
from ultralytics import YOLO

import config
from utils import get_logger, Timer

logger = get_logger(__name__)


@dataclass
class Detection:
    """单个检测结果"""
    class_id: int
    class_name: str
    confidence: float
    x1: int
    y1: int
    x2: int
    y2: int

    @property
    def center(self) -> tuple[int, int]:
        return (self.x1 + self.x2) // 2, (self.y1 + self.y2) // 2

    @property
    def area(self) -> int:
        return (self.x2 - self.x1) * (self.y2 - self.y1)


class Detector:
    """YOLOv8s 目标检测器"""

    def __init__(self, model_path: str = config.YOLO_MODEL_PATH):
        self._model_path = model_path
        self._model: YOLO | None = None

    def load(self) -> None:
        """加载模型到 GPU/CPU"""
        logger.info(f"加载 YOLO 模型: {self._model_path}")
        self._model = YOLO(self._model_path)
        self._model.to(config.DEVICE)
        logger.info(f"YOLO 模型已加载 -> {config.DEVICE}")

    def detect(
        self,
        frame: np.ndarray,
        conf: float = config.DETECTION_CONF_THRESHOLD,
    ) -> list[Detection]:
        """
        对一帧图像进行目标检测

        Args:
            frame: BGR 格式的 OpenCV 帧
            conf: 最低置信度阈值

        Returns:
            检测结果列表
        """
        if self._model is None:
            raise RuntimeError("模型未加载，请先调用 load()")

        with Timer("YOLO推理", logger):
            results = self._model.predict(
                frame,
                conf=conf,
                verbose=False,
            )

        detections: list[Detection] = []
        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue
            for i in range(len(boxes)):
                xyxy = boxes.xyxy[i].cpu().numpy().astype(int)
                cls_id = int(boxes.cls[i].item())
                cls_name = self._model.names[cls_id]
                confidence = float(boxes.conf[i].item())
                detections.append(
                    Detection(
                        class_id=cls_id,
                        class_name=cls_name,
                        confidence=confidence,
                        x1=xyxy[0],
                        y1=xyxy[1],
                        x2=xyxy[2],
                        y2=xyxy[3],
                    )
                )

        logger.debug(f"检测到 {len(detections)} 个目标")
        return detections

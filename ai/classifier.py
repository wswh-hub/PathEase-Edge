"""
分类模块
MobileNet 分类：钱币面值、物体颜色识别
"""

from dataclasses import dataclass

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torchvision import transforms, models

import config
from utils import get_logger, Timer

logger = get_logger(__name__)

# 人民币面值类别
COIN_CLASSES = ["0.1元", "0.5元", "1元"]

# 基础颜色类别
COLOR_CLASSES = [
    "红色", "橙色", "黄色", "绿色", "蓝色",
    "紫色", "白色", "黑色", "灰色", "棕色",
]


@dataclass
class ClassifyResult:
    """分类结果"""
    label: str
    confidence: float


class Classifier:
    """MobileNet 分类器：钱币面值识别 + 颜色识别"""

    def __init__(self, model_path: str = config.MOBILENET_MODEL_PATH):
        self._model_path = model_path
        self._coin_model: torch.nn.Module | None = None
        self._device = config.DEVICE
        self._transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])

    def load(self) -> None:
        """加载钱币分类模型"""
        logger.info("加载 MobileNet 钱币分类模型...")
        self._coin_model = models.mobilenet_v2(weights=None)
        self._coin_model.classifier[1] = torch.nn.Linear(
            self._coin_model.last_channel, len(COIN_CLASSES)
        )
        state = torch.load(self._model_path, map_location=self._device)
        self._coin_model.load_state_dict(state)
        self._coin_model.to(self._device).eval()
        logger.info(f"MobileNet 模型已加载 -> {self._device}")

    @torch.no_grad()
    def classify_coin(self, frame: np.ndarray) -> ClassifyResult:
        """
        识别钱币面值

        Args:
            frame: BGR 格式的裁剪后钱币图像

        Returns:
            面值分类结果
        """
        if self._coin_model is None:
            raise RuntimeError("模型未加载，请先调用 load()")

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        with Timer("钱币分类", logger):
            tensor = self._transform(rgb).unsqueeze(0).to(self._device)
            output = self._coin_model(tensor)
            probs = F.softmax(output, dim=1)
            conf, idx = probs.max(dim=1)

        return ClassifyResult(
            label=COIN_CLASSES[idx.item()],
            confidence=conf.item(),
        )

    def classify_color(self, frame: np.ndarray) -> ClassifyResult:
        """
        识别物体主体颜色（基于 HSV 色彩空间统计）

        Args:
            frame: BGR 格式的裁剪后物体图像

        Returns:
            颜色分类结果
        """
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        h, s, v = cv2.split(hsv)

        # 按 HSV 范围映射到颜色名称
        mean_h = float(h.mean())
        mean_s = float(s.mean())
        mean_v = float(v.mean())

        if mean_v < 40:
            color = "黑色"
        elif mean_s < 30 and mean_v > 200:
            color = "白色"
        elif mean_s < 40:
            color = "灰色"
        elif mean_h < 10 or mean_h >= 160:
            color = "红色"
        elif mean_h < 25:
            color = "橙色"
        elif mean_h < 35:
            color = "黄色"
        elif mean_h < 80:
            color = "绿色"
        elif mean_h < 130:
            color = "蓝色"
        elif mean_h < 160:
            color = "紫色"
        else:
            color = "棕色"

        return ClassifyResult(label=color, confidence=0.9)

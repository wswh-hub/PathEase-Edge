"""
深度估计模块
MiDaS v3 单目深度估计：帧 → 深度图
"""

import cv2
import numpy as np
import torch

import config
from utils import get_logger, Timer

logger = get_logger(__name__)


class DepthEstimator:
    """MiDaS v3 单目深度估计"""

    def __init__(self):
        self._model = None
        self._transform = None
        self._device = config.DEVICE

    def load(self) -> None:
        """加载 MiDaS v3 small 模型"""
        logger.info("加载 MiDaS 深度估计模型...")
        self._model = torch.hub.load(
            "intel-isl/MiDaS",
            "MiDaS_small",
            pretrained=True,
        )
        self._model.to(self._device).eval()

        midas_transforms = torch.hub.load("intel-isl/MiDaS", "transforms")
        self._transform = midas_transforms.small_transform
        logger.info(f"MiDaS 模型已加载 -> {self._device}")

    @torch.no_grad()
    def estimate(self, frame: np.ndarray) -> np.ndarray:
        """
        估计单帧的深度图

        Args:
            frame: BGR 格式的 OpenCV 帧

        Returns:
            depth_map: 归一化到 [0, 1] 的深度图，与原帧同尺寸
                       值越大表示越近
        """
        if self._model is None:
            raise RuntimeError("模型未加载，请先调用 load()")

        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        with Timer("MiDaS推理", logger):
            input_tensor = self._transform(rgb).to(self._device)
            prediction = self._model(input_tensor)
            prediction = torch.nn.functional.interpolate(
                prediction.unsqueeze(1),
                size=(h, w),
                mode="bilinear",
                align_corners=False,
            ).squeeze()

        depth_map = prediction.cpu().numpy()

        # 归一化到 [0, 1]
        d_min, d_max = depth_map.min(), depth_map.max()
        if d_max - d_min > 0:
            depth_map = (depth_map - d_min) / (d_max - d_min)
        else:
            depth_map = np.zeros_like(depth_map)

        return depth_map.astype(np.float32)

    def get_region_depth(
        self,
        depth_map: np.ndarray,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
    ) -> float:
        """获取指定区域的平均深度值"""
        region = depth_map[y1:y2, x1:x2]
        if region.size == 0:
            return 0.0
        return float(region.mean())

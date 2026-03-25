"""
导盲服务
YOLO + MiDaS 融合 → 障碍物播报文案
"""

import numpy as np

from ai.detector import Detector, Detection
from ai.depth import DepthEstimator
from utils import get_logger

logger = get_logger(__name__)

# 深度阈值：越大越近，超过此值视为危险
DANGER_DEPTH_THRESHOLD = 0.7
WARNING_DEPTH_THRESHOLD = 0.5

# 水平位置描述
def _describe_position(x_center: int, frame_width: int) -> str:
    """根据目标在画面中的水平位置生成方位描述"""
    ratio = x_center / frame_width
    if ratio < 0.33:
        return "左边"
    elif ratio > 0.66:
        return "右边"
    else:
        return "正前方"


def _describe_distance(depth: float) -> str:
    """根据深度值生成距离描述"""
    if depth > DANGER_DEPTH_THRESHOLD:
        return "很近"
    elif depth > WARNING_DEPTH_THRESHOLD:
        return "较近"
    else:
        return "较远"


class NavigationService:
    """导盲服务：融合目标检测和深度估计，生成障碍物播报"""

    def __init__(self, detector: Detector, depth_estimator: DepthEstimator):
        self._detector = detector
        self._depth = depth_estimator

    def process(self, frame: np.ndarray | None) -> str:
        """
        处理一帧图像，生成导盲播报

        Args:
            frame: BGR 格式的 OpenCV 帧

        Returns:
            播报文案
        """
        if frame is None:
            return "暂时无法获取画面。"

        h, w = frame.shape[:2]

        # 1. 目标检测
        detections = self._detector.detect(frame)

        # 2. 深度估计
        depth_map = self._depth.estimate(frame)

        if not detections:
            return "前方没有检测到障碍物，可以安全前行。"

        # 3. 融合检测结果与深度，生成描述
        obstacles: list[dict] = []
        for det in detections:
            region_depth = self._depth.get_region_depth(
                depth_map, det.x1, det.y1, det.x2, det.y2
            )
            position = _describe_position(det.center[0], w)
            distance = _describe_distance(region_depth)
            obstacles.append({
                "name": det.class_name,
                "position": position,
                "distance": distance,
                "depth": region_depth,
                "detection": det,
            })

        # 4. 按危险程度排序（越近越优先）
        obstacles.sort(key=lambda o: o["depth"], reverse=True)

        # 5. 生成播报文案（最多报3个）
        parts: list[str] = []
        for obs in obstacles[:3]:
            if obs["depth"] > DANGER_DEPTH_THRESHOLD:
                parts.append(f"注意！{obs['position']}{obs['distance']}有{obs['name']}")
            else:
                parts.append(f"{obs['position']}{obs['distance']}有{obs['name']}")

        if not parts:
            return "前方安全。"

        return "，".join(parts) + "。"

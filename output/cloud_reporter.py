"""
云端上报模块
向云端上报位置、SOS、设备状态 (HTTP)
"""

import time

import requests

import config
from utils import get_logger

logger = get_logger(__name__)


class CloudReporter:
    """向云端 Server 上报数据"""

    def __init__(self):
        self._api_prefix = config.CLOUD_API_PREFIX
        self._device_id = config.CLOUD_DEVICE_ID
        self._session = requests.Session()
        self._session.headers.update({
            "Authorization": f"Bearer {config.CLOUD_API_TOKEN}",
            "Content-Type": "application/json",
        })
        self._timeout = 10

    def _post(self, endpoint: str, data: dict) -> bool:
        """通用 POST 请求"""
        url = f"{self._api_prefix}{endpoint}"
        try:
            resp = self._session.post(url, json=data, timeout=self._timeout)
            resp.raise_for_status()
            return True
        except requests.RequestException as e:
            logger.error(f"云端上报失败 [{endpoint}]: {e}")
            return False

    def report_location(self, latitude: float, longitude: float) -> bool:
        """
        上报设备位置

        Args:
            latitude: 纬度
            longitude: 经度
        """
        return self._post("/location", {
            "device_id": self._device_id,
            "latitude": latitude,
            "longitude": longitude,
            "timestamp": time.time(),
        })

    def report_sos(self, extra_info: dict | None = None) -> bool:
        """
        上报 SOS 紧急求助

        Args:
            extra_info: 附加信息
        """
        logger.warning("上报 SOS 到云端")
        return self._post("/sos", {
            "device_id": self._device_id,
            "timestamp": time.time(),
            "type": "sos",
            **(extra_info or {}),
        })

    def report_device_status(
        self,
        battery: float | None = None,
        cpu_temp: float | None = None,
        gpu_usage: float | None = None,
    ) -> bool:
        """
        上报设备状态

        Args:
            battery: 电池电量 (0-100)
            cpu_temp: CPU 温度
            gpu_usage: GPU 使用率
        """
        data = {
            "device_id": self._device_id,
            "timestamp": time.time(),
        }
        if battery is not None:
            data["battery"] = battery
        if cpu_temp is not None:
            data["cpu_temp"] = cpu_temp
        if gpu_usage is not None:
            data["gpu_usage"] = gpu_usage

        return self._post("/devices/status", data)

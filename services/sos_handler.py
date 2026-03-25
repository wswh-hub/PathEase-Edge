"""
SOS 处理模块
SOS 处理：接收 → 通知云端 → 语音确认
"""

import time

from output.cloud_reporter import CloudReporter
from output.sender import Sender
from ai.tts import TTSEngine
from utils import get_logger

logger = get_logger(__name__)


class SOSHandler:
    """SOS 紧急求助处理器"""

    def __init__(
        self,
        cloud_reporter: CloudReporter,
        sender: Sender,
        tts_engine: TTSEngine,
    ):
        self._cloud = cloud_reporter
        self._sender = sender
        self._tts = tts_engine
        self._last_trigger_time: float = 0
        self._cooldown = 10  # SOS 冷却时间（秒），防止重复触发

    def trigger(self, extra_info: dict | None = None) -> str:
        """
        触发 SOS 紧急求助

        Args:
            extra_info: 附加信息（如 GPS 坐标、设备状态等）

        Returns:
            播报文案
        """
        now = time.time()
        if now - self._last_trigger_time < self._cooldown:
            logger.warning("SOS 冷却中，跳过重复触发")
            return "已发送求助信息，请耐心等待。"

        self._last_trigger_time = now
        logger.warning("SOS 求助触发！")

        # 1. 上报云端
        try:
            self._cloud.report_sos(extra_info or {})
            logger.info("SOS 已上报云端")
        except Exception as e:
            logger.error(f"SOS 上报云端失败: {e}")

        # 2. 语音确认
        confirm_text = "已发送紧急求助信息，您的位置已同步给紧急联系人，请保持冷静。"

        try:
            audio_data = self._tts.synthesize(confirm_text)
            self._sender.send_audio(audio_data)
        except Exception as e:
            logger.error(f"SOS 语音确认发送失败: {e}")

        return confirm_text

    def handle_zero_sos(self, payload: dict) -> None:
        """
        处理来自 Zero 端的 SOS 事件

        Args:
            payload: Zero 上报的 SOS 数据
        """
        logger.warning(f"收到 Zero 端 SOS: {payload}")
        self.trigger(extra_info=payload)

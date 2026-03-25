"""
指令回传模块
向 Zero 回传 TTS 音频和控制指令 (HTTP POST)
"""

import requests

import config
from utils import get_logger

logger = get_logger(__name__)


class Sender:
    """向 Zero 端回传 TTS 音频和控制指令"""

    def __init__(self, command_url: str = config.ZERO_COMMAND_URL):
        self._command_url = command_url
        self._session = requests.Session()
        self._timeout = 10

    def send_audio(self, audio_data: bytes) -> bool:
        """
        将 TTS 合成的音频发送给 Zero 端播放

        Args:
            audio_data: WAV 格式的音频字节

        Returns:
            是否发送成功
        """
        try:
            resp = self._session.post(
                self._command_url,
                files={"audio": ("tts.wav", audio_data, "audio/wav")},
                timeout=self._timeout,
            )
            resp.raise_for_status()
            logger.debug(f"音频已发送到 Zero ({len(audio_data)} bytes)")
            return True
        except requests.RequestException as e:
            logger.error(f"音频发送失败: {e}")
            return False

    def send_command(self, command: str, payload: dict | None = None) -> bool:
        """
        向 Zero 发送控制指令

        Args:
            command: 指令名称（如 vibrate, led_on 等）
            payload: 附加数据

        Returns:
            是否发送成功
        """
        data = {"command": command, **(payload or {})}
        try:
            resp = self._session.post(
                self._command_url,
                json=data,
                timeout=self._timeout,
            )
            resp.raise_for_status()
            logger.debug(f"指令已发送: {command}")
            return True
        except requests.RequestException as e:
            logger.error(f"指令发送失败: {e}")
            return False

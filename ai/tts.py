"""
语音合成模块
语音合成：pyttsx3 离线 / 讯飞在线 API
"""

import io
import tempfile
from abc import ABC, abstractmethod

import config
from utils import get_logger

logger = get_logger(__name__)


class BaseTTS(ABC):
    """TTS 基类"""

    @abstractmethod
    def synthesize(self, text: str) -> bytes:
        """
        将文字合成为音频

        Args:
            text: 待合成的文字

        Returns:
            WAV 格式的音频字节数据
        """
        ...


class Pyttsx3TTS(BaseTTS):
    """pyttsx3 离线语音合成"""

    def __init__(self):
        self._engine = None

    def load(self) -> None:
        import pyttsx3
        self._engine = pyttsx3.init()
        self._engine.setProperty("rate", 180)
        self._engine.setProperty("volume", 1.0)
        # 尝试设置中文语音
        for voice in self._engine.getProperty("voices"):
            if "chinese" in voice.name.lower() or "zh" in voice.id.lower():
                self._engine.setProperty("voice", voice.id)
                break
        logger.info("pyttsx3 TTS 引擎已加载")

    def synthesize(self, text: str) -> bytes:
        if self._engine is None:
            raise RuntimeError("TTS 引擎未加载")

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            tmp_path = f.name

        self._engine.save_to_file(text, tmp_path)
        self._engine.runAndWait()

        with open(tmp_path, "rb") as f:
            audio_data = f.read()

        return audio_data


class XunfeiTTS(BaseTTS):
    """讯飞在线语音合成 API"""

    def __init__(self):
        self._app_id = config.XUNFEI_APP_ID
        self._api_key = config.XUNFEI_API_KEY
        self._api_secret = config.XUNFEI_API_SECRET

    def load(self) -> None:
        if not self._app_id:
            raise ValueError("讯飞 TTS 配置缺失，请设置环境变量")
        logger.info("讯飞 TTS 引擎已初始化")

    def synthesize(self, text: str) -> bytes:
        # TODO: 实现讯飞 WebSocket API 调用
        raise NotImplementedError("讯飞 TTS 待实现")


class TTSEngine:
    """TTS 统一入口，根据配置选择后端"""

    def __init__(self):
        self._backend: BaseTTS | None = None

    def load(self) -> None:
        """根据配置加载对应 TTS 后端"""
        if config.TTS_ENGINE == "xunfei":
            self._backend = XunfeiTTS()
        else:
            self._backend = Pyttsx3TTS()
        self._backend.load()

    def synthesize(self, text: str) -> bytes:
        """合成语音"""
        if self._backend is None:
            raise RuntimeError("TTS 引擎未加载")
        logger.debug(f"TTS 合成: {text[:30]}...")
        return self._backend.synthesize(text)

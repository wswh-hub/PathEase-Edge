"""
语音识别模块
Whisper small 语音识别：音频 → 文字
"""

import numpy as np
import whisper

import config
from utils import get_logger, Timer

logger = get_logger(__name__)


class ASREngine:
    """Whisper 语音识别引擎"""

    def __init__(self, model_size: str = config.WHISPER_MODEL_SIZE):
        self._model_size = model_size
        self._model = None

    def load(self) -> None:
        """加载 Whisper 模型"""
        logger.info(f"加载 Whisper {self._model_size} 模型...")
        self._model = whisper.load_model(
            self._model_size,
            device=config.DEVICE,
        )
        logger.info(f"Whisper 模型已加载 -> {config.DEVICE}")

    def transcribe(
        self,
        audio: np.ndarray,
        language: str = "zh",
    ) -> str:
        """
        将音频转为文字

        Args:
            audio: 16kHz float32 音频数组，范围 [-1, 1]
            language: 识别语言

        Returns:
            识别出的文字
        """
        if self._model is None:
            raise RuntimeError("ASR 模型未加载，请先调用 load()")

        with Timer("Whisper推理", logger):
            result = self._model.transcribe(
                audio,
                language=language,
                fp16=(config.DEVICE == "cuda"),
            )

        text = result.get("text", "").strip()
        logger.debug(f"ASR 识别结果: {text}")
        return text

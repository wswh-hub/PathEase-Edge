"""
大语言模型调用模块
LLM 调用：API / Ollama 本地 Qwen
"""

from abc import ABC, abstractmethod

import requests

import config
from utils import get_logger

logger = get_logger(__name__)

SYSTEM_PROMPT = (
    "你是 PathEase 智能导盲助手，负责帮助视障用户理解周围环境。"
    "回答要简洁、口语化，适合语音播报，不超过两句话。"
)


class BaseLLM(ABC):
    """LLM 基类"""

    @abstractmethod
    def chat(self, user_message: str, history: list[dict] | None = None) -> str:
        ...


class OllamaLLM(BaseLLM):
    """Ollama 本地大模型（Qwen）"""

    def __init__(self):
        self._base_url = config.OLLAMA_BASE_URL
        self._model = config.OLLAMA_MODEL

    def load(self) -> None:
        logger.info(f"Ollama LLM: {self._model} @ {self._base_url}")

    def chat(self, user_message: str, history: list[dict] | None = None) -> str:
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        if history:
            messages.extend(history)
        messages.append({"role": "user", "content": user_message})

        try:
            resp = requests.post(
                f"{self._base_url}/api/chat",
                json={
                    "model": self._model,
                    "messages": messages,
                    "stream": False,
                },
                timeout=30,
            )
            resp.raise_for_status()
            return resp.json()["message"]["content"].strip()
        except Exception as e:
            logger.error(f"Ollama 调用失败: {e}")
            return "抱歉，AI 助手暂时无法回答。"


class APILLM(BaseLLM):
    """远程 LLM API 调用"""

    def __init__(self):
        self._api_url = config.LLM_API_URL
        self._api_key = config.LLM_API_KEY

    def load(self) -> None:
        if not self._api_url:
            raise ValueError("LLM API URL 未配置")
        logger.info(f"LLM API: {self._api_url}")

    def chat(self, user_message: str, history: list[dict] | None = None) -> str:
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        if history:
            messages.extend(history)
        messages.append({"role": "user", "content": user_message})

        try:
            resp = requests.post(
                self._api_url,
                headers={"Authorization": f"Bearer {self._api_key}"},
                json={"messages": messages, "stream": False},
                timeout=30,
            )
            resp.raise_for_status()
            data = resp.json()
            return data["choices"][0]["message"]["content"].strip()
        except Exception as e:
            logger.error(f"LLM API 调用失败: {e}")
            return "抱歉，AI 助手暂时无法回答。"


class LLMClient:
    """LLM 统一入口"""

    def __init__(self):
        self._backend: BaseLLM | None = None

    def load(self) -> None:
        """根据配置选择 LLM 后端"""
        if config.LLM_BACKEND == "api":
            backend = APILLM()
        else:
            backend = OllamaLLM()
        backend.load()
        self._backend = backend

    def chat(self, user_message: str, history: list[dict] | None = None) -> str:
        """对话"""
        if self._backend is None:
            raise RuntimeError("LLM 未加载")
        logger.debug(f"LLM 输入: {user_message[:50]}...")
        reply = self._backend.chat(user_message, history)
        logger.debug(f"LLM 回复: {reply[:50]}...")
        return reply

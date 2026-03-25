"""
AI 问答服务
LLM 调用 + 对话上下文管理
"""

from collections import deque

from ai.llm import LLMClient
from utils import get_logger

logger = get_logger(__name__)

# 保留最近 N 轮对话作为上下文
MAX_HISTORY_ROUNDS = 5


class AssistantService:
    """AI 问答服务：调用 LLM 并管理对话上下文"""

    def __init__(self, llm_client: LLMClient):
        self._llm = llm_client
        self._history: deque[dict] = deque(maxlen=MAX_HISTORY_ROUNDS * 2)

    def ask(self, question: str) -> str:
        """
        向 LLM 提问

        Args:
            question: 用户问题

        Returns:
            LLM 回复文案
        """
        history_list = list(self._history)

        reply = self._llm.chat(question, history=history_list)

        # 记录本轮对话
        self._history.append({"role": "user", "content": question})
        self._history.append({"role": "assistant", "content": reply})

        return reply

    def clear_history(self) -> None:
        """清空对话历史"""
        self._history.clear()
        logger.info("对话历史已清空")

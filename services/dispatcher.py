"""
核心调度器
语音 → 意图识别 → 路由到对应 service
"""

import re
from enum import Enum, auto

from utils import get_logger

logger = get_logger(__name__)


class Intent(Enum):
    """用户意图枚举"""
    NAVIGATE = auto()       # 导盲 / 前方有什么
    READ_TEXT = auto()       # 读文字 / OCR
    RECOGNIZE_COIN = auto()  # 识别钱币
    RECOGNIZE_COLOR = auto() # 识别颜色
    ASK_QUESTION = auto()    # AI 问答
    SOS = auto()             # 紧急求助
    UNKNOWN = auto()         # 无法识别


# 意图关键词映射
_INTENT_PATTERNS: list[tuple[Intent, list[str]]] = [
    (Intent.NAVIGATE,       ["前方", "前面", "障碍", "导航", "带路", "路况", "周围"]),
    (Intent.READ_TEXT,      ["读", "文字", "念", "看看写了什么", "标牌", "菜单"]),
    (Intent.RECOGNIZE_COIN, ["钱", "硬币", "纸币", "多少钱", "面值"]),
    (Intent.RECOGNIZE_COLOR,["颜色", "什么色", "色号"]),
    (Intent.SOS,            ["救命", "帮助", "紧急", "SOS", "报警", "求救"]),
]


class Dispatcher:
    """
    核心调度器：接收语音识别文字，判定意图，路由到对应 service
    """

    def __init__(
        self,
        navigation_service,
        recognition_service,
        assistant_service,
        sos_handler,
    ):
        self._nav = navigation_service
        self._rec = recognition_service
        self._assistant = assistant_service
        self._sos = sos_handler

    def parse_intent(self, text: str) -> Intent:
        """
        从语音识别文字中解析用户意图

        Args:
            text: ASR 识别文字

        Returns:
            识别出的意图
        """
        text_lower = text.lower().strip()

        for intent, keywords in _INTENT_PATTERNS:
            for kw in keywords:
                if kw in text_lower:
                    logger.info(f"意图识别: '{text}' -> {intent.name}")
                    return intent

        logger.info(f"意图识别: '{text}' -> ASK_QUESTION (默认)")
        return Intent.ASK_QUESTION

    def dispatch(self, text: str, frame=None) -> str:
        """
        调度入口：解析意图并执行对应服务

        Args:
            text: 用户语音转文字
            frame: 当前视频帧（部分服务需要）

        Returns:
            需要 TTS 播报的文案
        """
        intent = self.parse_intent(text)

        try:
            if intent == Intent.NAVIGATE:
                return self._nav.process(frame)

            elif intent == Intent.READ_TEXT:
                return self._rec.read_text(frame)

            elif intent == Intent.RECOGNIZE_COIN:
                return self._rec.recognize_coin(frame)

            elif intent == Intent.RECOGNIZE_COLOR:
                return self._rec.recognize_color(frame)

            elif intent == Intent.SOS:
                return self._sos.trigger()

            elif intent == Intent.ASK_QUESTION:
                return self._assistant.ask(text)

            else:
                return "抱歉，我没听清楚，请再说一次。"

        except Exception as e:
            logger.error(f"服务调用异常: {e}")
            return "处理出现错误，请稍后再试。"

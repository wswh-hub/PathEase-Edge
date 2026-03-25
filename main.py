"""
PathEase-Edge 入口
连接 Zero、加载模型、启动调度循环
"""

import signal
import sys
import time
import threading

import config
from utils import get_logger, FPSCounter

# 接收层
from receivers.video_receiver import VideoReceiver
from receivers.audio_receiver import AudioReceiver
from receivers.event_receiver import EventReceiver

# AI 模型层
from ai.detector import Detector
from ai.depth import DepthEstimator
from ai.ocr import OCREngine
from ai.classifier import Classifier
from ai.asr import ASREngine
from ai.tts import TTSEngine
from ai.llm import LLMClient

# 业务逻辑层
from services.dispatcher import Dispatcher
from services.navigation import NavigationService
from services.recognition import RecognitionService
from services.assistant import AssistantService
from services.sos_handler import SOSHandler

# 输出层
from output.sender import Sender
from output.cloud_reporter import CloudReporter

logger = get_logger("main")


class PathEaseEdge:
    """PathEase 算力端主程序"""

    def __init__(self):
        self._running = False

        # ── 接收层 ──
        self.video_receiver = VideoReceiver()
        self.audio_receiver = AudioReceiver()
        self.event_receiver = EventReceiver()

        # ── AI 模型层 ──
        self.detector = Detector()
        self.depth_estimator = DepthEstimator()
        self.ocr_engine = OCREngine()
        self.classifier = Classifier()
        self.asr_engine = ASREngine()
        self.tts_engine = TTSEngine()
        self.llm_client = LLMClient()

        # ── 输出层 ──
        self.sender = Sender()
        self.cloud_reporter = CloudReporter()

        # ── 业务逻辑层 ──
        self.nav_service = NavigationService(self.detector, self.depth_estimator)
        self.rec_service = RecognitionService(
            self.ocr_engine, self.classifier, self.detector
        )
        self.assistant_service = AssistantService(self.llm_client)
        self.sos_handler = SOSHandler(
            self.cloud_reporter, self.sender, self.tts_engine
        )
        self.dispatcher = Dispatcher(
            navigation_service=self.nav_service,
            recognition_service=self.rec_service,
            assistant_service=self.assistant_service,
            sos_handler=self.sos_handler,
        )

    def load_models(self) -> None:
        """加载所有 AI 模型"""
        logger.info("正在加载 AI 模型...")
        self.detector.load()
        self.depth_estimator.load()
        self.ocr_engine.load()
        self.classifier.load()
        self.asr_engine.load()
        self.tts_engine.load()
        self.llm_client.load()
        logger.info("所有 AI 模型加载完毕")

    def start_receivers(self) -> None:
        """启动所有数据接收器"""
        logger.info("启动数据接收器...")
        self.video_receiver.start()
        self.audio_receiver.start()
        self.event_receiver.start()
        logger.info("所有接收器已启动")

    def stop(self) -> None:
        """停止所有服务"""
        logger.info("正在停止服务...")
        self._running = False
        self.video_receiver.stop()
        self.audio_receiver.stop()
        self.event_receiver.stop()
        logger.info("所有服务已停止")

    def _voice_loop(self) -> None:
        """语音处理循环：从音频队列取数据 → ASR → 调度器"""
        logger.info("语音处理循环已启动")
        while self._running:
            try:
                # 从音频队列获取一段音频
                audio_chunk = self.audio_receiver.audio_queue.get(timeout=1)
            except Exception:
                continue

            # ASR 语音识别
            text = self.asr_engine.transcribe(audio_chunk)
            if not text or len(text.strip()) < 2:
                continue

            logger.info(f"用户说: {text}")

            # 获取当前视频帧
            frame = self.video_receiver.frame

            # 调度器处理
            response_text = self.dispatcher.dispatch(text, frame=frame)
            logger.info(f"播报: {response_text}")

            # TTS 合成并回传
            try:
                audio_data = self.tts_engine.synthesize(response_text)
                self.sender.send_audio(audio_data)
            except Exception as e:
                logger.error(f"TTS/回传失败: {e}")

    def _sos_loop(self) -> None:
        """SOS 事件处理循环"""
        logger.info("SOS 监听循环已启动")
        while self._running:
            try:
                sos_payload = self.event_receiver.sos_queue.get(timeout=2)
                self.sos_handler.handle_zero_sos(sos_payload)
            except Exception:
                continue

    def run(self) -> None:
        """主运行入口"""
        logger.info("=" * 50)
        logger.info("PathEase-Edge 算力端启动")
        logger.info(f"设备: {config.DEVICE}")
        logger.info("=" * 50)

        # 1. 加载模型
        self.load_models()

        # 2. 启动接收器
        self.start_receivers()

        # 3. 启动处理循环
        self._running = True

        voice_thread = threading.Thread(target=self._voice_loop, daemon=True)
        voice_thread.start()

        sos_thread = threading.Thread(target=self._sos_loop, daemon=True)
        sos_thread.start()

        logger.info("系统就绪，等待用户交互...")

        # 4. 主线程保持运行
        try:
            while self._running:
                time.sleep(1)
        except KeyboardInterrupt:
            logger.info("收到退出信号")
        finally:
            self.stop()


def main():
    app = PathEaseEdge()

    # 注册信号处理
    def signal_handler(sig, frame):
        app.stop()
        sys.exit(0)

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    app.run()


if __name__ == "__main__":
    main()

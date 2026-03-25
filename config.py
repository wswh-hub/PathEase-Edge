"""
PathEase-Edge 配置模块
配置：Zero地址、GPU设备、推理线程数、帧率、云端API
"""

import os
import torch


# ──────────────── Zero 端地址 ────────────────
ZERO_HOST = os.getenv("ZERO_HOST", "192.168.1.10")
ZERO_VIDEO_URL = f"http://{ZERO_HOST}:5000/video"       # MJPEG 视频流
ZERO_AUDIO_PORT = 5001                                    # UDP 音频端口
ZERO_SOS_PORT = 5002                                      # SOS 事件接收端口
ZERO_COMMAND_URL = f"http://{ZERO_HOST}:5003/command"    # 回传 TTS / 控制指令

# ──────────────── Edge 本机监听 ────────────────
EDGE_HOST = "0.0.0.0"
EDGE_SOS_LISTEN_PORT = 5002          # 监听 Zero 上报的 SOS
EDGE_EVENT_LISTEN_PORT = 5004        # 监听 Zero 上报的设备状态

# ──────────────── GPU / 推理 ────────────────
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
INFERENCE_THREADS = int(os.getenv("INFERENCE_THREADS", "4"))
VIDEO_FPS = 15                        # 目标处理帧率
DETECTION_CONF_THRESHOLD = 0.45       # YOLO 置信度阈值
DEPTH_INPUT_SIZE = 256                # MiDaS 输入尺寸

# ──────────────── 模型路径 ────────────────
MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")
YOLO_MODEL_PATH = os.path.join(MODEL_DIR, "yolov8s.pt")
MIDAS_MODEL_PATH = os.path.join(MODEL_DIR, "midas_v3_small.pt")
MOBILENET_MODEL_PATH = os.path.join(MODEL_DIR, "mobilenet_coin.pth")

# ──────────────── 音频参数 ────────────────
AUDIO_SAMPLE_RATE = 16000             # 16kHz
AUDIO_CHANNELS = 1
AUDIO_SAMPLE_WIDTH = 2                # 16bit = 2 bytes
AUDIO_CHUNK_DURATION = 3              # 每段语音切片时长 (秒)

# ──────────────── ASR / TTS ────────────────
WHISPER_MODEL_SIZE = "small"
TTS_ENGINE = os.getenv("TTS_ENGINE", "pyttsx3")   # pyttsx3 | xunfei
XUNFEI_APP_ID = os.getenv("XUNFEI_APP_ID", "")
XUNFEI_API_KEY = os.getenv("XUNFEI_API_KEY", "")
XUNFEI_API_SECRET = os.getenv("XUNFEI_API_SECRET", "")

# ──────────────── LLM ────────────────
LLM_BACKEND = os.getenv("LLM_BACKEND", "ollama")  # ollama | api
OLLAMA_BASE_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:7b")
LLM_API_URL = os.getenv("LLM_API_URL", "")
LLM_API_KEY = os.getenv("LLM_API_KEY", "")

# ──────────────── 云端 Server ────────────────
CLOUD_SERVER_URL = os.getenv("CLOUD_SERVER_URL", "http://cloud.pathease.com:8000")
CLOUD_API_PREFIX = f"{CLOUD_SERVER_URL}/api/v1"
CLOUD_DEVICE_ID = os.getenv("DEVICE_ID", "edge-001")
CLOUD_API_TOKEN = os.getenv("CLOUD_API_TOKEN", "")

# ──────────────── 日志 ────────────────
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
LOG_FORMAT = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"

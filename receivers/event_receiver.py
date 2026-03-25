"""
事件接收器
HTTP 接收 Zero 上报的 SOS 事件和设备状态
"""

import threading
from http.server import HTTPServer, BaseHTTPRequestHandler
import json
import queue

import config
from utils import get_logger

logger = get_logger(__name__)


class _EventHandler(BaseHTTPRequestHandler):
    """处理 Zero 端上报的 SOS 和设备状态事件"""

    # 由 EventReceiver 注入
    sos_queue: queue.Queue | None = None
    status_queue: queue.Queue | None = None

    def do_POST(self):
        content_len = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(content_len)

        try:
            payload = json.loads(body) if body else {}
        except json.JSONDecodeError:
            self.send_response(400)
            self.end_headers()
            return

        if self.path == "/sos":
            logger.warning(f"收到 SOS 事件: {payload}")
            if self.sos_queue and not self.sos_queue.full():
                self.sos_queue.put(payload)
            self.send_response(200)

        elif self.path == "/status":
            logger.debug(f"收到设备状态: {payload}")
            if self.status_queue and not self.status_queue.full():
                self.status_queue.put(payload)
            self.send_response(200)

        else:
            self.send_response(404)

        self.end_headers()

    def log_message(self, format, *args):
        """静默 HTTP 日志，使用自有 logger"""
        pass


class EventReceiver:
    """启动 HTTP 服务接收 Zero 上报的 SOS 和设备状态"""

    def __init__(self, port: int = config.EDGE_SOS_LISTEN_PORT):
        self._port = port
        self._server: HTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.sos_queue: queue.Queue[dict] = queue.Queue(maxsize=100)
        self.status_queue: queue.Queue[dict] = queue.Queue(maxsize=100)

    def start(self) -> None:
        """启动事件监听 HTTP 服务"""
        _EventHandler.sos_queue = self.sos_queue
        _EventHandler.status_queue = self.status_queue

        self._server = HTTPServer((config.EDGE_HOST, self._port), _EventHandler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        logger.info(f"事件接收已启动: HTTP :{self._port}")

    def stop(self) -> None:
        """停止服务"""
        if self._server:
            self._server.shutdown()
        logger.info("事件接收已停止")

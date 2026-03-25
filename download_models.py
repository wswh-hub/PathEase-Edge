"""
模型下载脚本
一键下载所有模型权重到 models/
"""

import os
import sys
import urllib.request

MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")

MODELS = {
    "yolov8s.pt": {
        "url": "https://github.com/ultralytics/assets/releases/download/v8.2.0/yolov8s.pt",
        "description": "YOLOv8s 目标检测模型",
    },
    # MiDaS 通过 torch.hub 自动下载，此处不需要手动下载
    # mobilenet_coin.pth 需要自行训练后放入
}


def download_file(url: str, dest: str, description: str = "") -> None:
    """下载单个文件"""
    if os.path.exists(dest):
        print(f"  [跳过] {os.path.basename(dest)} 已存在")
        return

    print(f"  [下载] {description or os.path.basename(dest)}")
    print(f"         {url}")

    try:
        urllib.request.urlretrieve(url, dest, _progress_hook)
        print()  # 换行
        print(f"  [完成] 已保存到 {dest}")
    except Exception as e:
        print(f"  [失败] {e}")
        if os.path.exists(dest):
            os.remove(dest)


def _progress_hook(block_num: int, block_size: int, total_size: int) -> None:
    """下载进度回调"""
    if total_size > 0:
        downloaded = block_num * block_size
        percent = min(downloaded / total_size * 100, 100)
        bar_len = 40
        filled = int(bar_len * percent / 100)
        bar = "█" * filled + "░" * (bar_len - filled)
        print(f"\r         [{bar}] {percent:.1f}%", end="", flush=True)


def main():
    print("=" * 50)
    print("PathEase-Edge 模型下载工具")
    print("=" * 50)

    os.makedirs(MODEL_DIR, exist_ok=True)

    for filename, info in MODELS.items():
        dest = os.path.join(MODEL_DIR, filename)
        download_file(info["url"], dest, info["description"])
        print()

    print("-" * 50)
    print("注意:")
    print("  - MiDaS v3 模型会在首次运行时通过 torch.hub 自动下载")
    print("  - mobilenet_coin.pth 需要自行训练后放入 models/ 目录")
    print("  - Whisper 模型会在首次运行时自动下载")
    print("  - PaddleOCR 模型会在首次运行时自动下载")
    print("=" * 50)


if __name__ == "__main__":
    main()

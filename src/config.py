# -*- coding: utf-8 -*-
"""项目全局配置。改参数只改这里，不要改业务代码。"""

import os

# ---------- 路径 ----------
HOME = os.path.expanduser("~")
ROOT = os.path.join(HOME, "deskmate")
SRC = os.path.join(ROOT, "src")
MODELS = os.path.join(ROOT, "models")
DATA = os.path.join(ROOT, "data")
OUTPUT = os.path.join(ROOT, "output")
YOLOV5_DIR = os.path.join(HOME, "yolov5")

# 板子上已预装 yolov5s.pt，直接用；想换模型改这里
WEIGHTS = os.path.join(MODELS, "yolov5s.pt")

# ---------- 摄像头 ----------
# csi0 / csi1 / usb0 / usb1
CAMERA = "csi0"
CAM_WIDTH = 1280
CAM_HEIGHT = 720
CAM_FPS = 30

# ---------- 检测 ----------
IMG_SIZE = 416          # 416 速度快；640 精度高但 Nano 上慢一倍
CONF_THRES = 0.40       # 置信度阈值
IOU_THRES = 0.45        # NMS 的 IoU 阈值
PERSON_CLASS = 0        # COCO 里 person 是第 0 类
DEVICE = "cpu"          # torch 推理用 cpu；Nano 的 GPU 由 TensorRT 接管，torch 在 GPU 上反而慢


def ensure_dirs():
    for d in (ROOT, SRC, MODELS, DATA, OUTPUT):
        if not os.path.isdir(d):
            os.makedirs(d)

# ---------- 输出外设 ----------
LED_PIN = 12          # BOARD 编号，Pin 12 = GPIO79

# -*- coding: utf-8 -*-
"""视觉识别模块：YOLOv5 人体检测。

本文件刻意照抄 yolov5 官方 detect.py 的推理链路（letterbox / 前向 / NMS / 坐标还原）。
自己手写解析曾踩坑：画面里明明有人，却稳定检出 0 —— 原因是输出张量的列布局与
CPU/GPU 下的数值细节和官方实现有出入。照抄官方是唯一可靠的做法。

对外只暴露 PersonDetector.detect(frame)，返回人体框列表，只保留 person 类。
"""

import os
import sys

import cv2
import numpy as np
import torch

from config import CONF_THRES, IMG_SIZE, IOU_THRES, PERSON_CLASS, WEIGHTS, YOLOV5_DIR

sys.path.insert(0, YOLOV5_DIR)

from models.common import non_max_suppression             # noqa: E402
from utils.datasets import letterbox as _yolo_letterbox   # noqa: E402
from utils.general import scale_coords                    # noqa: E402


class PersonDetector:
    def __init__(self, weights=None, imgsz=None, conf=None, iou=None, device=None, half=None,
                 engine=None):
        self.weights = weights or WEIGHTS
        self.imgsz = imgsz or IMG_SIZE
        self.conf = conf if conf is not None else CONF_THRES
        self.iou = iou if iou is not None else IOU_THRES
        self.engine = engine
        self.trt = False

        # 有 CUDA 就走 CUDA：Nano 上比 CPU 快约 6 倍
        if device is None:
            device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.half = (self.device.type == "cuda") if half is None else half

        if engine and os.path.exists(engine):
            # TensorRT 引擎：只反序列化，不再加载 PyTorch 权重
            from torch2trt import TRTModule
            self.model = TRTModule()
            self.model.load_state_dict(torch.load(engine))
            self.model = self.model.to(self.device).eval()
            self.stride = 32
            self.trt = True
            # 关键：引擎的输入绑定是 float32。若沿用 half=True 喂 float16，
            # 引擎不会报错，只是算出一堆无意义的值（表现为"画面有人却检出 0"）。
            self.half = False
        else:
            ckpt = torch.load(self.weights, map_location=self.device)
            model = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
            self.model = model.float()
            if self.half:
                self.model = self.model.half()
            self.model = self.model.to(self.device).eval()
            self.stride = int(self.model.stride.max()) if hasattr(self.model, "stride") else 32

        # 预热一帧，避免第一次推理特别慢
        try:
            dummy = torch.zeros(1, 3, self.imgsz, self.imgsz).to(self.device)
            dummy = dummy.half() if self.half else dummy.float()
            with torch.no_grad():
                self.model(dummy)
        except Exception:
            pass

    def detect(self, frame):
        """返回 [{'box': (x1,y1,x2,y2), 'score': float, 'h_rel': float}]"""
        h0 = float(frame.shape[0])

        # 1) letterbox（官方实现，auto=False 保证补齐不乱缩放）
        img = _yolo_letterbox(frame, self.imgsz, stride=self.stride, auto=False)[0]

        # 2) BGR->RGB，HWC->CHW，归一化
        img = img.transpose((2, 0, 1))[::-1]
        img = np.ascontiguousarray(img)
        img = torch.from_numpy(img).to(self.device)
        img = img.half() if self.half else img.float()
        img /= 255.0
        if img.ndimension() == 3:
            img = img.unsqueeze(0)

        # 3) 前向
        #    PyTorch 模型返回 tuple（推理分支, 训练分支），TensorRT 引擎只返回张量
        with torch.no_grad():
            out = self.model(img)
        pred = out[0] if isinstance(out, (tuple, list)) else out

        # 4) NMS，只要 person
        det = non_max_suppression(pred, self.conf, self.iou, classes=[PERSON_CLASS])[0]
        if det is None or len(det) == 0:
            return []

        # 5) 把坐标从 416 尺度还原到原图
        det[:, :4] = scale_coords(img.shape[2:], det[:, :4], frame.shape).round()

        results = []
        for row in det.tolist():
            x1, y1, x2, y2, score = row[0], row[1], row[2], row[3], row[4]
            results.append({
                "box": (int(x1), int(y1), int(x2), int(y2)),
                "score": float(score),
                "h_rel": float((y2 - y1) / h0),
            })
        return results


def draw(frame, dets, fps=None):
    """在图上画框。绿框=人体，标注置信度与相对高度。"""
    for d in dets:
        x1, y1, x2, y2 = d["box"]
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 220, 0), 2)
        label = "person %.2f  h=%.2f" % (d["score"], d["h_rel"])
        cv2.putText(frame, label, (x1 + 2, max(14, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 0), 2)
    if fps is not None:
        cv2.putText(frame, "%.1f FPS" % fps, (10, 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 220, 255), 2)
        cv2.putText(frame, "person: %d" % len(dets), (10, 52),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 220, 255), 2)
    return frame

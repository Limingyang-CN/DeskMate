# -*- coding: utf-8 -*-
"""诊断三：直接调用 yolov5 官方的 non_max_suppression，看能否检出。"""

import sys

import cv2
import numpy as np
import torch

sys.path.insert(0, "/home/jetson/yolov5")

from models.common import non_max_suppression  # noqa: E402

W = "/home/jetson/yolov5/yolov5s.pt"


def letterbox(img, new_size=416, color=(114, 114, 114)):
    h, w = img.shape[:2]
    r = min(new_size / float(h), new_size / float(w))
    nw, nh = int(round(w * r)), int(round(h * r))
    img = cv2.resize(img, (nw, nh))
    dw, dh = (new_size - nw) / 2.0, (new_size - nh) / 2.0
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    return cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color), r, (left, top)


ckpt = torch.load(W, map_location="cpu")
model = ckpt["model"].float().eval()

for path in ["/home/jetson/deskmate/output/vision_1210_172515/frame_0016.jpg",
             "/home/jetson/nvcamtest_9588_s00_00000.jpg"]:
    img0 = cv2.imread(path)
    if img0 is None:
        continue
    img, r, pad = letterbox(img0, 416)
    t = img[:, :, ::-1].transpose(2, 0, 1)
    t = np.ascontiguousarray(t, dtype=np.float32) / 255.0
    x = torch.from_numpy(t).unsqueeze(0)

    with torch.no_grad():
        out = model(x)
    if isinstance(out, (tuple, list)):
        out = out[0]

    print("=" * 58)
    print("图:", path.split("/")[-1], img0.shape)
    for conf in (0.25, 0.10):
        det = non_max_suppression(out, conf_thres=conf, iou_thres=0.45)[0]
        print("  conf=%.2f -> 检出 %d 个框" % (conf, 0 if det is None else len(det)))
        if det is not None and len(det):
            for row in det[:5]:
                x1, y1, x2, y2, s, c = row.tolist()
                print("     box=(%.0f,%.0f,%.0f,%.0f) score=%.3f cls=%d" % (x1, y1, x2, y2, s, c))

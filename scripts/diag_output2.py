# -*- coding: utf-8 -*-
"""诊断二：用 letterbox 预处理，确认 objectness 列的真正位置与量级。"""

import sys

import cv2
import numpy as np
import torch

sys.path.insert(0, "/home/jetson/yolov5")

W = "/home/jetson/yolov5/yolov5s.pt"


def letterbox(img, new_size=416, color=(114, 114, 114)):
    h, w = img.shape[:2]
    r = min(new_size / float(h), new_size / float(w))
    nw, nh = int(round(w * r)), int(round(h * r))
    img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    dw, dh = (new_size - nw) / 2.0, (new_size - nh) / 2.0
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return img, r, (left, top)


def run(path):
    img0 = cv2.imread(path)
    if img0 is None:
        print("读图失败:", path)
        return
    img, r, pad = letterbox(img0, 416)
    t = img[:, :, ::-1].transpose(2, 0, 1)
    t = np.ascontiguousarray(t, dtype=np.float32) / 255.0
    x = torch.from_numpy(t).unsqueeze(0)

    ckpt = torch.load(W, map_location="cpu")
    model = ckpt["model"].float().eval()
    with torch.no_grad():
        out = model(x)
    if isinstance(out, (tuple, list)):
        out = out[0]
    p = out[0]
    print("=" * 58)
    print("图:", path, img0.shape, "-> letterbox 后", img.shape)
    print("输出:", tuple(p.shape))
    for col in range(4, 8):
        print("  第 %d 列 最大值 = %.6f" % (col, float(p[:, col].max())))
    obj = p[:, 4]
    top = obj.topk(5)
    print("  obj 前 5 大:", [round(float(v), 5) for v in top.values])
    for idx in top.indices[:3]:
        row = p[idx].numpy()
        cls = row[5:]
        cid = int(cls.argmax())
        print("    行 %d: xywh=%s obj=%.5f 最高类=%d 分数=%.4f 次高=%.4f"
              % (int(idx), np.round(row[:4], 2), row[4], cid, float(cls[cid]),
                 float(np.sort(cls)[-2])))
    # 用 sigmoid 后的解释再看一次
    sig = torch.sigmoid(obj)
    print("  若 obj 是 logit，sigmoid 后最大 = %.4f" % float(sig.max()))


for f in ["/home/jetson/deskmate/output/vision_1210_172515/frame_0016.jpg",
          "/home/jetson/nvcamtest_9588_s00_00000.jpg"]:
    try:
        run(f)
    except Exception as e:
        print("出错:", f, e)

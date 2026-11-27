#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""对比两种后端的检测结果：PyTorch vs TensorRT。

用同一张真实画面，分别跑两个后端，打印耗时、框坐标、置信度，
同时把画好框的图存到 /tmp，方便肉眼比对。

用法：
    python3 scripts/test_trt.py --backend torch
    python3 scripts/test_trt.py --backend trt
分两次跑，避免两个模型同时占显存/内存（Nano 只有 4 GB）。
"""

import argparse
import os
import sys
import time

sys.path.insert(0, "/home/jetson/deskmate/src")

import cv2                                    # noqa: E402

from camera import Camera                     # noqa: E402
from vision import PersonDetector             # noqa: E402

ENGINE = "/home/jetson/deskmate/models/yolov5s_trt_320_fp16.pth"


def get_frame(path, w, h):
    if os.path.exists(path):
        img = cv2.imread(path)
        if img is not None:
            return img
    cam = Camera(kind="csi0", width=w, height=h)
    img = None
    for _ in range(40):
        f = cam.read()
        if f is not None:
            img = f
            break
        time.sleep(0.1)
    cam.release()
    if img is None:
        raise SystemExit("拿不到画面")
    cv2.imwrite(path, img)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="trt", choices=("torch", "trt"))
    ap.add_argument("--imgsz", type=int, default=320)
    ap.add_argument("--frame", default="/tmp/frame.jpg")
    ap.add_argument("--n", type=int, default=20)
    args = ap.parse_args()

    img = get_frame(args.frame, 1280, 720)
    print("画面 %dx%d  来源 %s" % (img.shape[1], img.shape[0], args.frame))

    engine = ENGINE if args.backend == "trt" else None
    t0 = time.time()
    det = PersonDetector(imgsz=args.imgsz, engine=engine)
    print("%s 模型加载 %.1f s%s" % (args.backend, time.time() - t0,
                                   "（TensorRT 引擎）" if det.trt else "（PyTorch）"))

    det.detect(img)   # 预热
    t0 = time.time()
    for _ in range(args.n):
        dets = det.detect(img)
    ms = (time.time() - t0) / args.n * 1000.0
    print("%s: %.1f ms/帧  (%.1f FPS)  检出 %d 人"
          % (args.backend, ms, 1000.0 / ms, len(dets)))

    for i, d in enumerate(dets):
        x1, y1, x2, y2 = d["box"]
        print("  #%d box=(%d,%d,%d,%d)  w=%d h=%d  score=%.3f  h_rel=%.3f"
              % (i, x1, y1, x2, y2, x2 - x1, y2 - y1, d["score"], d["h_rel"]))

    vis = img.copy()
    for d in dets:
        x1, y1, x2, y2 = d["box"]
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 3)
        cv2.putText(vis, "%.2f" % d["score"], (x1 + 4, max(30, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
    out = "/tmp/det_%s.jpg" % args.backend
    cv2.imwrite(out, vis)
    print("已存图:", out)


if __name__ == "__main__":
    main()

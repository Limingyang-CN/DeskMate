#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""本地显示：摄像头画面 + 检测框 + 眼睛 + 状态栏。

不依赖网络、不依赖浏览器，直接在 Jetson 连接的 HDMI 显示器上开窗口。

用法（必须在图形会话里跑）：
    DISPLAY=:0 python3 ~/deskmate/scripts/simple_display.py

按 q 或 Esc 退出。
"""
import math
import os
import sys
import time

sys.path.insert(0, "/home/jetson/deskmate/src")
os.environ.setdefault("DISPLAY", ":0")

import cv2                                                  # noqa: E402
import numpy as np                                          # noqa: E402

from camera import Camera                                   # noqa: E402
from eye import BROW_OF, EyeRenderer                        # noqa: E402
from led_client import LedClient                            # noqa: E402
from state import BehaviorStateMachine                      # noqa: E402
from vision import PersonDetector, draw                     # noqa: E402

print("[1/4] 加载模型 ...")
det = PersonDetector(imgsz=320)

print("[2/4] 打开摄像头 ...")
cam = Camera(kind="csi0")
for _ in range(30):
    if cam.read() is not None:
        break
    time.sleep(0.2)

print("[3/4] 初始化状态机 ...")
sm = BehaviorStateMachine(t0=time.time())
renderer = EyeRenderer()
led = LedClient()
if not led.available:
    print("      注意：ledpwm 服务没在跑，灯不会亮")
    led = None

print("[4/4] 打开窗口 ...")
win = "DeskMate"
cv2.namedWindow(win, cv2.WINDOW_NORMAL)
cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

last = time.time()
fps_t, fps_n, fps = time.time(), 0, 0.0
op = dx = dy = br = 0.0


def ease(cur, tgt, dt, tau):
    return cur + (tgt - cur) * (1.0 - math.exp(-dt / tau))


print("运行中，按 q 或 Esc 退出")
try:
    while True:
        f = cam.read()
        if f is None:
            time.sleep(0.02)
            continue

        dets = det.detect(f)
        now = time.time()
        dt = max(0.001, min(0.2, now - last))
        last = now

        h_rel = tdx = tdy = 0.0
        if dets:
            b = max(dets, key=lambda p: p["box"][3] - p["box"][1])
            x1, y1, x2, y2 = b["box"]
            fh, fw = f.shape[:2]
            h_rel = (y2 - y1) / float(fh)
            tdx = ((x1 + x2) / 2.0 / fw - 0.5) * 2.0
            tdy = ((y1 + y2) / 2.0 / fh - 0.5) * 2.0

        st, t_op, t_dx, t_dy, t_br = sm.update(len(dets) > 0, h_rel, tdx, tdy, dt, now)

        op = ease(op, t_op, dt, 0.20)
        dx = ease(dx, t_dx, dt, 0.12)
        dy = ease(dy, t_dy, dt, 0.12)
        br = ease(br, t_br, dt, 0.30)
        if led is not None:
            led.set(br)

        fps_n += 1
        if now - fps_t >= 1.0:
            fps = fps_n / (now - fps_t)
            fps_t, fps_n = now, 0

        vis = draw(f, dets, fps)
        h, w = vis.shape[:2]

        # 眼睛贴到右下角（放大 2 倍，最近邻保持像素感）
        eye = renderer.render(op, dx, dy, brow=BROW_OF.get(st, "normal"))
        ew, eh = 256, 128
        if h > eh + 40 and w > ew + 40:
            eb = cv2.resize(np.array(eye.convert("L")), (ew, eh),
                            interpolation=cv2.INTER_NEAREST)
            eb = cv2.cvtColor(eb, cv2.COLOR_GRAY2BGR)
            y0, x0 = h - eh - 20, w - ew - 20
            vis[y0:y0 + eh, x0:x0 + ew] = eb

        cv2.putText(vis, "%s  person:%d  FPS:%.1f  light:%d%%"
                    % (st, len(dets), fps, int(br * 100)),
                    (14, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

        cv2.imshow(win, vis)
        if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
            break

except KeyboardInterrupt:
    pass
finally:
    cv2.destroyAllWindows()
    cam.release()
    if led is not None:
        led.stop()
    print("已退出")

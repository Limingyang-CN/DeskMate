#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""DeskMate 本地显示（解耦版）。

三个线程：
  reader   连续读帧，只保留最新一帧（30 FPS，受摄像头限制）
  detector 拿最新帧做检测，更新状态机与目标值（约 10 FPS）
  主线程   以固定节拍绘制并显示（目标 25–30 FPS）

绘制链路全部换成本地测试过的最快写法：
  cv2 画框（代替 PIL Draw，快 6 倍）
  cv2.resize NEAREST（代替 PIL BILINEAR，快 14 倍）
  PIL 只负责中文状态栏与眼睛粘贴
"""
import math
import os
import sys
import threading
import time

sys.path.insert(0, "/home/jetson/deskmate/src")
os.environ.setdefault("DISPLAY", ":0")

import cv2
import numpy as np
import tkinter as tk
from PIL import Image, ImageDraw, ImageFont, ImageTk

from camera import Camera
from eye import BROW_OF, EyeRenderer
from led_client import LedClient
from state import BehaviorStateMachine
from vision import PersonDetector

DET_INTERVAL = 0.10          # 检测线程最小间隔，秒
SHOW_MS = 33                 # 显示节拍，毫秒（约 30 FPS）
OUT_W, OUT_H = 1280, 960     # 输出尺寸（4:3，与摄像头一致，不裁切）
EYE_W, EYE_H = 208, 104      # 眼睛小窗尺寸


class Shared(object):
    """线程间共享状态。读写都要拿锁。"""

    def __init__(self):
        self.lock = threading.Lock()
        self.frame = None
        self.dets = []
        self.state = "SLEEP"
        self.t_open = 0.0
        self.t_dx = 0.0
        self.t_dy = 0.0
        self.t_bright = 0.0
        self.fps_det = 0.0
        self.det_ms = 0.0


S = Shared()
STOP = threading.Event()


def reader(cam):
    while not STOP.is_set():
        f = cam.read()
        if f is None:
            time.sleep(0.01)
            continue
        with S.lock:
            S.frame = f


def detector(det, sm):
    last = time.time()
    n, t0 = 0, time.time()
    while not STOP.is_set():
        with S.lock:
            f = S.frame
        if f is None:
            time.sleep(0.02)
            continue

        t1 = time.time()
        ds = det.detect(f)
        ms = (time.time() - t1) * 1000.0

        now = time.time()
        dt = max(0.001, min(0.3, now - last))
        last = now

        h_rel = tdx = tdy = 0.0
        if ds:
            b = max(ds, key=lambda p: p["box"][3] - p["box"][1])
            x1, y1, x2, y2 = b["box"]
            fh, fw = f.shape[:2]
            h_rel = (y2 - y1) / float(fh)
            tdx = ((x1 + x2) / 2.0 / fw - 0.5) * 2.0
            tdy = ((y1 + y2) / 2.0 / fh - 0.5) * 2.0

        st, to, tx, ty, tb = sm.update(len(ds) > 0, h_rel, tdx, tdy, dt, now)

        n += 1
        if now - t0 >= 1.0:
            fps = n / (now - t0)
            n, t0 = 0, now
        else:
            fps = S.fps_det

        with S.lock:
            S.dets = ds
            S.state = st
            S.t_open, S.t_dx, S.t_dy, S.t_bright = to, tx, ty, tb
            S.fps_det = fps
            S.det_ms = ms

        time.sleep(max(0.0, DET_INTERVAL - ms / 1000.0))


def load_font(size):
    for p in ("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"):
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


def ease(cur, tgt, dt, tau):
    return cur + (tgt - cur) * (1.0 - math.exp(-dt / tau))


def main():
    print("[1/4] 加载模型 ...")
    det = PersonDetector(imgsz=320)

    print("[2/4] 打开摄像头 ...")
    cam = Camera(kind="csi0")
    for _ in range(40):
        if cam.read() is not None:
            break
        time.sleep(0.2)

    print("[3/4] 初始化状态机 ...")
    sm = BehaviorStateMachine(t0=time.time())
    renderer = EyeRenderer()
    led = LedClient()
    if not led.available:
        print("      注意：ledpwm 未运行，灯不会亮")
        led = None

    print("[4/4] 打开窗口 ...")
    root = tk.Tk()
    root.title("DeskMate")
    root.configure(bg="black")
    root.attributes("-fullscreen", True)
    root.bind("<Escape>", lambda e: root.destroy())

    SW, SH = root.winfo_screenwidth(), root.winfo_screenheight()
    print("      屏幕 %dx%d，输出 %dx%d" % (SW, SH, OUT_W, OUT_H))

    label = tk.Label(root, bg="black", bd=0, highlightthickness=0)
    label.pack(expand=True, fill="both")

    f_big = load_font(24)
    f_sm = load_font(15)

    # 线程启动
    th_r = threading.Thread(target=reader, args=(cam,))
    th_d = threading.Thread(target=detector, args=(det, sm))
    for t in (th_r, th_d):
        t.daemon = True
        t.start()

    st = {"op": 0.0, "dx": 0.0, "dy": 0.0, "br": 0.0,
          "last": time.time(), "n": 0, "t0": time.time(), "fps": 0.0,
          "box": None}

    def loop():
        with S.lock:
            f = None if S.frame is None else S.frame.copy()
            dets = list(S.dets)
            state = S.state
            to, tx, ty, tb = S.t_open, S.t_dx, S.t_dy, S.t_bright
            fps_det = S.fps_det
            det_ms = S.det_ms

        if f is None:
            root.after(20, loop)
            return

        now = time.time()
        dt = max(0.001, min(0.2, now - st["last"]))
        st["last"] = now

        # 目标值来自检测线程，这里只做高频插值
        st["op"] = ease(st["op"], to, dt, 0.20)
        st["dx"] = ease(st["dx"], tx, dt, 0.12)
        st["dy"] = ease(st["dy"], ty, dt, 0.12)
        st["br"] = ease(st["br"], tb, dt, 0.30)
        if led is not None:
            led.set(st["br"])

        # 画框：cv2 在 numpy 上直接画，比 PIL 快很多
        for d in dets:
            x1, y1, x2, y2 = [int(v) for v in d["box"]]
            cv2.rectangle(f, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(f, "%.2f" % d.get("score", 0.0), (x1, max(14, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)

        # 缩放：INTER_NEAREST 是这里最省的一档（29 ms -> 2 ms）
        f = cv2.resize(f, (OUT_W, OUT_H), interpolation=cv2.INTER_NEAREST)

        # 转 PIL，只为了中文文字与眼睛粘贴
        img = Image.fromarray(f[:, :, ::-1])
        d = ImageDraw.Draw(img)

        eye = renderer.render(st["op"], st["dx"], st["dy"],
                              brow=BROW_OF.get(state, "normal"))
        img.paste(eye.convert("RGB").resize((EYE_W, EYE_H), Image.NEAREST),
                  (img.size[0] - EYE_W - 20, img.size[1] - EYE_H - 20))

        d.rectangle([0, 0, img.size[0], 44], fill=(0, 0, 0))
        d.text((14, 6), "%s   人数 %d   显示 %.0f FPS   检测 %.1f FPS (%.0f ms)   灯光 %d%%"
               % (state, len(dets), st["fps"], fps_det, det_ms, int(st["br"] * 100)),
               font=f_big, fill=(0, 255, 0))

        st["n"] += 1
        if now - st["t0"] >= 1.0:
            st["fps"] = st["n"] / (now - st["t0"])
            st["n"], st["t0"] = 0, now

        ph = ImageTk.PhotoImage(img)
        label.config(image=ph)
        label.image = ph

        root.after(SHOW_MS, loop)

    print("运行中，按 Esc 退出")
    try:
        root.after(200, loop)
        root.mainloop()
    except KeyboardInterrupt:
        pass
    finally:
        STOP.set()
        time.sleep(0.2)
        cv2.destroyAllWindows()
        try:
            cam.release()
        except Exception:
            pass
        if led is not None:
            led.stop()
        print("已退出")


if __name__ == "__main__":
    main()

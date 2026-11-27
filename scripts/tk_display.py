#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""本地显示（tkinter 版）。

为什么不用 cv2.imshow：
  OpenCV 4.1.1 的 GUI 后端链接的是 GTK+ 2，而 Jetson 桌面是 GTK+ 3。
  两者在同一进程里会直接崩溃：
    Gtk-ERROR: GTK+ 2.x symbols detected. Using GTK+ 2.x and GTK+ 3
               in the same process is not supported
  所以这里用 tkinter 开窗口、PIL 合成画面。cv2 只做图像处理
  （颜色转换、推理后处理），不碰 GUI，是安全的。

用法：
    DISPLAY=:0 python3 ~/deskmate/scripts/tk_display.py
按 Esc 退出。
"""
import math
import os
import sys
import time

sys.path.insert(0, "/home/jetson/deskmate/src")
os.environ.setdefault("DISPLAY", ":0")

import tkinter as tk                                        # noqa: E402

from PIL import Image, ImageDraw, ImageFont, ImageTk        # noqa: E402

from camera import Camera                                   # noqa: E402
from eye import BROW_OF, EyeRenderer                        # noqa: E402
from led_client import LedClient                            # noqa: E402
from state import BehaviorStateMachine                      # noqa: E402
from vision import PersonDetector                           # noqa: E402


def load_font(size):
    for p in ("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"):
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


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
root = tk.Tk()
root.title("DeskMate")
root.configure(bg="black")
root.attributes("-fullscreen", True)
root.bind("<Escape>", lambda e: root.destroy())

SW = root.winfo_screenwidth()
SH = root.winfo_screenheight()
print("      屏幕分辨率 %dx%d" % (SW, SH))

label = tk.Label(root, bg="black", bd=0, highlightthickness=0)
label.pack(expand=True, fill="both")

f_big = load_font(26)
f_small = load_font(16)

last = time.time()
fps_t, fps_n, fps = time.time(), 0, 0.0
op = dx = dy = br = 0.0


def ease(cur, tgt, dt, tau):
    return cur + (tgt - cur) * (1.0 - math.exp(-dt / tau))


def loop():
    global last, fps_t, fps_n, fps, op, dx, dy, br

    f = cam.read()
    if f is None:
        root.after(20, loop)
        return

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

    # BGR -> RGB 转 PIL
    img = Image.fromarray(f[:, :, ::-1])
    d = ImageDraw.Draw(img)

    for dd in dets:
        x1, y1, x2, y2 = dd["box"]
        d.rectangle([x1, y1, x2, y2], outline=(0, 255, 0), width=2)
        sc = dd.get("score", 0.0)
        d.text((x1 + 2, max(0, y1 - 20)), "%.2f" % sc, font=f_small, fill=(0, 255, 0))

    # 眼睛贴右下角
    eye = renderer.render(op, dx, dy, brow=BROW_OF.get(st, "normal"))
    ew, eh = 192, 96
    img.paste(eye.convert("RGB").resize((ew, eh), Image.NEAREST),
              (img.size[0] - ew - 16, img.size[1] - eh - 16))

    # 顶部状态条
    d.rectangle([0, 0, img.size[0], 38], fill=(0, 0, 0))
    d.text((12, 5), "%s   person:%d   FPS:%.1f   light:%d%%"
           % (st, len(dets), fps, int(br * 100)), font=f_big, fill=(0, 255, 0))

    # 缩放到屏幕
    img = img.resize((SW, SH), Image.BILINEAR)

    photo = ImageTk.PhotoImage(img)
    label.config(image=photo)
    label.image = photo

    root.after(15, loop)


print("运行中，按 Esc 退出")
try:
    root.after(150, loop)
    root.mainloop()
except KeyboardInterrupt:
    pass
finally:
    cam.release()
    if led is not None:
        led.stop()
    print("已退出")

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""本地全屏显示：直接在 Jetson 的 HDMI 显示器上显示，不经过浏览器。

为什么重写一个而不复用网页版：
  网页版（web_live.py）跑着 HTTP 服务 + 多个线程 + MJPEG 编码，
  一个进程吃掉 2 G 内存，3.9 G 的板子扛不住。
  这里用 OpenCV 直接画窗口，内存占用只有几十 MB。

界面分三块：
  ┌────────────────────────────┬──────────┐
  │  摄像头画面 + 检测框        │ 虚拟 OLED │
  │  （按屏幕比例缩放）         │ 眼睛      │
  │                            ├──────────┤
  │                            │ 亮度条    │
  └────────────────────────────┴──────────┘
  顶部一条状态栏：状态 / 人数 / FPS / 亮度

用法（必须指定 DISPLAY）：
    DISPLAY=:0 python3 scripts/run_display.py
    DISPLAY=:0 python3 scripts/run_display.py --fullscreen
    DISPLAY=:0 python3 scripts/run_display.py --no-led     # 不控灯

按 q 或 Esc 退出。
"""
import argparse
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))

import cv2                                                   # noqa: E402
import numpy as np                                           # noqa: E402
from PIL import Image, ImageDraw, ImageFont                  # noqa: E402

import config                                                # noqa: E402
from camera import Camera                                    # noqa: E402
from eye import BROW_OF, EyeRenderer                         # noqa: E402
from led_client import LedClient                             # noqa: E402
from state import BehaviorStateMachine                       # noqa: E402
from vision import PersonDetector, draw as draw_dets         # noqa: E402

# ---------- 画布尺寸（OpenCV 会拉伸到全屏）----------
W, H = 1280, 720
TOP_BAR = 56
SIDE_W = 320
MAIN_W = W - SIDE_W


def load_font(size):
    for path in ("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
                 "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"):
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                continue
    return ImageFont.load_default()


def ease(cur, target, dt, tau):
    return cur + (target - cur) * (1.0 - math.exp(-dt / tau))


class Display(object):
    """负责把一帧的所有信息合成到画布上。"""

    def __init__(self):
        self.f_top = load_font(26)
        self.f_big = load_font(34)
        self.f_mid = load_font(20)
        self.f_small = load_font(16)

    def compose(self, frame, dets, eye_img, state_cn, persons, fps, bright):
        canvas = Image.new("RGB", (W, H), (16, 17, 20))
        d = ImageDraw.Draw(canvas)

        # ---------- 顶栏 ----------
        d.rectangle([0, 0, W, TOP_BAR], fill=(28, 30, 36))
        d.text((20, 14), "DeskMate", font=self.f_top, fill=(235, 235, 240))
        d.text((180, 16), "│  状态：%s" % state_cn, font=self.f_mid, fill=(120, 220, 255))
        d.text((430, 16), "人数：%d" % persons, font=self.f_mid, fill=(200, 200, 210))
        d.text((570, 16), "检测 %.1f FPS" % fps, font=self.f_mid, fill=(200, 200, 210))
        d.text((790, 16), "灯光 %d%%" % int(bright * 100), font=self.f_mid, fill=(255, 210, 130))

        # ---------- 主画面 ----------
        if frame is not None:
            fh, fw = frame.shape[:2]
            box_w, box_h = MAIN_W, H - TOP_BAR
            scale = min(box_w / float(fw), box_h / float(fh))
            nw, nh = int(fw * scale), int(fh * scale)
            resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
            rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
            canvas.paste(Image.fromarray(rgb), ((box_w - nw) // 2, TOP_BAR + (box_h - nh) // 2))

        # ---------- 右侧栏 ----------
        x0 = MAIN_W
        d.rectangle([x0, TOP_BAR, W, H], fill=(24, 25, 30))
        d.line([x0, TOP_BAR, x0, H], fill=(60, 62, 70), width=2)

        # 虚拟 OLED 屏（把眼睛图放大 2 倍贴上去，带外壳）
        d.text((x0 + 20, TOP_BAR + 12), "OLED 屏幕", font=self.f_small, fill=(150, 150, 160))
        oled_w, oled_h = 256, 128
        ox = x0 + (SIDE_W - oled_w) // 2
        oy = TOP_BAR + 44
        # 外壳
        d.rounded_rectangle([ox - 8, oy - 8, ox + oled_w + 8, oy + oled_h + 8],
                            radius=6, fill=(45, 46, 52))
        # 屏幕底色（近黑）
        d.rectangle([ox, oy, ox + oled_w, oy + oled_h], fill=(8, 8, 10))
        if eye_img is not None:
            big = eye_img.convert("L").resize((oled_w, oled_h), Image.NEAREST)
            canvas.paste(Image.merge("RGB", (big, big, big)), (ox, oy))

        # 亮度条
        bar_y = oy + oled_h + 46
        d.text((x0 + 20, bar_y - 26), "灯带亮度", font=self.f_small, fill=(150, 150, 160))
        d.rounded_rectangle([x0 + 20, bar_y, x0 + 20 + 280, bar_y + 22],
                            radius=4, fill=(45, 46, 52))
        fill_w = int(280 * max(0.0, min(1.0, bright)))
        if fill_w > 0:
            d.rounded_rectangle([x0 + 20, bar_y, x0 + 20 + fill_w, bar_y + 22],
                                radius=4, fill=(255, 190, 90))

        # 底部提示
        d.text((x0 + 20, H - 60), "按 q 或 Esc 退出", font=self.f_small, fill=(110, 110, 120))

        return cv2.cvtColor(np.array(canvas), cv2.COLOR_RGB2BGR)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fullscreen", action="store_true", help="全屏显示")
    ap.add_argument("--no-led", action="store_true", help="不控灯")
    ap.add_argument("--imgsz", type=int, default=None)
    args = ap.parse_args()

    if not os.environ.get("DISPLAY"):
        os.environ["DISPLAY"] = ":0"
    print("使用 DISPLAY=%s" % os.environ["DISPLAY"])

    print("[1/4] 加载模型 ...")
    det = PersonDetector(imgsz=args.imgsz or 320)

    print("[2/4] 打开摄像头 ...")
    cam = Camera(kind="csi0")
    for _ in range(30):
        f = cam.read()
        if f is not None:
            break
        time.sleep(0.2)

    print("[3/4] 初始化状态机与渲染 ...")
    sm = BehaviorStateMachine(t0=time.time())
    renderer = EyeRenderer()
    led = None if args.no_led else LedClient()

    print("[4/4] 打开显示窗口 ...")
    win = "DeskMate"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    if args.fullscreen:
        cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    display = Display()
    openness, dx, dy, bright = 0.0, 0.0, 0.0, 0.0
    last_t = time.time()
    fps_t, fps_n, fps = time.time(), 0, 0.0
    cur_state = "SLEEP"

    print("开始。按 q 或 Esc 退出。")
    try:
        while True:
            frame = cam.read()
            if frame is None:
                time.sleep(0.02)
                continue

            dets = det.detect(frame)

            now = time.time()
            dt = max(1e-3, min(0.2, now - last_t))
            last_t = now

            # 画面占比与视线目标
            h_rel, tdx, tdy = 0.0, 0.0, 0.0
            if dets:
                big = max(dets, key=lambda p: p["box"][3] - p["box"][1])
                x1, y1, x2, y2 = big["box"]
                fh, fw = frame.shape[:2]
                h_rel = (y2 - y1) / float(fh)
                tdx = ((x1 + x2) / 2.0 / fw - 0.5) * 2.0
                tdy = ((y1 + y2) / 2.0 / fh - 0.5) * 2.0

            state, t_open, t_dx, t_dy, t_bright = sm.update(
                len(dets) > 0, h_rel, tdx, tdy, dt, now)
            cur_state = state

            openness = ease(openness, t_open, dt, 0.20)
            dx = ease(dx, t_dx, dt, 0.12)
            dy = ease(dy, t_dy, dt, 0.12)
            bright = ease(bright, t_bright, dt, 0.30)

            if led is not None:
                led.set(bright)

            eye_img = renderer.render(openness, dx, dy, brow=BROW_OF.get(state, "normal"))

            # FPS
            fps_n += 1
            if now - fps_t >= 1.0:
                fps = fps_n / (now - fps_t)
                fps_t, fps_n = now, 0

            vis = draw_dets(frame.copy(), dets, fps)
            canvas = display.compose(vis, dets, eye_img, sm.cn(), len(dets), fps, bright)
            cv2.imshow(win, canvas)

            k = cv2.waitKey(1) & 0xFF
            if k in (ord("q"), 27):
                break

    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        cam.release()
        if led is not None:
            led.stop()
        print("已退出")


if __name__ == "__main__":
    main()

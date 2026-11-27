# -*- coding: utf-8 -*-
"""DeskMate 主程序：视觉检测 -> 状态机 -> 眼睛 + 灯光。

硬件缺失时自动降级：
- 没有 OLED  -> 把每帧画面存成图片（output/run_xxx/）
- 没有 LED   -> 只在日志里记录目标亮度
因此不接任何外设也能完整验证软件逻辑。

用法：
    python3 scripts/run_app.py                 # 默认跑 60 秒
    python3 scripts/run_app.py --seconds 0     # 一直跑，Ctrl+C 停
    python3 scripts/run_app.py --no-oled       # 强制不碰 OLED
"""

import argparse
import math
import os
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))

import cv2   # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

import config  # noqa: E402
from camera import Camera  # noqa: E402
from eye import BROW_OF, Blink, EyeRenderer  # noqa: E402
from led_client import LedClient  # noqa: E402
from state import BehaviorStateMachine  # noqa: E402
from vision import PersonDetector, draw as draw_dets  # noqa: E402


# ----------------------------- 共享状态 -----------------------------
class Shared(object):
    def __init__(self):
        self.lock = threading.Lock()
        self.persons = []
        self.frame_h = 480
        self.frame_w = 640
        self.fps = 0.0


def infer_loop(detector, cam, sh, stop, log):
    """视觉线程：只管检测并把结果写进共享区，绝不等待下游。"""
    fps_t, fps_n = time.time(), 0
    while not stop.is_set():
        frame = cam.read()
        if frame is None:
            time.sleep(0.02)
            continue
        dets = detector.detect(frame)
        fps_n += 1
        now = time.time()
        if now - fps_t >= 1.0:
            fps = fps_n / (now - fps_t)
            fps_t, fps_n = now, 0
        else:
            fps = sh.fps
        with sh.lock:
            sh.persons = dets
            sh.frame_h, sh.frame_w = frame.shape[:2]
            sh.fps = fps


def ease(cur, target, dt, tau):
    return cur + (target - cur) * (1.0 - math.exp(-dt / tau))


def load_font(size=16):
    for p in ("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
              "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf"):
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


def compose(frame_bgr, eye_img, state_cn, n_person, fps, bright, font):
    """把摄像头画面与眼睛拼成一张图，方便不接硬件时直接看效果。"""
    h, w = frame_bgr.shape[:2]
    base = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))

    eye_big = eye_img.convert("RGB").resize((256, 128), Image.NEAREST)

    canvas = Image.new("RGB", (w, h), (0, 0, 0))
    canvas.paste(base, (0, 0))
    canvas.paste(eye_big, (w - 256 - 10, h - 128 - 10))

    d = ImageDraw.Draw(canvas)
    d.rectangle([8, 8, 8 + 300, 8 + 62], fill=(0, 0, 0))
    d.text((14, 12), "状态: %s" % state_cn, fill=(255, 220, 0), font=font)
    d.text((14, 32), "人数: %d   FPS: %.1f" % (n_person, fps), fill=(255, 220, 0), font=font)
    d.text((14, 52), "亮度: %.0f%%" % (bright * 100), fill=(255, 220, 0), font=font)
    return canvas



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=60.0, help="运行时长，0 表示不限")
    ap.add_argument("--camera", default=config.CAMERA)
    ap.add_argument("--imgsz", type=int, default=config.IMG_SIZE)
    ap.add_argument("--no-oled", action="store_true")
    ap.add_argument("--no-led", action="store_true")
    ap.add_argument("--save-every", type=int, default=10, help="每多少帧存一张合成图")
    args = ap.parse_args()

    tag = time.strftime("%m%d_%H%M%S")
    out_dir = os.path.join(config.OUTPUT, "run_" + tag)
    if not os.path.isdir(out_dir):
        os.makedirs(out_dir)
    log_path = os.path.join(out_dir, "events.log")
    log_f = open(log_path, "w")

    def log(msg):
        line = "[%s] %s" % (time.strftime("%H:%M:%S"), msg)
        print(line)
        log_f.write(line + "\n")
        log_f.flush()

    log("=" * 50)
    log("DeskMate 启动  输出目录 %s" % out_dir)

    # ---------- 模型 ----------
    log("[1/5] 加载模型 ...")
    detector = PersonDetector(imgsz=args.imgsz)
    log("      设备 %s，输入 %d" % (detector.device, args.imgsz))

    # ---------- 摄像头 ----------
    log("[2/5] 打开摄像头 ...")
    cam = Camera(args.camera)
    log("      %s 已打开" % args.camera)

    # ---------- 显示与灯光（可能降级） ----------
    log("[3/5] 初始化 OLED 与 LED ...")
    oled = None
    if not args.no_oled:
        try:
            from ssd1306 import SSD1306
            oled = SSD1306()
            log("      OLED 已连接")
        except Exception as exc:
            log("      OLED 不可用（%s），改为存图模式" % type(exc).__name__)

    pwm = None
    if not args.no_led:
        try:
            pwm = LedClient()
            if pwm.available:
                log("      LED 已连接（经 ledpwm 守护进程，100 Hz）")
            else:
                log("      ledpwm 守护进程未运行，仅记录目标亮度")
                pwm = None
        except Exception as exc:
            log("      LED 不可用（%s），仅记录目标亮度" % type(exc).__name__)

    # ---------- 状态机与渲染 ----------
    log("[4/5] 初始化状态机与渲染 ...")
    sm = BehaviorStateMachine(t0=time.time())
    renderer = EyeRenderer()
    blink = Blink(seed=int(time.time()) & 0xFFFF)
    font = load_font(16)

    sh = Shared()
    stop = threading.Event()
    th = threading.Thread(target=infer_loop, args=(detector, cam, sh, stop, log))
    th.daemon = True
    th.start()

    log("[5/5] 进入主循环" + ("（不限时，Ctrl+C 退出）" if args.seconds == 0 else "，运行 %.0f 秒" % args.seconds))

    openness, px, py, bright = 0.0, 0.0, 0.0, 0.0
    last = time.time()
    t_start = last
    frame_i = 0
    saved = 0
    cur_state = sm.state
    period = 1.0 / 20.0

    try:
        while True:
            now = time.time()
            dt = now - last
            if dt < period:
                time.sleep(0.003)
                continue
            last = now

            with sh.lock:
                persons = list(sh.persons)
                fh = sh.frame_h or 480
                fw = sh.frame_w or 640
                fps = sh.fps

            has = len(persons) > 0
            h_rel = 0.0
            tdx = tdy = 0.0
            if has:
                big = max(persons, key=lambda p: p["box"][3] - p["box"][1])
                x1, y1, x2, y2 = big["box"]
                h_rel = (y2 - y1) / float(fh)
                tdx = ((x1 + x2) / 2.0 / fw - 0.5) * 2.0
                tdy = ((y1 + y2) / 2.0 / fh - 0.5) * 2.0

            state, t_open, t_dx, t_dy, t_bright = sm.update(has, h_rel, tdx, tdy, dt, now)
            if state != cur_state:
                log("状态迁移  %-10s -> %-10s  (h_rel=%.3f 人数=%d)"
                    % (cur_state, state, h_rel, len(persons)))
                cur_state = state

            # 缓动
            b = blink.update(dt)
            px = ease(px, t_dx, dt, 0.12)
            py = ease(py, t_dy, dt, 0.12)
            openness = ease(openness, t_open * (1.0 - b), dt, 0.20)
            bright = ease(bright, t_bright, dt, 0.30)

            eye_img = renderer.render(openness, px, py, brow=BROW_OF.get(cur_state, "normal"))

            if oled is not None:
                try:
                    oled.display(eye_img)
                except Exception:
                    oled = None
                    log("OLED 写入失败，切换到存图模式")

            if pwm is not None:
                try:
                    pwm.set(bright)
                except Exception:
                    pass

            # 存合成图，让不接硬件的人也能看到效果
            frame_i += 1
            if args.save_every > 0 and frame_i % args.save_every == 0:
                cam_vis = None
                try:
                    cam_vis = cam.read()
                except Exception:
                    pass
                if cam_vis is not None:
                    draw_dets(cam_vis, persons, fps=fps)
                    img = compose(cam_vis, eye_img, sm.cn, len(persons), fps, bright, font)
                    img.save(os.path.join(out_dir, "shot_%04d.jpg" % frame_i), quality=85)
                    saved += 1

            if args.seconds and (time.time() - t_start) > args.seconds:
                log("达到设定时长，正常退出")
                break

    except KeyboardInterrupt:
        log("用户中断")
    finally:
        stop.set()
        time.sleep(0.2)
        cam.release()
        if pwm is not None:
            try:
                # 只把亮度置零，不碰 GPIO：引脚由 ledpwm 守护进程持有，
                # 这里若去 cleanup，会把它手上的引脚重置掉，灯反而失控
                pwm.stop()
            except Exception:
                pass
        if oled is not None:
            try:
                oled.clear()
            except Exception:
                pass
        dur = time.time() - t_start
        log("运行结束：%.1f s，存图 %d 张" % (dur, saved))
        log("产物目录：%s" % out_dir)
        log_f.close()


if __name__ == "__main__":
    main()

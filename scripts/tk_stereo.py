#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""DeskMate 双目显示。

布局（1280x720）：
    ┌─────────────┬─────────────┐
    │  csi0 左目   │  csi1 右目   │  360 px
    ├─────────────┴─────────────┤
    │  状态栏                    │  40 px
    │  眼睛（放大）   数值        │  320 px
    └───────────────────────────┘

检测只跑左目：两路都检测没有必要，书桌场景左右视图内容几乎相同，
而 h_rel（人体框占比）在主摄上更稳定。右目用于展示与后续视差测距。

性能要点与单目版一致：
  cv2.cvtColor 而不是 f[:, :, ::-1]（后者是负步长切片，慢 18 倍）
  检测放独立进程（绕开 GIL）
"""
import argparse
import math
import os
import sys
import time

SRC = "/home/jetson/deskmate/src"
sys.path.insert(0, SRC)
os.environ.setdefault("DISPLAY", ":0")

import cv2                                          # noqa: E402
import numpy as np                                  # noqa: E402
import tkinter as tk                                # noqa: E402
import multiprocessing as mp                        # noqa: E402
from PIL import Image, ImageDraw, ImageFont, ImageTk  # noqa: E402

from camera import Camera                           # noqa: E402
from eye import BROW_OF, EyeRenderer                # noqa: E402
from led_client import LedClient                    # noqa: E402
from state import CN_NAME, BehaviorStateMachine     # noqa: E402

CAM_W, CAM_H = 1280, 720
TILE_W, TILE_H = 640, 360          # 每个摄像头的显示尺寸
OUT_W, OUT_H = 1280, 720
VIEW_H = TILE_H                    # 双摄区域高度
BAR_H = 40                         # 状态栏高度
EYE_W, EYE_H = 440, 220            # 放大的眼睛
SEND_INTERVAL = 0.18


def detect_worker(weights, imgsz, q_in, q_out):
    try:
        sys.path.insert(0, SRC)
        from vision import PersonDetector
        det = PersonDetector(weights=weights, imgsz=imgsz)
        q_out.put((-1, []))
    except Exception as exc:
        q_out.put((-2, "加载失败: %s" % exc))
        return

    while True:
        try:
            item = q_in.get(timeout=3.0)
        except Exception:
            continue
        if item is None:
            break
        seq, frame = item
        try:
            ds = det.detect(frame)
        except Exception:
            ds = []
        while True:
            try:
                q_out.get_nowait()
            except Exception:
                break
        q_out.put((seq, ds))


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


def pick_weights(explicit=None):
    if explicit:
        return explicit
    home = os.path.expanduser("~")
    for name in ("yolov5n.pt", "yolov5s.pt"):
        for d in ("deskmate/models", "yolov5"):
            p = os.path.join(home, d, name)
            if os.path.isfile(p):
                return p
    return os.path.join(home, "yolov5", "yolov5s.pt")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=None)
    ap.add_argument("--imgsz", type=int, default=256)
    ap.add_argument("--send", type=float, default=SEND_INTERVAL)
    ap.add_argument("--fullscreen", action="store_true")
    ap.add_argument("--single", action="store_true", help="只开左目（右目不可用时）")
    args = ap.parse_args()

    weights = pick_weights(args.weights)
    if not os.path.isfile(weights):
        print("找不到模型：%s" % weights)
        raise SystemExit(2)
    print("模型 %s | 输入 %d" % (weights, args.imgsz))

    mctx = mp.get_context("fork")
    q_in = mctx.Queue(maxsize=2)
    q_out = mctx.Queue(maxsize=4)
    proc = mctx.Process(target=detect_worker, args=(weights, args.imgsz, q_in, q_out))
    proc.daemon = True
    proc.start()

    print("等待检测进程加载模型 ...")
    t0 = time.time()
    while time.time() - t0 < 90:
        try:
            seq, payload = q_out.get(timeout=1.0)
        except Exception:
            if not proc.is_alive():
                print("检测进程已退出")
                raise SystemExit(3)
            continue
        if seq == -2:
            print("检测进程报错：%s" % payload)
            raise SystemExit(4)
        if seq == -1:
            print("检测进程就绪（%.1f s）" % (time.time() - t0))
            break

    print("打开左目 csi0 ...")
    cam0 = Camera(kind="csi0", width=CAM_W, height=CAM_H)
    cam1 = None
    if not args.single:
        print("打开右目 csi1 ...")
        try:
            cam1 = Camera(kind="csi1", width=CAM_W, height=CAM_H)
            print("      双目就绪")
        except Exception as exc:
            print("      右目打不开（%s），降级为单目" % type(exc).__name__)
            cam1 = None

    sm = BehaviorStateMachine(t0=time.time())
    renderer = EyeRenderer()
    led = LedClient()
    if not led.available:
        print("      注意：ledpwm 未运行，灯不会亮")
        led = None

    root = tk.Tk()
    root.title("DeskMate Stereo")
    root.configure(bg="black")
    if args.fullscreen:
        root.attributes("-fullscreen", True)
    else:
        root.geometry("%dx%d" % (OUT_W, OUT_H))
    root.bind("<Escape>", lambda e: root.destroy())

    label = tk.Label(root, bg="black", bd=0, highlightthickness=0)
    label.pack(expand=True, fill="both")

    f_big = load_font(22)
    f_mid = load_font(18)

    st = {"op": 0.0, "dx": 0.0, "dy": 0.0, "br": 0.0, "last": time.time(),
          "n": 0, "t0": time.time(), "fps": 0.0, "seq": 0, "last_send": 0.0,
          "dets": [], "c1_fail": 0}

    def loop():
        f0 = cam0.read()
        if f0 is None:
            root.after(10, loop)
            return

        f1 = None
        if cam1 is not None:
            f1 = cam1.read()
            if f1 is None:
                st["c1_fail"] += 1

        now = time.time()
        dt = max(0.001, min(0.2, now - st["last"]))
        st["last"] = now

        # ---- 发帧给检测进程（用左目原图，保证 h_rel 不受缩放影响）----
        st["seq"] += 1
        if now - st["last_send"] >= args.send and not q_in.full():
            try:
                q_in.put_nowait((st["seq"], f0.copy()))
                st["last_send"] = now
            except Exception:
                pass

        while True:
            try:
                sq, ds = q_out.get_nowait()
            except Exception:
                break
            if isinstance(ds, list) and sq >= 0:
                st["dets"] = ds

        dets = st["dets"]

        # ---- 状态机（h_rel 用左目原图尺度）----
        h_rel = tdx = tdy = 0.0
        if dets:
            b = max(dets, key=lambda p: p["box"][3] - p["box"][1])
            x1, y1, x2, y2 = b["box"]
            fh, fw = f0.shape[:2]
            h_rel = (y2 - y1) / float(fh)
            tdx = ((x1 + x2) / 2.0 / fw - 0.5) * 2.0
            tdy = ((y1 + y2) / 2.0 / fh - 0.5) * 2.0

        state, to, tx, ty, tb = sm.update(len(dets) > 0, h_rel, tdx, tdy, dt, now)
        st["op"] = ease(st["op"], to, dt, 0.20)
        st["dx"] = ease(st["dx"], tx, dt, 0.12)
        st["dy"] = ease(st["dy"], ty, dt, 0.12)
        st["br"] = ease(st["br"], tb, dt, 0.30)
        if led is not None:
            led.set(st["br"])

        # ---- 拼双摄视图 ----
        canvas = np.zeros((OUT_H, OUT_W, 3), np.uint8)
        left = cv2.resize(f0, (TILE_W, TILE_H), interpolation=cv2.INTER_NEAREST)
        if f1 is not None:
            right = cv2.resize(f1, (TILE_W, TILE_H), interpolation=cv2.INTER_NEAREST)
        else:
            right = np.zeros((TILE_H, TILE_W, 3), np.uint8)

        canvas[0:TILE_H, 0:TILE_W] = left
        canvas[0:TILE_H, TILE_W:OUT_W] = right
        cv2.line(canvas, (TILE_W, 0), (TILE_W, TILE_H), (0, 200, 255), 2)

        # 框只画在左半（坐标 /2），右半不重复画
        sx = TILE_W / float(f0.shape[1])
        sy = TILE_H / float(f0.shape[0])
        for d in dets:
            x1, y1, x2, y2 = [int(v) for v in d["box"]]
            a = (int(x1 * sx), int(y1 * sy))
            b = (int(x2 * sx), int(y2 * sy))
            cv2.rectangle(canvas, a, b, (0, 255, 0), 2)
            cv2.putText(canvas, "%.2f" % d.get("score", 0.0),
                        (a[0] + 2, max(16, a[1] - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2, cv2.LINE_AA)

        cv2.putText(canvas, "L  csi0", (10, TILE_H - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 255), 2, cv2.LINE_AA)
        cv2.putText(canvas, "R  csi1", (TILE_W + 10, TILE_H - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 255), 2, cv2.LINE_AA)

        # ---- 眼睛贴到下半区 ----
        eye = renderer.render(st["op"], st["dx"], st["dy"],
                              brow=BROW_OF.get(state, "normal"))
        eye_rgb = np.array(eye.convert("RGB").resize((EYE_W, EYE_H), Image.NEAREST))
        ex = (OUT_W - EYE_W) // 2
        ey = VIEW_H + BAR_H + 30
        canvas[ey:ey + EYE_H, ex:ex + EYE_W] = eye_rgb

        # ---- 转 PIL 画中文 ----
        img = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
        d = ImageDraw.Draw(img)

        d.rectangle([0, VIEW_H, OUT_W, VIEW_H + BAR_H], fill=(0, 0, 0))
        d.text((14, VIEW_H + 8),
               "%s   人数 %d   显示 %.0f FPS   灯光 %d%%   h_rel %.2f"
               % (CN_NAME.get(state, state), len(dets), st["fps"],
                  int(st["br"] * 100), h_rel),
               font=f_big, fill=(0, 255, 0))

        # 左下、右下的信息
        d.text((20, ey + 20), "左目检测", font=f_mid, fill=(120, 200, 255))
        d.text((20, ey + 50), "csi0 画幅 1280x720", font=f_mid, fill=(110, 110, 110))
        d.text((20, ey + 78), "检测输入 %d" % args.imgsz, font=f_mid, fill=(110, 110, 110))
        if cam1 is not None:
            d.text((OUT_W - 200, ey + 20), "右目", font=f_mid, fill=(120, 200, 255))
            d.text((OUT_W - 200, ey + 50), "csi1 仅显示", font=f_mid, fill=(110, 110, 110))
        else:
            d.text((OUT_W - 210, ey + 20), "右目未连接", font=f_mid, fill=(200, 120, 120))

        st["n"] += 1
        if now - st["t0"] >= 1.0:
            st["fps"] = st["n"] / (now - st["t0"])
            st["n"], st["t0"] = 0, now
            sys.stdout.write("\r  显示 %5.1f FPS | 人数 %d | 灯光 %3d%% | %s   "
                             % (st["fps"], len(dets), int(st["br"] * 100),
                                CN_NAME.get(state, state)))
            sys.stdout.flush()

        ph = ImageTk.PhotoImage(img)
        label.config(image=ph)
        label.image = ph
        root.after(1, loop)

    print("运行中，按 Esc 退出")
    try:
        root.after(100, loop)
        root.mainloop()
    except KeyboardInterrupt:
        pass
    finally:
        try:
            q_in.put_nowait(None)
        except Exception:
            pass
        time.sleep(0.3)
        if proc.is_alive():
            proc.terminate()
        for c in (cam0, cam1):
            try:
                if c is not None:
                    c.release()
            except Exception:
                pass
        if led is not None:
            led.stop()
        print("\n已退出")


if __name__ == "__main__":
    main()

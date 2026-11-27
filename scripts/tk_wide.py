#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""DeskMate 双路合成宽画幅。

做什么：
    把左右两路画面无缝合成**一张**连续画面，中间用渐变过渡消除接缝，
    看起来像一台超宽幅相机拍的，而不是两张照片并排摆。

不做什么：
    不算视差、不做深度、不做测距。那些计算量太大，会让帧率掉到 8 FPS。
    这里只做拼接，帧率与单目版持平。

关于「视野变广」的物理事实：
    平行安装的两个镜头间距只有几厘米，拍到的内容高度重叠，拼接后画幅变宽
    但内容重复，视野并不会真的变广。要让视野真正扩大，必须把两个镜头掰开
    一个夹角（左右各偏 20-30°），此时重叠区变小、总视角接近两倍。
    如果以后加了可调机构，本程序的融合区宽度调小即可适配。

性能：两个读帧线程并行，主线程只做缩放与拼接，不做任何逐像素重计算。
"""
import argparse
import math
import os
import sys
import threading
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

CAM_W, CAM_H = 640, 360            # 单路采集（双路 720p 会超带宽）
TILE_W, TILE_H = 640, 360          # 合成后每路占的宽度
VIEW_W = TILE_W * 2                # 1280
OUT_W, OUT_H = 1280, 720
VIEW_Y = 60                        # 画面起始 y（上方留状态栏）
EYE_W, EYE_H = 300, 150
SEND_INTERVAL = 0.18
BLEND = 160                        # 融合区宽度（像素），越大接缝越柔和
STALE = 0.6


class Grabber(threading.Thread):
    """独立读帧线程：Camera.read() 阻塞，放主循环里某路一没帧就卡死界面。"""

    def __init__(self, cam):
        threading.Thread.__init__(self)
        self.daemon = True
        self.cam = cam
        self.frame = None
        self.t = 0.0
        self.alive = True

    def run(self):
        while self.alive:
            try:
                f = self.cam.read()
            except Exception:
                time.sleep(0.05)
                continue
            if f is None:
                time.sleep(0.01)
                continue
            self.frame = f
            self.t = time.time()

    def get(self, max_age=STALE):
        f = self.frame
        if f is None or time.time() - self.t > max_age:
            return None
        return f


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


def stitch(left, right, blend=BLEND):
    """横向拼接并在接缝处做线性渐变融合。

    两路内容高度重叠，直接 hstack 会在正中留一条看得见的硬接缝。
    用宽度 blend 的渐变带把左图逐渐过渡到右图，接缝就消失了。
    """
    h = left.shape[0]
    out = np.empty((h, TILE_W * 2, 3), np.uint8)
    out[:, :TILE_W] = left
    out[:, TILE_W:] = right

    half = blend // 2
    x0 = TILE_W - half
    x1 = TILE_W + half
    if x1 > TILE_W * 2:
        x1 = TILE_W * 2
    if x0 < 0:
        x0 = 0
    xs = np.arange(x0, x1)
    # 左图索引（超出左图右边界就用最后一列）
    xl = np.clip(xs, 0, TILE_W - 1)
    # 右图索引（不足左边界就用第一列）
    xr = np.clip(xs - TILE_W, 0, TILE_W - 1)
    a = np.linspace(0.0, 1.0, len(xs), dtype=np.float32)[None, :, None]
    out[:, x0:x1] = (left[:, xl] * (1.0 - a) + right[:, xr] * a).astype(np.uint8)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=None)
    ap.add_argument("--imgsz", type=int, default=256)
    ap.add_argument("--cam-w", type=int, default=CAM_W)
    ap.add_argument("--cam-h", type=int, default=CAM_H)
    ap.add_argument("--blend", type=int, default=BLEND, help="融合区宽度")
    ap.add_argument("--single", action="store_true")
    ap.add_argument("--fullscreen", action="store_true")
    args = ap.parse_args()

    weights = pick_weights(args.weights)
    if not os.path.isfile(weights):
        print("找不到模型：%s" % weights)
        raise SystemExit(2)
    print("模型 %s | 检测 %d | 采集 %dx%d | 融合区 %d px"
          % (weights, args.imgsz, args.cam_w, args.cam_h, args.blend))
    sys.stdout.flush()

    mctx = mp.get_context("fork")
    q_in = mctx.Queue(maxsize=2)
    q_out = mctx.Queue(maxsize=4)
    proc = mctx.Process(target=detect_worker, args=(weights, args.imgsz, q_in, q_out))
    proc.daemon = True
    proc.start()

    print("等待检测进程 ...")
    sys.stdout.flush()
    t0 = time.time()
    while time.time() - t0 < 90:
        try:
            seq, payload = q_out.get(timeout=1.0)
        except Exception:
            if not proc.is_alive():
                raise SystemExit(3)
            continue
        if seq == -2:
            print("检测进程报错：%s" % payload)
            raise SystemExit(4)
        if seq == -1:
            print("就绪（%.1f s）" % (time.time() - t0))
            sys.stdout.flush()
            break

    print("打开左目 ...")
    sys.stdout.flush()
    cam0 = Camera(kind="csi0", width=args.cam_w, height=args.cam_h)
    cam1 = None
    if not args.single:
        print("打开右目 ...")
        sys.stdout.flush()
        try:
            cam1 = Camera(kind="csi1", width=args.cam_w, height=args.cam_h)
        except Exception as exc:
            print("右目打不开（%s），降级单路" % type(exc).__name__)

    g0 = Grabber(cam0)
    g0.start()
    g1 = None
    if cam1 is not None:
        g1 = Grabber(cam1)
        g1.start()

    for _ in range(100):
        if g0.get(5.0) is not None:
            break
        time.sleep(0.1)

    sm = BehaviorStateMachine(t0=time.time())
    renderer = EyeRenderer()
    led = LedClient()
    if not led.available:
        print("注意：ledpwm 未运行")

    root = tk.Tk()
    root.title("DeskMate Wide")
    root.configure(bg="black")
    if args.fullscreen:
        root.attributes("-fullscreen", True)
    else:
        root.geometry("%dx%d" % (OUT_W, OUT_H))
    root.bind("<Escape>", lambda e: root.destroy())

    label = tk.Label(root, bg="black", bd=0, highlightthickness=0)
    label.pack(expand=True, fill="both")

    f_big = load_font(22)
    f_sm = load_font(15)

    st = {"op": 0.0, "dx": 0.0, "dy": 0.0, "br": 0.0, "last": time.time(),
          "n": 0, "t0": time.time(), "fps": 0.0, "seq": 0, "last_send": 0.0,
          "dets": [], "dual": g1 is not None}

    def loop():
        f0 = g0.get()
        if f0 is None:
            root.after(20, loop)
            return
        f1 = g1.get() if g1 is not None else None

        now = time.time()
        dt = max(0.001, min(0.2, now - st["last"]))
        st["last"] = now

        # 检测发帧
        st["seq"] += 1
        if now - st["last_send"] >= SEND_INTERVAL and not q_in.full():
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
        st["dx"] = ease(st["dx"], tdx, dt, 0.12)
        st["dy"] = ease(st["dy"], tdy, dt, 0.12)
        st["br"] = ease(st["br"], tb, dt, 0.30)
        if led is not None:
            led.set(st["br"])

        # ---- 合成 ----
        L = cv2.resize(f0, (TILE_W, TILE_H), interpolation=cv2.INTER_NEAREST)
        if f1 is not None:
            R = cv2.resize(f1, (TILE_W, TILE_H), interpolation=cv2.INTER_NEAREST)
            view = stitch(L, R, args.blend)
        else:
            view = np.hstack([L, L])

        canvas = np.zeros((OUT_H, OUT_W, 3), np.uint8)
        # 拼接图已是 1280 宽、360 高（32:9）。保持这个比例就是高度 360，
        # 不能拉伸到 720——那会把画面里的人纵向拉长一倍。
        vh = TILE_H
        view = cv2.resize(view, (OUT_W, vh), interpolation=cv2.INTER_NEAREST)
        canvas[VIEW_Y:VIEW_Y + vh, :] = view
        # 框坐标从原始帧映射到显示：横向按总缩放，纵向比例是 1
        sx = OUT_W / float(f0.shape[1])
        sy = vh / float(f0.shape[0])

        for d in dets:
            x1, y1, x2, y2 = [int(v) for v in d["box"]]
            a = (int(x1 * sx), int(y1 * sy) + VIEW_Y)
            b = (int(x2 * sx), int(y2 * sy) + VIEW_Y)
            cv2.rectangle(canvas, a, b, (0, 255, 0), 2)
            cv2.putText(canvas, "%.2f" % d.get("score", 0.0),
                        (a[0] + 2, max(VIEW_Y + 18, a[1] - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2, cv2.LINE_AA)

        eye = renderer.render(st["op"], st["dx"], st["dy"],
                              brow=BROW_OF.get(state, "normal"))
        eye_rgb = np.array(eye.convert("RGB").resize((EYE_W, EYE_H), Image.NEAREST))
        ex = OUT_W - EYE_W - 24
        ey = OUT_H - EYE_H - 22
        canvas[ey:ey + EYE_H, ex:ex + EYE_W] = eye_rgb

        img = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
        d = ImageDraw.Draw(img)

        d.rectangle([0, 0, OUT_W, 48], fill=(0, 0, 0))
        d.text((14, 9),
               "%s   人数 %d   %.0f FPS   灯光 %d%%   %s"
               % (CN_NAME.get(state, state), len(dets), st["fps"],
                  int(st["br"] * 100), "双路合成" if st["dual"] else "单路"),
               font=f_big, fill=(0, 255, 0))

        d.text((20, OUT_H - 40),
               "左目 ← %s → 右目（渐变融合 %d px）" % (
                   "无缝" if st["dual"] else "未连接", args.blend),
               font=f_sm, fill=(120, 120, 120))

        st["n"] += 1
        if now - st["t0"] >= 1.0:
            st["fps"] = st["n"] / (now - st["t0"])
            st["n"], st["t0"] = 0, now
            sys.stdout.write("\r  %.1f FPS | %s | 人数 %d | %s   "
                             % (st["fps"], CN_NAME.get(state, state), len(dets),
                                "双路" if st["dual"] else "单路"))
            sys.stdout.flush()

        ph = ImageTk.PhotoImage(img)
        label.config(image=ph)
        label.image = ph
        root.after(1, loop)

    print("运行中，按 Esc 退出")
    sys.stdout.flush()
    try:
        root.after(120, loop)
        root.mainloop()
    except KeyboardInterrupt:
        pass
    finally:
        g0.alive = False
        if g1 is not None:
            g1.alive = False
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

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""DeskMate 双路对齐融合。

为什么不是「拼接」：
    实测两路水平位移只有 4.6 px（画面宽 640），重叠度超过 99%。
    把它们并排拼起来，等于把同一张图平移几个像素再放一遍，
    结果必然是「两个脸」。刚性平行安装下，视野无法靠拼接扩大。

这里做的是「叠加融合」，即把两只眼睛看到的东西合成一幅：
    1. 用相位相关测出两路的平移量（同一物体在两张图里的位置差）
    2. 按这个平移把右图 warp 到左图坐标系，让它们严格对齐
    3. 两路按各自亮度归一化后取平均

收益：
    两个传感器噪声互不相关，平均后噪声降到 1/√2，即信噪比提升约 41%。
    弱光下差别很明显：单路画面有颗粒感，融合后变干净。
    这正是人眼的做法——两只眼睛看同一个东西，大脑融合成一幅更清楚的像。

不做的事：
    不拼宽画幅（物理上做不到）、不测距（计算量太大）。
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

CAM_W, CAM_H = 640, 360
OUT_W, OUT_H = 1280, 720
VIEW_Y = 60
EYE_W, EYE_H = 300, 150
SEND_INTERVAL = 0.18
ALIGN_EVERY = 8                    # 每 N 帧重算对齐量（降采样后计算，开销很小）
ALIGN_SMOOTH = 7                   # 对最近 N 次测量取中位数，抑制跳变
STALE = 0.6


class Grabber(threading.Thread):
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=None)
    ap.add_argument("--imgsz", type=int, default=256)
    ap.add_argument("--cam-w", type=int, default=CAM_W)
    ap.add_argument("--cam-h", type=int, default=CAM_H)
    ap.add_argument("--single", action="store_true", help="只用左路，便于对比")
    ap.add_argument("--mix", type=float, default=0.25,
                    help="右路最大权重，0.25 表示最多占 1/4，越小越不会有重影")
    ap.add_argument("--thresh", type=float, default=15.0,
                    help="融合阈值：差异小于它的像素才参与平均，越大越容易出重影")
    ap.add_argument("--fullscreen", action="store_true")
    args = ap.parse_args()

    weights = pick_weights(args.weights)
    if not os.path.isfile(weights):
        print("找不到模型：%s" % weights)
        raise SystemExit(2)
    print("模型 %s | 检测 %d | 采集 %dx%d" % (weights, args.imgsz, args.cam_w, args.cam_h))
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
    root.title("DeskMate Fuse")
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

    hann = None
    hann_s = None
    st = {"op": 0.0, "dx": 0.0, "dy": 0.0, "br": 0.0, "last": time.time(),
          "n": 0, "t0": time.time(), "fps": 0.0, "seq": 0, "last_send": 0.0,
          "dets": [], "i": 0, "dual": g1 is not None,
          "shift": (0.0, 0.0), "hist": [], "resp": 0.0,
          "fuse_ms": 0.0, "fuse_pct": 0.0}

    def loop():
        nonlocal hann, hann_s
        f0 = g0.get()
        if f0 is None:
            root.after(20, loop)
            return
        f1 = g1.get() if g1 is not None else None

        now = time.time()
        dt = max(0.001, min(0.2, now - st["last"]))
        st["last"] = now
        st["i"] += 1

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

        # ---- 对齐 + 融合 ----
        img_small = f0
        if f1 is not None:
            tf = time.time()
            h, w = f0.shape[:2]
            if hann is None:
                hann = cv2.createHanningWindow((w, h), cv2.CV_32F)

            # 刚体固定，位移变化极慢，隔几十帧重算一次即可
            if st["i"] % ALIGN_EVERY == 1:
                # 在 320x180 上算：快 4 倍，且对局部运动不敏感
                aw, ah = 320, 180
                gl = cv2.cvtColor(cv2.resize(f0, (aw, ah), interpolation=cv2.INTER_AREA),
                                  cv2.COLOR_BGR2GRAY).astype(np.float32)
                gr = cv2.cvtColor(cv2.resize(f1, (aw, ah), interpolation=cv2.INTER_AREA),
                                  cv2.COLOR_BGR2GRAY).astype(np.float32)
                if hann_s is None:
                    hann_s = cv2.createHanningWindow((aw, ah), cv2.CV_32F)
                try:
                    (sx, sy), resp = cv2.phaseCorrelate(gl, gr, hann_s)
                    sx *= w / float(aw)
                    sy *= h / float(ah)
                    if resp > 0.04 and abs(sx) < w * 0.4 and abs(sy) < h * 0.4:
                        hist = st["hist"]
                        hist.append((sx, sy))
                        if len(hist) > ALIGN_SMOOTH:
                            hist.pop(0)
                        # 中位数：单次测量可能被局部运动带偏，中位数能压住
                        st["shift"] = (float(np.median([v[0] for v in hist])),
                                       float(np.median([v[1] for v in hist])))
                        st["resp"] = resp
                except Exception:
                    pass

            sx, sy = st["shift"]
            if abs(sx) >= 0.5 or abs(sy) >= 0.5:
                M = np.float32([[1, 0, -sx], [0, 1, -sy]])
                f1a = cv2.warpAffine(f1, M, (w, h), flags=cv2.INTER_LINEAR,
                                     borderMode=cv2.BORDER_REPLICATE)
            else:
                f1a = f1

            # 亮度归一化：两路自动曝光可能不同，直接平均会让画面发灰
            ml = float(f0.mean())
            mr = float(f1a.mean())
            if mr > 1.0 and abs(ml - mr) > 2.0:
                f1a = np.clip(f1a.astype(np.float32) * (ml / mr), 0, 255).astype(np.uint8)

            # ---- 差异感知融合 ----
            # 全局统一对齐量只能对齐某一个距离平面。背景（远）视差小、能对上；
            # 人体（近）视差大，必然错开几个像素。若整幅 0.5:0.5 平均，
            # 人体边缘就会糊成重影。
            # 做法：逐像素看两路差异，差异小的（背景）才融合，差异大的（人体）
            # 只用左路。这样既降噪又不会出现鬼影。
            diff = cv2.absdiff(f0, f1a)
            dg = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
            # 均值模糊代替高斯：同样平滑，快一倍
            dg = cv2.blur(dg, (15, 15))
            # 右路最多占 args.mix（默认 25%）。全局平均 50% 会让错位的边缘
            # 变成可见的鬼影，25% 时残留只有四分之一强度，肉眼基本看不出。
            w_fuse = np.clip(1.0 - dg.astype(np.float32) / float(args.thresh), 0.0, 1.0) * args.mix
            a3 = w_fuse[:, :, None].astype(np.float32)
            img_small = (f0.astype(np.float32) * (1.0 - a3)
                         + f1a.astype(np.float32) * a3).astype(np.uint8)
            st["fuse_pct"] = float(w_fuse.mean()) / max(1e-6, args.mix) * 100.0
            st["fuse_ms"] = (time.time() - tf) * 1000

        view = cv2.resize(img_small, (OUT_W, OUT_H - VIEW_Y - 10),
                          interpolation=cv2.INTER_NEAREST)
        canvas = np.zeros((OUT_H, OUT_W, 3), np.uint8)
        vh = view.shape[0]
        canvas[VIEW_Y:VIEW_Y + vh, :] = view

        sx_s = OUT_W / float(f0.shape[1])
        sy_s = vh / float(f0.shape[0])
        for d in dets:
            x1, y1, x2, y2 = [int(v) for v in d["box"]]
            a = (int(x1 * sx_s), int(y1 * sy_s) + VIEW_Y)
            b = (int(x2 * sx_s), int(y2 * sy_s) + VIEW_Y)
            cv2.rectangle(canvas, a, b, (0, 255, 0), 2)
            cv2.putText(canvas, "%.2f" % d.get("score", 0.0),
                        (a[0] + 2, max(VIEW_Y + 18, a[1] - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2, cv2.LINE_AA)

        eye = renderer.render(st["op"], st["dx"], st["dy"],
                              brow=BROW_OF.get(state, "normal"))
        eye_rgb = np.array(eye.convert("RGB").resize((EYE_W, EYE_H), Image.NEAREST))
        ex, ey = OUT_W - EYE_W - 24, OUT_H - EYE_H - 18
        canvas[ey:ey + EYE_H, ex:ex + EYE_W] = eye_rgb

        img = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
        d = ImageDraw.Draw(img)

        d.rectangle([0, 0, OUT_W, 48], fill=(0, 0, 0))
        sh = st["shift"]
        d.text((14, 9),
               "%s   人数 %d   %.0f FPS   %s   对齐 %.1f,%.1f px"
               % (CN_NAME.get(state, state), len(dets), st["fps"],
                  "双路融合" if st["dual"] else "单路", sh[0], sh[1]),
               font=f_big, fill=(0, 255, 0))

        d.text((20, OUT_H - 32),
               "差异感知融合：%.0f%% 像素参与平均（阈值 %.0f，置信度 %.2f）"
               % (st["fuse_pct"], args.thresh, st["resp"]),
               font=f_sm, fill=(120, 120, 120))

        st["n"] += 1
        if now - st["t0"] >= 1.0:
            st["fps"] = st["n"] / (now - st["t0"])
            st["n"], st["t0"] = 0, now
            sys.stdout.write("\r  %.1f FPS | %s | 人数 %d | 对齐 %.1f,%.1f | %s   "
                             % (st["fps"], CN_NAME.get(state, state), len(dets),
                                sh[0], sh[1], "融合" if st["dual"] else "单路"))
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

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""DeskMate 双目立体视觉。

和「并排显示两路画面」的区别：
    并排只是把两只眼睛拍到的照片摆在一起，人看到的仍是两张平面图。
    真正的双目是用两路的视差反推深度——这才是人眼在做的事：
    左右视网膜的像有水平位移，大脑用这个位移算出远近，得到单一的立体感知。

本程序输出的是**一张融合图**，不是两张：
    左目彩色为底，视差换算的深度以冷暖着色叠加其上，
    近处的物体偏暖偏亮，远处偏冷压暗，形成纵深感。

深度估计：
    Z = f * B / d
    f 焦距（像素）、B 基线（两镜头间距）、d 视差（像素）
    f 与 B 未做棋盘格标定，用经验值，故绝对距离有误差；
    但相对远近（谁比谁近）是可靠的，护眼提醒用的是相对判断。

性能取舍：
    视差在 320x180 上计算（12.9 ms），原图 1280x720 太大（65 ms）。
    每 3 帧算一次，中间帧复用上次结果——深度变化本来就慢，
    人眼察觉不到 100 ms 的更新间隔，但画面帧率能保住 20 FPS。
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
DISP_W, DISP_H = 320, 180          # 视差计算分辨率
OUT_W, OUT_H = 1280, 720           # 输出分辨率
EYE_W, EYE_H = 300, 150
SGBM_EVERY = 3                     # 每 N 帧算一次视差
SEND_INTERVAL = 0.18

BASELINE_MM = 60.0                 # 两镜头间距，未标定，经验值
FOCAL_PX = 533.0                   # 640 宽尺度下的等效焦距


def make_sgbm():
    bs = 9
    return cv2.StereoSGBM_create(
        minDisparity=0, numDisparities=64, blockSize=bs,
        P1=8 * 3 * bs * bs, P2=32 * 3 * bs * bs,
        disp12MaxDiff=1, uniquenessRatio=10,
        speckleWindowSize=100, speckleRange=32,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)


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
    ap.add_argument("--baseline", type=float, default=BASELINE_MM, help="基线 mm")
    ap.add_argument("--focal", type=float, default=FOCAL_PX, help="焦距 px（640 尺度）")
    ap.add_argument("--every", type=int, default=SGBM_EVERY, help="每 N 帧算一次视差")
    ap.add_argument("--depth-mix", type=float, default=0.42, help="深度着色占比")
    ap.add_argument("--fullscreen", action="store_true")
    args = ap.parse_args()

    weights = pick_weights(args.weights)
    if not os.path.isfile(weights):
        print("找不到模型：%s" % weights)
        raise SystemExit(2)
    print("模型 %s | 检测输入 %d | 视差 %dx%d" % (weights, args.imgsz, DISP_W, DISP_H))

    mctx = mp.get_context("fork")
    q_in = mctx.Queue(maxsize=2)
    q_out = mctx.Queue(maxsize=4)
    proc = mctx.Process(target=detect_worker, args=(weights, args.imgsz, q_in, q_out))
    proc.daemon = True
    proc.start()

    print("等待检测进程 ...")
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
            break

    print("打开左目 csi0 ...")
    cam0 = Camera(kind="csi0", width=CAM_W, height=CAM_H)
    print("打开右目 csi1 ...")
    cam1 = Camera(kind="csi1", width=CAM_W, height=CAM_H)

    sgbm = make_sgbm()
    sm = BehaviorStateMachine(t0=time.time())
    renderer = EyeRenderer()
    led = LedClient()
    if not led.available:
        print("注意：ledpwm 未运行")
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
    f_sm = load_font(16)

    st = {"op": 0.0, "dx": 0.0, "dy": 0.0, "br": 0.0, "last": time.time(),
          "n": 0, "t0": time.time(), "fps": 0.0, "seq": 0, "last_send": 0.0,
          "dets": [], "i": 0,
          "fused": None, "heat": None, "dist_mm": 0.0, "valid": 0.0,
          "sgbm_ms": 0.0}

    def loop():
        f0 = cam0.read()
        if f0 is None:
            root.after(10, loop)
            return
        f1 = cam1.read()
        if f1 is None:
            f1 = f0

        now = time.time()
        dt = max(0.001, min(0.2, now - st["last"]))
        st["last"] = now
        st["i"] += 1

        # 检测发帧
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

        # 状态机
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

        base = cv2.resize(f0, (OUT_W, OUT_H), interpolation=cv2.INTER_NEAREST)

        # 视差：每 N 帧算一次，其余帧复用
        if st["i"] % max(1, args.every) == 1 or st["fused"] is None:
            t1 = time.time()
            lg = cv2.cvtColor(cv2.resize(f0, (DISP_W, DISP_H), interpolation=cv2.INTER_AREA),
                              cv2.COLOR_BGR2GRAY)
            rg = cv2.cvtColor(cv2.resize(f1, (DISP_W, DISP_H), interpolation=cv2.INTER_AREA),
                              cv2.COLOR_BGR2GRAY)
            lg = cv2.GaussianBlur(lg, (5, 5), 0)
            rg = cv2.GaussianBlur(rg, (5, 5), 0)
            disp = sgbm.compute(lg, rg).astype(np.float32) / 16.0

            valid = disp[disp > 0]
            st["valid"] = len(valid) / float(disp.size)
            if len(valid) > 200:
                d_med = float(np.median(valid))            # 320 尺度下的视差
                # 换算到 640 尺度（焦距按 640 宽标定）
                d640 = d_med * 640.0 / DISP_W
                if d640 > 0.5:
                    st["dist_mm"] = args.focal * args.baseline / d640
            st["sgbm_ms"] = (time.time() - t1) * 1000

            # 深度归一化：视差越大越近
            dn = np.clip(disp / max(1.0, float(disp.max())), 0.0, 1.0)
            dn = cv2.GaussianBlur(dn, (9, 9), 0)
            heat = cv2.applyColorMap((dn * 255).astype(np.uint8), cv2.COLORMAP_JET)
            heat = cv2.resize(heat, (OUT_W, OUT_H), interpolation=cv2.INTER_LINEAR)
            alpha = (0.10 + args.depth_mix * cv2.resize(dn, (OUT_W, OUT_H),
                                                        interpolation=cv2.INTER_LINEAR))
            a3 = np.repeat(alpha[:, :, None], 3, axis=2)
            st["fused"] = (base.astype(np.float32) * (1.0 - a3) + heat.astype(np.float32) * a3)
            st["heat"] = heat

        canvas = st["fused"].astype(np.uint8) if st["fused"] is not None else base

        for d in dets:
            x1, y1, x2, y2 = [int(v) for v in d["box"]]
            k = OUT_W / float(f0.shape[1])
            a = (int(x1 * k), int(y1 * k))
            b = (int(x2 * k), int(y2 * k))
            cv2.rectangle(canvas, a, b, (0, 255, 0), 2)
            cv2.putText(canvas, "%.2f" % d.get("score", 0.0), (a[0] + 2, max(18, a[1] - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2, cv2.LINE_AA)

        eye = renderer.render(st["op"], st["dx"], st["dy"],
                              brow=BROW_OF.get(state, "normal"))
        eye_rgb = np.array(eye.convert("RGB").resize((EYE_W, EYE_H), Image.NEAREST))
        ex, ey = OUT_W - EYE_W - 24, OUT_H - EYE_H - 70
        canvas[ey:ey + EYE_H, ex:ex + EYE_W] = eye_rgb

        img = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
        d = ImageDraw.Draw(img)

        d.rectangle([0, 0, OUT_W, 46], fill=(0, 0, 0))
        d.text((14, 8),
               "%s   人数 %d   %.0f FPS   灯光 %d%%"
               % (CN_NAME.get(state, state), len(dets), st["fps"], int(st["br"] * 100)),
               font=f_big, fill=(0, 255, 0))

        dist = st["dist_mm"] / 10.0
        d.rectangle([14, 58, 330, 118], fill=(0, 0, 0))
        d.text((22, 63), "双目测距  %.0f cm" % dist, font=f_big, fill=(120, 220, 255))
        d.text((22, 92), "视差有效 %.0f%%   计算 %.0f ms"
               % (st["valid"] * 100, st["sgbm_ms"]), font=f_sm, fill=(150, 150, 150))

        d.text((20, OUT_H - 34), "左目 + 深度融合（近暖远冷）",
               font=f_sm, fill=(110, 110, 110))

        st["n"] += 1
        if now - st["t0"] >= 1.0:
            st["fps"] = st["n"] / (now - st["t0"])
            st["n"], st["t0"] = 0, now
            sys.stdout.write("\r  %.1f FPS | %s | 人数 %d | 距离 %.0f cm | 有效 %.0f%%   "
                             % (st["fps"], CN_NAME.get(state, state), len(dets),
                                st["dist_mm"] / 10.0, st["valid"] * 100))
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
                c.release()
            except Exception:
                pass
        if led is not None:
            led.stop()
        print("\n已退出")


if __name__ == "__main__":
    main()

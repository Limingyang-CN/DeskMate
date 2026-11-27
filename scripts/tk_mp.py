#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""DeskMate 本地显示（多进程解耦版）。

为什么要用进程而不是线程：
    Python 的 GIL 让同一进程内的两个线程不能真正并行。检测线程在做 letterbox、
    NMS、坐标还原这些 CPU 操作时持有 GIL，显示线程抢不到 CPU，画面就卡在检测
    的频率上（实测约 5 FPS）。改成独立进程后两边各有自己的 GIL，互不影响。

结构：
    主进程   读帧（30 FPS）+ 绘制 + 显示 + 状态机
    检测进程 YOLO 推理，只回传框，不回传图像

帧不跨进程复制图像以外的数据：主进程每 0.18 s 发一帧（copy 后入队），
检测进程回传的是几个框的坐标，几 KB，序列化开销可忽略。

用法：
    DISPLAY=:0 python3 ~/deskmate/scripts/tk_mp.py
    DISPLAY=:0 python3 ~/deskmate/scripts/tk_mp.py --weights ~/deskmate/models/yolov5n.pt --imgsz 320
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
from state import BehaviorStateMachine              # noqa: E402

CAM_W, CAM_H = 1280, 720        # 采集分辨率，与输出一致 => 主进程零缩放
OUT_W, OUT_H = 1280, 720        # 输出分辨率
EYE_W, EYE_H = 208, 104         # 眼睛小窗
SEND_INTERVAL = 0.18            # 发帧间隔，秒（约 5.5 次/秒）


# ----------------------------------------------------------------- 检测进程
def detect_worker(weights, imgsz, q_in, q_out):
    """子进程：加载模型，循环取帧检测，只回传框。

    注意这里才 import vision —— 主进程不碰 torch，避免 CUDA 上下文被继承。
    """
    try:
        sys.path.insert(0, SRC)
        from vision import PersonDetector
        det = PersonDetector(weights=weights, imgsz=imgsz)
        q_out.put((-1, [{"box": (0, 0, 0, 0), "score": -1.0, "h_rel": 0.0}]))
    except Exception as exc:
        q_out.put((-2, "加载失败: %s" % exc))
        return

    while True:
        try:
            item = q_in.get(timeout=3.0)
        except Exception:
            continue                      # 队列空，继续等
        if item is None:
            break
        seq, frame = item
        try:
            ds = det.detect(frame)
        except Exception:
            ds = []
        # 清掉积压的旧结果，只保留最新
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
    """优先用显式指定；否则 models/yolov5n.pt 存在就用它；最后退到 yolov5s.pt。"""
    if explicit:
        return explicit
    home = os.path.expanduser("~")
    for name in ("yolov5n.pt", "yolov5s.pt"):
        p = os.path.join(home, "deskmate", "models", name)
        if os.path.isfile(p):
            return p
        p2 = os.path.join(home, "yolov5", name)
        if os.path.isfile(p2):
            return p2
    return os.path.join(home, "yolov5", "yolov5s.pt")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=None, help="模型路径，默认自动挑 yolov5n > yolov5s")
    ap.add_argument("--imgsz", type=int, default=256, help="检测输入尺寸，越小越快")
    ap.add_argument("--send", type=float, default=SEND_INTERVAL, help="检测发帧间隔（秒）")
    ap.add_argument("--fullscreen", action="store_true", help="全屏（默认 1280x720 窗口，帧率更高）")
    ap.add_argument("--quiet", action="store_true", help="不打印终端统计")
    args = ap.parse_args()

    weights = pick_weights(args.weights)
    if not os.path.isfile(weights):
        print("找不到模型：%s" % weights)
        raise SystemExit(2)

    print("模型   %s" % weights)
    print("输入   %d x %d" % (args.imgsz, args.imgsz))
    print("采集   %dx%d   输出 %dx%d  （同尺寸，不缩放）" % (CAM_W, CAM_H, OUT_W, OUT_H))

    # 先起检测进程，再创建 tkinter：fork 时主进程还没有 X 连接，最干净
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
                print("检测进程已退出，检查模型文件")
                raise SystemExit(3)
            continue
        if seq == -2:
            print("检测进程报错：%s" % payload)
            raise SystemExit(4)
        if seq == -1:
            print("检测进程就绪（%.1f s）" % (time.time() - t0))
            break

    print("打开摄像头 ...")
    cam = Camera(kind="csi0", width=CAM_W, height=CAM_H)
    for _ in range(40):
        probe = cam.read()
        if probe is not None:
            break
        time.sleep(0.2)
    if probe is not None:
        print("      实际采集 %dx%d" % (probe.shape[1], probe.shape[0]))

    sm = BehaviorStateMachine(t0=time.time())
    renderer = EyeRenderer()
    led = LedClient()
    if not led.available:
        print("      注意：ledpwm 未运行，灯不会亮")
        led = None

    root = tk.Tk()
    root.title("DeskMate")
    root.configure(bg="black")
    if args.fullscreen:
        root.attributes("-fullscreen", True)
    else:
        root.geometry("%dx%d" % (OUT_W, OUT_H))
    root.bind("<Escape>", lambda e: root.destroy())

    SW, SH = root.winfo_screenwidth(), root.winfo_screenheight()
    print("      屏幕 %dx%d" % (SW, SH))

    label = tk.Label(root, bg="black", bd=0, highlightthickness=0)
    label.pack(expand=True, fill="both")

    f_big = load_font(24)

    st = {"op": 0.0, "dx": 0.0, "dy": 0.0, "br": 0.0, "last": time.time(),
          "n": 0, "t0": time.time(), "fps": 0.0,
          "seq": 0, "last_send": 0.0,
          "dets": [], "det_ms": 0.0, "det_seq": -1}

    def loop():
        f = cam.read()                    # 阻塞到下一帧，天然形成 30 FPS 节拍
        if f is None:
            root.after(10, loop)
            return

        now = time.time()
        dt = max(0.001, min(0.2, now - st["last"]))
        st["last"] = now

        if f.shape[1] != OUT_W or f.shape[0] != OUT_H:
            f = cv2.resize(f, (OUT_W, OUT_H), interpolation=cv2.INTER_NEAREST)

        # ---- 发帧给检测进程（队列满就跳过，绝不阻塞）----
        st["seq"] += 1
        if now - st["last_send"] >= args.send and not q_in.full():
            try:
                q_in.put_nowait((st["seq"], f.copy()))
                st["last_send"] = now
            except Exception:
                pass

        # ---- 取最新检测结果（非阻塞）----
        while True:
            try:
                sq, ds = q_out.get_nowait()
            except Exception:
                break
            if isinstance(ds, list) and sq >= 0:
                st["dets"] = ds
                st["det_seq"] = sq

        dets = st["dets"]

        # ---- 状态机 ----
        h_rel = tdx = tdy = 0.0
        if dets:
            b = max(dets, key=lambda p: p["box"][3] - p["box"][1])
            x1, y1, x2, y2 = b["box"]
            h_rel = (y2 - y1) / float(OUT_H)
            tdx = ((x1 + x2) / 2.0 / OUT_W - 0.5) * 2.0
            tdy = ((y1 + y2) / 2.0 / OUT_H - 0.5) * 2.0

        state, to, tx, ty, tb = sm.update(len(dets) > 0, h_rel, tdx, tdy, dt, now)

        st["op"] = ease(st["op"], to, dt, 0.20)
        st["dx"] = ease(st["dx"], tx, dt, 0.12)
        st["dy"] = ease(st["dy"], ty, dt, 0.12)
        st["br"] = ease(st["br"], tb, dt, 0.30)
        if led is not None:
            led.set(st["br"])

        # ---- 画框（cv2，在原数组上直接改）----
        for d in dets:
            x1, y1, x2, y2 = [int(v) for v in d["box"]]
            cv2.rectangle(f, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(f, "%.2f" % d.get("score", 0.0), (x1 + 2, max(16, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2, cv2.LINE_AA)

        # ---- 转 PIL 只为了中文状态栏和眼睛 ----
        # 必须用 cv2.cvtColor，不能写 f[:, :, ::-1]。
        # 负步长切片得到非连续内存，PIL 会逐像素拷贝，1280x720 从 3.9 ms 涨到 72.7 ms。
        img = Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
        d = ImageDraw.Draw(img)

        eye = renderer.render(st["op"], st["dx"], st["dy"],
                              brow=BROW_OF.get(state, "normal"))
        img.paste(eye.convert("RGB").resize((EYE_W, EYE_H), Image.NEAREST),
                  (OUT_W - EYE_W - 20, OUT_H - EYE_H - 20))

        d.rectangle([0, 0, OUT_W, 44], fill=(0, 0, 0))
        d.text((14, 6),
               "%s   人数 %d   显示 %.0f FPS   检测 %.1f 次/秒   灯光 %d%%"
               % (state, len(dets), st["fps"], 1.0 / max(0.001, args.send),
                  int(st["br"] * 100)),
               font=f_big, fill=(0, 255, 0))

        st["n"] += 1
        if now - st["t0"] >= 1.0:
            st["fps"] = st["n"] / (now - st["t0"])
            st["n"], st["t0"] = 0, now
            if not args.quiet:
                sys.stdout.write("\r  显示 %5.1f FPS | 人数 %d | 检测 %.1f 次/秒 | 灯光 %3d%%   "
                                 % (st["fps"], len(dets), 1.0 / max(0.001, args.send),
                                    int(st["br"] * 100)))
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
        try:
            cam.release()
        except Exception:
            pass
        if led is not None:
            led.stop()
        print("已退出")


if __name__ == "__main__":
    main()

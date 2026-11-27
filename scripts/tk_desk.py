#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""DeskMate 工作台（本地 HDMI 显示）。

布局（1600x900，在 1920x1080 屏上居中）：
    ┌──────────────────────────────┬──────────┐
    │                              │ 设备状态  │
    │      摄像头实时画面           │  ○ 摄像头 │
    │      1152 x 648              │  ○ OLED  │
    │                              │  ○ 灯带  │
    │                              │  ○ 推理  │
    ├──────────────────────────────┤  ○ 系统  │
    │ 状态栏 + 灯光条               │          │
    └──────────────────────────────┴──────────┘

外设状态是真的读出来的，不是写死的：
    OLED   —— i2cdetect 查 0x3C（慢，放异步线程，每 3 s 一次）
    灯带   —— 读 /dev/shm/led_duty 的实时值 + systemctl 查 ledpwm
    摄像头 —— 实际分辨率与取帧帧率
    系统   —— /proc/meminfo 与 thermal_zone

性能要点（都是踩过坑换来的）：
    1. cv2.cvtColor 做 BGR->RGB，禁止写 f[:, :, ::-1]（负步长切片慢 18 倍）
    2. 检测放独立进程，绕开 GIL
    3. 右侧面板缓存成 numpy，每 0.5 s 重绘一次，不每帧画文字
"""
import argparse
import math
import os
import socket
import subprocess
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

from buzzer import Buzzer                           # noqa: E402
from camera import Camera                           # noqa: E402
from eye import BROW_OF                             # noqa: E402
from eye_single import SingleEyeRenderer            # noqa: E402
from led_client import LedClient                    # noqa: E402
from oled_pair import OledPair                      # noqa: E402
from state import CN_NAME, BehaviorStateMachine     # noqa: E402
import status_bus                                   # noqa: E402

FRAME_W, FRAME_H = 1152, 648       # 画面区
PANEL_W = 448                      # 右侧面板
OUT_W = FRAME_W + PANEL_W          # 1600
OUT_H = 900
INFO_Y = FRAME_H
INFO_H = OUT_H - FRAME_H           # 252
EYE_W, EYE_H = 128, 64             # OLED 卡片里的眼睛（与屏 1:1）
SEND_INTERVAL = 0.12
STALE = 0.6

# 右侧卡片纵向位置（改这里就能重排，眼睛贴图靠它对齐）
CARD_Y0 = 78
CARD_GAP = 10
CARD_H_S = 96      # 摄像头 / 灯带 / 蜂鸣器 / 推理 / 系统
CARD_H_OLED = 124  # OLED 两张（含眼睛缩略图）

CY_CAM = CARD_Y0
CY_OL1 = CY_CAM + CARD_H_S + CARD_GAP
CY_OL2 = CY_OL1 + CARD_H_OLED + CARD_GAP
CY_LED = CY_OL2 + CARD_H_OLED + CARD_GAP
CY_BUZ = CY_LED + CARD_H_S + CARD_GAP
CY_VIS = CY_BUZ + CARD_H_S + CARD_GAP
CY_SYS = CY_VIS + CARD_H_S + CARD_GAP

BG = (10, 10, 10)
CARD = (24, 24, 26)
LINE = (48, 48, 52)
TXT = (228, 228, 232)
DIM = (130, 130, 136)
OK = (0, 220, 130)
WARN = (255, 170, 60)
BAD = (240, 80, 80)
ACC = (90, 190, 255)


class NullCamera(object):
    """摄像头不可用时的占位画面。

    早期版本摄像头一失败就 SystemExit，结果排线一松整个工作台都起不来，
    连"两块 OLED 在不在"都看不到。现在改成出画面占位，别的问题照样能查。
    """

    def __init__(self, w, h, msg=""):
        self.w, self.h, self.msg = w, h, msg

    def read(self):
        time.sleep(1.0 / 12.0)
        f = np.zeros((self.h, self.w, 3), np.uint8)
        f[:] = (22, 22, 24)
        cv2.putText(f, "CAMERA NOT DETECTED", (56, self.h // 2 - 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (90, 90, 240), 3, cv2.LINE_AA)
        cv2.putText(f, "check CSI ribbon cable (CAM0)", (56, self.h // 2 + 46),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (150, 150, 150), 2, cv2.LINE_AA)
        return f

    def release(self):
        pass


class Grabber(threading.Thread):
    def __init__(self, cam):
        threading.Thread.__init__(self)
        self.daemon = True
        self.cam = cam
        self.frame = None
        self.t = 0.0
        self.n = 0
        self.t0 = time.time()
        self.fps = 0.0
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
            self.n += 1
            el = self.t - self.t0
            if el >= 1.0:
                self.fps = self.n / el
                self.n, self.t0 = 0, self.t

    def get(self, max_age=STALE):
        f = self.frame
        if f is None or time.time() - self.t > max_age:
            return None
        return f


class Monitor(threading.Thread):
    """外设与系统状态。i2cdetect 要几百毫秒，不能放主循环里。"""

    def __init__(self):
        threading.Thread.__init__(self)
        self.daemon = True
        self.oled = None          # True/False/None(未知)
        self.ledpwm = None
        self.led_duty = 0.0
        self.mem_total = 0.0
        self.mem_avail = 0.0
        self.temp = 0.0
        self.alive = True
        self.lock = threading.Lock()

    def _sh(self, args, timeout=6):
        try:
            p = subprocess.Popen(args, stdout=subprocess.PIPE,
                                 stderr=subprocess.DEVNULL)
            out, _ = p.communicate(timeout=timeout)
            return p.returncode, out.decode("utf-8", "ignore")
        except Exception:
            return -1, ""

    def run(self):
        while self.alive:
            # OLED 是否在线不再靠 i2cdetect 探测：OledPair 自己就在写屏，
            # 写成功就是在线。i2cdetect 每 3 s 抢一次总线，反而会让写屏报错。
            rc2, out2 = self._sh(["systemctl", "is-active", "ledpwm"])
            ledpwm = (out2.strip() == "active")

            with self.lock:
                self.ledpwm = ledpwm
            time.sleep(5.0)

    def poll_fast(self):
        """每帧调用：内存、温度、灯带亮度（都是读文件，很快）。"""
        try:
            mt = ma = 0.0
            with open("/proc/meminfo") as fp:
                for ln in fp:
                    if ln.startswith("MemTotal:"):
                        mt = float(ln.split()[1]) / 1048576.0
                    elif ln.startswith("MemAvailable:"):
                        ma = float(ln.split()[1]) / 1048576.0
                    if mt and ma:
                        break
            with self.lock:
                self.mem_total, self.mem_avail = mt, ma
        except Exception:
            pass
        try:
            with open("/sys/devices/virtual/thermal/thermal_zone1/temp") as fp:
                with self.lock:
                    self.temp = float(fp.read().strip()) / 1000.0
        except Exception:
            pass
        try:
            with open("/dev/shm/led_duty") as fp:
                s = fp.read().strip()
            if s:
                with self.lock:
                    self.led_duty = max(0.0, min(1.0, float(s)))
        except Exception:
            pass


def detect_worker(weights, imgsz, q_in, q_out, engine=None):
    try:
        sys.path.insert(0, SRC)
        if engine and engine.endswith(".engine"):
            # 纯 TensorRT：不导入 torch，峰值内存约 1 GB（PyTorch 要 2.7 GB）
            from trt_runner import PersonDetectorTRT
            det = PersonDetectorTRT(engine, imgsz=imgsz)
        else:
            from vision import PersonDetector
            det = PersonDetector(weights=weights, imgsz=imgsz, engine=engine)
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


def local_ip():
    """取默认路由的源地址。不能用 hostname -I 的第一个：docker0 的
    172.17.0.1 会排在前面，手机根本连不上。"""
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


def qr_image(url, box=4, border=2):
    """把网址编成二维码图片。手机上扫一次就不用再输 IP 了。"""
    try:
        import qrcode
    except ImportError:
        return None
    try:
        q = qrcode.QRCode(border=border, box_size=box)
        q.add_data(url)
        q.make(fit=True)
        return q.make_image(fill_color="black", back_color="white").convert("RGB")
    except Exception:
        return None


def load_font(size, bold=False):
    cands = ["/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
             "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"]
    for p in cands:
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
    ap.add_argument("--cam-w", type=int, default=1280)
    ap.add_argument("--cam-h", type=int, default=720)
    ap.add_argument("--no-fullscreen", action="store_true")
    ap.add_argument("--engine", default="auto",
                    help="TensorRT 引擎路径；auto=有匹配尺寸的就用，none=强制 PyTorch")
    args = ap.parse_args()

    weights = pick_weights(args.weights)
    if not os.path.isfile(weights):
        print("找不到模型：%s" % weights)
        raise SystemExit(2)
    print("模型 %s | 检测 %d | 采集 %dx%d"
          % (weights, args.imgsz, args.cam_w, args.cam_h))
    sys.stdout.flush()

    mon = Monitor()
    mon.start()

    mctx = mp.get_context("fork")
    q_in = mctx.Queue(maxsize=2)
    q_out = mctx.Queue(maxsize=4)
    # 引擎尺寸必须和 --imgsz 一致，否则输入尺寸对不上
    engine = None
    if args.engine != "none":
        cand = args.engine
        if cand == "auto":
            mdir = os.path.join(os.path.dirname(SRC), "models")
            for fn in ("yolov5s_%d_fp16.engine" % args.imgsz,
                       "yolov5s_trt_%d_fp16.pth" % args.imgsz):
                if os.path.exists(os.path.join(mdir, fn)):
                    cand = os.path.join(mdir, fn)
                    break
        if os.path.exists(cand):
            engine = cand
            print("推理后端：%s %s"
                  % ("TensorRT" if cand.endswith(".engine") else "torch2trt",
                     os.path.basename(cand)))
        else:
            print("推理后端：PyTorch（没找到 %d 尺寸的引擎）" % args.imgsz)

    proc = mctx.Process(target=detect_worker,
                        args=(weights, args.imgsz, q_in, q_out, engine))
    proc.daemon = True
    proc.start()

    print("等待检测进程加载模型 ...")
    sys.stdout.flush()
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
            print("就绪（%.1f s）" % (time.time() - t0))
            sys.stdout.flush()
            break

    print("打开摄像头 ...")
    sys.stdout.flush()
    try:
        cam = Camera(kind="csi0", width=args.cam_w, height=args.cam_h)
    except Exception as e:
        # 摄像头坏了/排线松了也要能起界面：外设状态照样能看，
        # 否则一个排线问题就把整个工作台挡死，没法排查别的。
        print("摄像头打不开：%s" % str(e).splitlines()[0])
        print("界面会以无画面模式启动，请检查 CSI 排线。")
        cam = NullCamera(args.cam_w, args.cam_h, str(e).splitlines()[0])
    gb = Grabber(cam)
    gb.start()
    for _ in range(100):
        if gb.get(5.0) is not None:
            break
        time.sleep(0.1)

    sm = BehaviorStateMachine(t0=time.time())
    # 一只眼睛一块屏：左眼进 I2C-1，右眼进 I2C-0
    eye_l = SingleEyeRenderer("L")
    eye_r = SingleEyeRenderer("R")
    pair = OledPair()
    buz = Buzzer()

    # 家长端二维码：显示在工作台底部，手机扫一下就能打开
    parent_url = "http://%s:8080" % local_ip()
    qr_img = qr_image(parent_url)
    print("家长端：%s" % parent_url)
    if qr_img is None:
        print("  （二维码库不可用，界面里不显示二维码）")

    # 灯带输出。之前漏了这一步，界面在显示亮度但硬件一直没收到值。
    led = LedClient()
    if led.available:
        print("灯带已连接（经 ledpwm 守护进程）")
    else:
        print("警告：ledpwm 未运行，灯不会亮")
    sys.stdout.flush()

    root = tk.Tk()
    root.title("DeskMate")
    root.configure(bg="black")
    root.resizable(False, False)
    if args.no_fullscreen:
        sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
        root.geometry("%dx%d+%d+%d" % (OUT_W, OUT_H,
                                       max(0, (sw - OUT_W) // 2),
                                       max(0, (sh - OUT_H) // 2)))
    else:
        root.attributes("-fullscreen", True)
    root.bind("<Escape>", lambda e: root.destroy())

    label = tk.Label(root, bg="black", bd=0, highlightthickness=0)
    label.pack(expand=True, fill="both")

    f_title = load_font(26)
    f_big = load_font(40)
    f_mid = load_font(22)
    f_sm = load_font(18)
    f_xs = load_font(15)

    # 预分配画布：每帧新建 1600x900x3 要 4.3 MB 并清零，纯属浪费
    canvas = np.zeros((OUT_H, OUT_W, 3), np.uint8)
    info_cache = {"img": None, "t": 0.0}

    st = {"op": 0.0, "dx": 0.0, "dy": 0.0, "br": 0.0, "last": time.time(),
          "n": 0, "t0": time.time(), "fps": 0.0, "seq": 0, "last_send": 0.0,
          "dets": [], "panel": None, "panel_t": 0.0, "t_start": time.time(),
          "last_state": None, "mig": [], "led_sent": -1.0,
          "area_hist": [], "area_raw": 0.0,
          "sess_start": None, "present_sec": 0.0, "away_cnt": 0,
          "care_cnt": 0, "status_t": 0.0, "t_seen": None}

    def draw_panel(now):
        """右侧设备面板。每次重绘成本约 8 ms，故 0.5 s 一次并缓存。"""
        img = Image.new("RGB", (PANEL_W, OUT_H), BG)
        d = ImageDraw.Draw(img)
        with mon.lock:
            ledpwm = mon.ledpwm
            duty = mon.led_duty
            mtot, mav = mon.mem_total, mon.mem_avail
            temp = mon.temp
        oleds = pair.status()
        buzz_on = buz.warning

        d.text((24, 22), "设备状态", font=f_title, fill=TXT)
        d.line([(24, 62), (PANEL_W - 24, 62)], fill=LINE, width=1)

        y = [CARD_Y0]
        thumbs = []

        def card(h, dot_color, title, lines, thumb=False):
            top = y[0]
            d.rounded_rectangle([(16, top), (PANEL_W - 16, top + h)], radius=12,
                                fill=CARD, outline=LINE, width=1)
            d.ellipse([(32, top + 20), (44, top + 32)], fill=dot_color)
            d.text((58, top + 14), title, font=f_mid, fill=TXT)
            if thumb:
                d.rounded_rectangle([(30, top + 44),
                                     (30 + EYE_W + 4, top + 44 + EYE_H + 4)],
                                    radius=4, outline=LINE, width=1)
                thumbs.append((32, top + 46))
                tx, ty = 32 + EYE_W + 20, top + 52
            else:
                tx, ty = 32, top + 50
            for txt, col, fnt in lines:
                d.text((tx, ty), txt, font=fnt, fill=col)
                ty += 26
            y[0] = top + h + CARD_GAP
            return top

        # 摄像头
        card(CARD_H_S, OK if gb.fps > 1 else WARN, "摄像头",
             [("CSI · %d×%d" % (args.cam_w, args.cam_h), TXT, f_sm),
              ("取帧 %.1f FPS" % gb.fps, DIM, f_sm)])

        # 两块 OLED：每块一个眼睛，旁边给出总线、刷新率、单帧耗时
        names = ("OLED ① 左眼", "OLED ② 右眼")
        for i, (nm, ok, ms, err, hz) in enumerate(oleds[:2]):
            if ok:
                lines = [(nm + " · 0x3C", TXT, f_sm),
                         ("刷新 %.1f Hz · %.0f ms" % (hz, ms), DIM, f_sm),
                         ("分屏眼睛" if i < 2 else "", DIM, f_xs)]
            else:
                lines = [(nm + " · 离线", BAD, f_sm),
                         (("错误: " + err) if err else "未初始化", DIM, f_xs)]
            card(CARD_H_OLED, OK if ok else BAD, names[i], lines, thumb=True)

        # 灯带
        led_lines = [("ledpwm %s" % ("运行中" if ledpwm else "未运行"),
                      TXT if ledpwm else WARN, f_sm),
                     ("命令 %d%%  →  硬件 %.1f%%"
                      % (int(st["br"] * 100), duty ** (1.0 / 2.2) * 100.0), DIM, f_sm)]
        card(CARD_H_S, OK if ledpwm else WARN, "照明灯带", led_lines)

        # 蜂鸣器
        if not buz.ok:
            buz_lines = [("GPIO194 · Pin15 · 5V", BAD, f_sm),
                         ("未连接", DIM, f_sm)]
        elif buzz_on:
            buz_lines = [("GPIO194 · Pin15 · 5V", TXT, f_sm),
                         ("滴—滴—滴  报警中 · 周期 %.2fs" % buz.period, WARN, f_sm)]
        else:
            buz_lines = [("GPIO194 · Pin15 · 5V", TXT, f_sm),
                         ("待机（担心时提醒）", DIM, f_sm)]
        card(CARD_H_S, WARN if buzz_on else (OK if buz.ok else BAD),
             "蜂鸣器", buz_lines)

        # 推理
        card(CARD_H_S, OK if st["fps"] > 3 else WARN, "视觉推理",
             [("检测输入 %d · %d 人" % (args.imgsz, len(st["dets"])), TXT, f_sm),
              ("画面 %.1f FPS" % st["fps"], DIM, f_sm)])

        # 系统
        up = int(now - st["t_start"])
        card(CARD_H_S, OK if mav > 0.5 else WARN, "系统",
             [("内存 %.1f / %.1f G" % (mtot - mav, mtot), TXT, f_sm),
              ("温度 %.0f ℃ · 运行 %02d:%02d:%02d"
               % (temp, up // 3600, up // 60 % 60, up % 60), DIM, f_sm)])

        return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR), thumbs

    def loop():
        f0 = gb.get()
        if f0 is None:
            root.after(20, loop)
            return

        now = time.time()
        dt = max(0.001, min(0.2, now - st["last"]))
        st["last"] = now
        mon.poll_fast()

        # 检测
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

        # 状态机
        h_rel = area_rel = tdx = tdy = 0.0
        if dets:
            b = max(dets, key=lambda p: p["box"][3] - p["box"][1])
            x1, y1, x2, y2 = b["box"]
            fh, fw = f0.shape[:2]
            h_rel = (y2 - y1) / float(fh)
            # 面积占比：凑近时宽高同增，低头时只有高度略降而宽度不变，
            # 所以它比单看高度更能把「凑近」和「低头」区分开
            area_rel = ((x2 - x1) * (y2 - y1)) / float(fw * fh)
            tdx = ((x1 + x2) / 2.0 / fw - 0.5) * 2.0
            tdy = ((y1 + y2) / 2.0 / fh - 0.5) * 2.0

        # 框面积抖动很大：同一个人坐着不动，逐帧能在 0.48~0.85 之间跳，
        # 因为近距离下 bbox 差几个像素，面积就差很多。直接用会跨阈值来回切状态。
        # 取最近 9 帧（约 0.7 s）的中位数，既压掉尖峰又不引入明显延迟。
        st["area_raw"] = area_rel
        if dets:
            st["area_hist"].append(area_rel)
            if len(st["area_hist"]) > 9:
                st["area_hist"].pop(0)
            area_smooth = float(np.median(st["area_hist"]))
        else:
            st["area_hist"] = []
            area_smooth = 0.0

        state, to, tx, ty, tb = sm.update(len(dets) > 0, h_rel, tdx, tdy, dt, now,
                                          area_rel=area_smooth)
        st["op"] = ease(st["op"], to, dt, 0.20)
        st["dx"] = ease(st["dx"], tdx, dt, 0.12)
        st["dy"] = ease(st["dy"], tdy, dt, 0.12)
        # 灯光不再渐变：60 ms 内到位，视觉上就是直接亮/直接灭
        st["br"] = ease(st["br"], tb, dt, 0.06)
        if led is not None and abs(st["br"] - st["led_sent"]) > 0.005:
            led.set(st["br"])
            st["led_sent"] = st["br"]

        if state != st["last_state"]:
            if st["last_state"] is not None:
                st["mig"].append((now, CN_NAME.get(st["last_state"]),
                                  CN_NAME.get(state)))
                st["mig"] = st["mig"][-3:]
            if state == "CARE":
                st["care_cnt"] += 1
            st["last_state"] = state

        # 家长端统计：在座时长、离开次数、首次出现时间
        if dets:
            st["present_sec"] += dt
            if st["sess_start"] is None:
                st["sess_start"] = now
            if st["t_seen"] is None:
                st["t_seen"] = now
        elif st["sess_start"] is not None:
            st["sess_start"] = None
            st["away_cnt"] += 1

        # 每秒写一次状态快照，给 parent_hub 发布（写 /dev/shm，不落盘）
        if now - st["status_t"] >= 1.0:
            st["status_t"] = now
            status_bus.write({
                "online": True,
                "state": state,
                "state_cn": CN_NAME.get(state, state),
                "persons": len(dets),
                "area": round(area_smooth, 3),
                "care_limit": sm.cfg["care_area"],
                "fps": round(st["fps"], 1),
                "led": int(st["br"] * 100),
                "buzzer": bool(buz.warning),
                "sess_sec": int(now - st["sess_start"]) if st["sess_start"] else 0,
                "present_sec": int(st["present_sec"]),
                "away_cnt": st["away_cnt"],
                "care_cnt": st["care_cnt"],
                "seen_ago": int(now - st["t_seen"]) if st["t_seen"] else -1,
                "uptime": int(now - st["t_start"]),
            })

        # 画面
        frame = cv2.resize(f0, (FRAME_W, FRAME_H), interpolation=cv2.INTER_NEAREST)
        kx = FRAME_W / float(f0.shape[1])
        ky = FRAME_H / float(f0.shape[0])
        for d0 in dets:
            x1, y1, x2, y2 = [int(v) for v in d0["box"]]
            a = (int(x1 * kx), int(y1 * ky))
            b = (int(x2 * kx), int(y2 * ky))
            cv2.rectangle(frame, a, b, (0, 255, 120), 2)
            cv2.putText(frame, "%.2f" % d0.get("score", 0.0),
                        (a[0] + 2, max(20, a[1] - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 120), 2, cv2.LINE_AA)

        # 面板缓存 0.5 s
        if st["panel"] is None or now - st["panel_t"] > 0.5:
            st["panel"], st["eye_pos"] = draw_panel(now)
            st["panel_t"] = now

        canvas[0:FRAME_H, 0:FRAME_W] = frame
        canvas[:, FRAME_W:OUT_W] = st["panel"]
        cv2.line(canvas, (FRAME_W, 0), (FRAME_W, OUT_H), LINE, 1)

        # 两只眼睛：一块屏一只，左右分别渲染（担心时八字眉才对得上）
        brow = BROW_OF.get(state, "normal")
        img_l = eye_l.render(st["op"], st["dx"], st["dy"], brow=brow)
        img_r = eye_r.render(st["op"], st["dx"], st["dy"], brow=brow)
        pair.submit(img_l, img_r)

        # 眼睛里的小图贴回卡片，方便对着物理屏确认是不是同一帧
        for (px, py), im in zip(st.get("eye_pos", []), (img_l, img_r)):
            if py + EYE_H <= OUT_H and px + EYE_W <= PANEL_W:
                canvas[py:py + EYE_H, FRAME_W + px:FRAME_W + px + EYE_W] = \
                    np.array(im.convert("RGB"))

        # 担心 → 滴滴报警；人越近，停顿越短
        if state == "CARE" and buz.ok:
            ca = sm.cfg["care_area"]
            over = (area_smooth - ca) / max(0.01, ca * 0.55)
            over = max(0.0, min(1.0, over))
            buz.start_warn(1.00 - 0.62 * over)
        elif buz.warning:
            buz.stop_warn()

        # 底部状态栏：中文绘制较慢，缓存 0.3 s 重绘一次
        if info_cache["img"] is None or now - info_cache["t"] > 0.3:
            inf = Image.new("RGB", (FRAME_W, INFO_H), BG)
            d = ImageDraw.Draw(inf)
            d.line([(0, 0), (FRAME_W, 0)], fill=LINE, width=1)
            d.text((28, 22), CN_NAME.get(state, state), font=f_big, fill=OK)
            d.text((28, 78),
                   "画面 %.0f FPS    检测 %d 人    光照 %d%%"
                   % (st["fps"], len(dets), int(st["br"] * 100)),
                   font=f_mid, fill=TXT)

            # 这是判断「担心」的唯一依据：人体框高度 / 画面高度。
            # 之前界面上看不到它，导致无法理解为什么会切状态。
            ca = sm.cfg["care_area"]
            over = area_smooth > ca
            d.text((28, 118),
                   "框面积 %.2f / %.2f   %s"
                   % (area_smooth, ca, "已超过 → 担心" if over else "正常 → 陪伴"),
                   font=f_sm, fill=WARN if over else DIM)
            d.text((28, 142),
                   "参考：原始 %.2f  框高 %.2f"
                   % (st["area_raw"], h_rel),
                   font=f_xs, fill=(90, 90, 96))

            bx, by, bw, bh = 28, 176, 520, 24
            d.rounded_rectangle([(bx, by), (bx + bw, by + bh)], radius=13,
                                fill=(32, 32, 34), outline=LINE)
            fill_w = int(bw * max(0.0, min(1.0, st["br"])))
            if fill_w > 6:
                d.rounded_rectangle([(bx, by), (bx + fill_w, by + bh)], radius=13,
                                    fill=(255, 190, 110))
            d.text((bx + bw + 20, by - 2), "灯带输出", font=f_sm, fill=DIM)

            if st["mig"]:
                txt = "  →  ".join([m[2] for m in st["mig"]])
            else:
                txt = "—"
            d.text((28, 214), "最近迁移：" + txt, font=f_xs, fill=DIM)
            d.text((FRAME_W - 220, INFO_H - 34), "Esc 退出", font=f_xs, fill=(70, 70, 74))

            # 二维码：扫码即开家长端，省得每次手输 IP
            if qr_img is not None:
                qw, qh = qr_img.size
                qx = FRAME_W - qw - 46
                qy = 16
                inf.paste(qr_img, (qx, qy))
                d.text((qx, qy + qh + 8), "扫码打开家长端", font=f_xs, fill=TXT)
                d.text((qx, qy + qh + 26), parent_url.replace("http://", ""),
                       font=f_xs, fill=(80, 80, 86))

            info_cache["img"] = cv2.cvtColor(np.array(inf), cv2.COLOR_RGB2BGR)
            info_cache["t"] = now

        canvas[INFO_Y:OUT_H, 0:FRAME_W] = info_cache["img"]

        img = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))

        st["n"] += 1
        if now - st["t0"] >= 1.0:
            st["fps"] = st["n"] / (now - st["t0"])
            st["n"], st["t0"] = 0, now
            sys.stdout.write("\r  %.1f FPS | %s | 人数 %d | 面积 %.2f | 灯 %d%%   "
                             % (st["fps"], CN_NAME.get(state, state), len(dets),
                                area_smooth, int(st["br"] * 100)))
            sys.stdout.flush()

        ph = ImageTk.PhotoImage(img)
        label.config(image=ph)
        label.image = ph
        root.after(1, loop)

    print("运行中，按 Esc 退出")
    sys.stdout.flush()
    try:
        root.after(150, loop)
        root.mainloop()
    except KeyboardInterrupt:
        pass
    finally:
        gb.alive = False
        mon.alive = False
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
        try:
            buz.stop_warn()
            buz.close()
        except Exception:
            pass
        try:
            pair.shutdown()
        except Exception:
            pass
        print("\n已退出")


if __name__ == "__main__":
    main()

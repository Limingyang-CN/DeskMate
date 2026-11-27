# -*- coding: utf-8 -*-
"""DeskMate 网页监视器：计算全在 Jetson 上，画面在电脑浏览器里看。

对外提供三个端点：
    /         网页（摄像头画面 + OLED 模拟 + LED 指示）
    /stream   MJPEG 视频流（带检测框的摄像头画面）
    /events   SSE，推 OLED 位图与状态（含人数、帧率、亮度）

为什么 OLED 走 SSE 而不走 MJPEG：OLED 是 1-bit 图，JPEG 会在黑白边缘产生
振铃灰晕，像素风就毁了；PNG 无损，且 128x64 压缩后只有几百字节。

用法：
    python3 scripts/web_live.py                 # 默认 8080 端口
    python3 scripts/web_live.py --port 9000 --imgsz 256
然后在电脑浏览器打开 http://<板子IP>:8080
"""

import argparse
import base64
import io
import json
import math
import os
import signal
import socket
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))

import cv2   # noqa: E402
from PIL import Image  # noqa: E402

import config  # noqa: E402
from camera import Camera  # noqa: E402
from eye import BROW_OF, Blink, EyeRenderer  # noqa: E402
from state import BehaviorStateMachine  # noqa: E402
from vision import PersonDetector, draw as draw_dets  # noqa: E402


# ----------------------------- 共享总线 -----------------------------
class Bus(object):
    """推理线程与渲染循环写，HTTP 线程读。用版本号避免重复推送。"""

    def __init__(self):
        self.lock = threading.Lock()
        self.jpeg = b""
        self.jpeg_ver = 0
        self.png = b""
        self.ver = 0
        self.info = {
            "state": "SLEEP", "state_cn": "睡眠", "persons": 0,
            "fps": 0.0, "bright": 0.0, "openness": 0.0, "h_rel": 0.0,
            "uptime": 0.0,
        }


BUS = Bus()


# ----------------------------- 推理线程 -----------------------------
def infer_loop(detector, cam, stop, log):
    """只管采集与检测，画框后编成 JPEG 放进总线。"""
    fps_t, fps_n, fps = time.time(), 0, 0.0
    seen_reconnect = 0
    bad = 0
    while not stop.is_set():
        frame = cam.read()
        if frame is None:
            bad += 1
            # 取帧失败必须记日志，否则画面空白时完全看不出原因
            if bad in (1, 60, 300):
                log("取帧失败（连续 %d 次）" % bad)
            if cam.reconnects != seen_reconnect:
                seen_reconnect = cam.reconnects
                log("摄像头已自动重连 #%d" % seen_reconnect)
            time.sleep(0.03)
            continue
        if bad:
            log("取帧恢复（此前连续失败 %d 次）" % bad)
            bad = 0

        dets = detector.detect(frame)

        fps_n += 1
        now = time.time()
        if now - fps_t >= 1.0:
            fps = fps_n / (now - fps_t)
            fps_t, fps_n = now, 0

        # 画面占比与视线目标由这里算，渲染线程只读结果
        h_rel, tdx, tdy = 0.0, 0.0, 0.0
        if dets:
            big = max(dets, key=lambda p: p["box"][3] - p["box"][1])
            x1, y1, x2, y2 = big["box"]
            fh, fw = frame.shape[:2]
            h_rel = (y2 - y1) / float(fh)
            tdx = ((x1 + x2) / 2.0 / fw - 0.5) * 2.0
            tdy = ((y1 + y2) / 2.0 / fh - 0.5) * 2.0

        vis = draw_dets(frame, dets, fps)
        # 浏览器端不需要全分辨率，640 宽足够看清框
        h, w = vis.shape[:2]
        if w > 720:
            k = 720.0 / w
            vis = cv2.resize(vis, (720, int(h * k)))
        ok, buf = cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), 72])
        if not ok:
            continue

        with BUS.lock:
            BUS.jpeg = buf.tobytes()
            BUS.jpeg_ver += 1
            BUS.info["persons"] = len(dets)
            BUS.info["fps"] = round(fps, 1)
            BUS.info["h_rel"] = round(h_rel, 3)
            BUS.info["tdx"] = round(tdx, 3)
            BUS.info["tdy"] = round(tdy, 3)


def ease(cur, target, dt, tau):
    return cur + (target - cur) * (1.0 - math.exp(-dt / tau))


# ----------------------------- 渲染循环 -----------------------------
def render_loop(stop, log):
    """20 Hz：状态机推进 + 眼睛渲染 + 推 SSE。"""
    sm = BehaviorStateMachine(t0=time.time())
    renderer = EyeRenderer()
    blink = Blink(seed=int(time.time()) & 0xFFFF)
    t0 = time.time()

    openness, px, py, bright = 0.0, 0.0, 0.0, 0.0
    cur_state = sm.state
    last = time.time()
    period = 1.0 / 20.0

    while not stop.is_set():
        now = time.time()
        dt = now - last
        if dt < period:
            time.sleep(0.004)
            continue
        last = now

        with BUS.lock:
            n_person = BUS.info["persons"]
            h_rel = BUS.info.get("h_rel", 0.0)
            tdx = BUS.info.get("tdx", 0.0)
            tdy = BUS.info.get("tdy", 0.0)

        state, t_open, t_dx, t_dy, t_bright = sm.update(
            n_person > 0, h_rel, tdx, tdy, dt, now)
        if state != cur_state:
            log("状态迁移  %-10s -> %-10s" % (cur_state, state))
            cur_state = state

        b = blink.update(dt)
        openness = ease(openness, t_open * (1.0 - b), dt, 0.20)
        bright = ease(bright, t_bright, dt, 0.30)
        px = ease(px, t_dx, dt, 0.12)
        py = ease(py, t_dy, dt, 0.12)

        eye = renderer.render(openness, px, py, brow=BROW_OF.get(cur_state, "normal"))
        buf = io.BytesIO()
        eye.save(buf, "PNG", optimize=False)

        with BUS.lock:
            BUS.png = buf.getvalue()
            BUS.ver += 1
            BUS.info["state"] = cur_state
            BUS.info["state_cn"] = sm.cn
            BUS.info["bright"] = round(bright, 3)
            BUS.info["openness"] = round(openness, 3)
            BUS.info["uptime"] = round(now - t0, 1)


# ----------------------------- HTTP -----------------------------
def make_handler(html_path):

    from http.server import BaseHTTPRequestHandler

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            pass                        # 静音，否则每帧都刷日志

        def _send(self, code, ctype, body):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = self.path.split("?")[0]
            try:
                if path == "/":
                    # 每次请求都读文件：改页面不必重启服务
                    with open(html_path, "rb") as f:
                        self._send(200, "text/html; charset=utf-8", f.read())
                elif path == "/stream":
                    self.stream()
                elif path == "/events":
                    self.events()
                else:
                    self._send(404, "text/plain", b"not found")
            except (BrokenPipeError, ConnectionResetError):
                pass

        def stream(self):
            self.send_response(200)
            self.send_header("Content-Type",
                             "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            last = -1
            while True:
                with BUS.lock:
                    ver, jpg = BUS.jpeg_ver, BUS.jpeg
                if ver != last and jpg:
                    last = ver
                    self.wfile.write(b"--frame\r\n")
                    self.wfile.write(b"Content-Type: image/jpeg\r\n")
                    self.wfile.write(("Content-Length: %d\r\n\r\n" % len(jpg)).encode())
                    self.wfile.write(jpg)
                    self.wfile.write(b"\r\n")
                    self.wfile.flush()
                time.sleep(0.012)

        def events(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            last = -1
            while True:
                with BUS.lock:
                    ver, png = BUS.ver, BUS.png
                    info = dict(BUS.info)
                if ver != last and png:
                    last = ver
                    payload = {
                        "png": base64.b64encode(png).decode("ascii"),
                        "info": info,
                    }
                    self.wfile.write(("data: %s\n\n" % json.dumps(payload)).encode())
                    self.wfile.flush()
                time.sleep(0.015)

    return Handler


def local_ip():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))
        return s.getsockname()[0]
    except Exception:
        return "127.0.0.1"
    finally:
        s.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--camera", default=config.CAMERA)
    ap.add_argument("--imgsz", type=int, default=config.IMG_SIZE)
    args = ap.parse_args()

    def log(msg):
        print("[%s] %s" % (time.strftime("%H:%M:%S"), msg))
        sys.stdout.flush()

    html_path = os.path.join(ROOT, "web", "index.html")
    if not os.path.isfile(html_path):
        raise SystemExit("找不到页面文件：%s" % html_path)

    log("加载模型 ...")
    detector = PersonDetector(imgsz=args.imgsz)
    log("设备 %s，输入 %d" % (detector.device, args.imgsz))

    log("打开摄像头 ...")
    cam = Camera(args.camera)
    log("%s 已打开" % args.camera)

    stop = threading.Event()

    # pkill 默认发 SIGTERM，Python 会直接终止，来不及释放 Argus 会话，
    # 残留会导致下一次启动"能开不能读"。这里接管信号，先 release 再退。
    def _shutdown(signum, frame):
        stop.set()
        try:
            cam.release()
        except Exception:
            pass
        time.sleep(0.3)
        os._exit(0)

    signal.signal(signal.SIGTERM, _shutdown)
    signal.signal(signal.SIGINT, _shutdown)

    # pkill 默认发 SIGTERM，Python 会直接终止，来不及释放 Argus 会话，
    # 残留会导致下一次启动"能开不能读"。这里接管信号，先 release 再退。
    def _shutdown(signum, frame):
        stop.set()
        try:
            cam.release()
        except Exception:
            pass
        time.sleep(0.3)
        os._exit(0)

    signal.signal(signal.SIGTERM, _shutdown)
    signal.signal(signal.SIGINT, _shutdown)
    ti = threading.Thread(target=infer_loop, args=(detector, cam, stop, log))
    ti.daemon = True
    ti.start()

    tr = threading.Thread(target=render_loop, args=(stop, log))
    tr.daemon = True
    tr.start()

    # Python 3.6 没有 ThreadingHTTPServer（3.7 才加入），这里自己拼一个
    from http.server import HTTPServer
    from socketserver import ThreadingMixIn

    class ThreadingHTTPServer(ThreadingMixIn, HTTPServer):
        daemon_threads = True
        allow_reuse_address = True

    srv = ThreadingHTTPServer(("0.0.0.0", args.port), make_handler(html_path))

    log("=" * 46)
    log("服务已启动，在电脑浏览器打开：")
    log("    http://%s:%d" % (local_ip(), args.port))
    log("按 Ctrl+C 停止")
    log("=" * 46)

    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        log("正在停止 ...")
    finally:
        stop.set()
        srv.server_close()
        time.sleep(0.3)
        try:
            cam.release()
        except Exception:
            pass
        log("已退出")


if __name__ == "__main__":
    main()

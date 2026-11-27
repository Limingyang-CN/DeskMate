# -*- coding: utf-8 -*-
"""摄像头封装：统一 CSI 与 USB 的打开方式，对外只暴露 read()。

CSI 摄像头有两个必须处理的坑：

1. **isOpened() 会说谎。** 它只说明 GStreamer pipeline 的语法有效；
   当 Argus 会话创建失败（`Failed to create CaptureSession`）时，
   它照样返回 True，随后 read() 永远返回空。必须试读一帧才算打开成功。

2. **反复开关后 Argus daemon 会卡住。** 表现为"能打开但读不到帧"，
   只有重启 nvargus-daemon 才能恢复。这里做成自动重连，并把重连次数
   暴露给上层以便记日志。
"""

import subprocess
import time

import cv2

from config import (CAM_FPS, CAM_HEIGHT, CAM_WIDTH)

MAX_FAIL = 60          # 连续读不到帧多少次后触发重连（约 2~4 s）
OPEN_TIMEOUT = 3.0     # 试读一帧的最长等待


def _gst_csi(sensor_id=0, w=1280, h=720, fps=30):
    """CSI 摄像头走 GStreamer，零拷贝解码，比 USB 快很多。"""
    return (
        "nvarguscamerasrc sensor-id=%d ! "
        "video/x-raw(memory:NVMM),width=%d,height=%d,framerate=%d/1,format=NV12 ! "
        "nvvidconv ! video/x-raw,format=BGRx ! "
        "videoconvert ! video/x-raw,format=BGR ! "
        "appsink drop=1 max-buffers=1 sync=false"
        % (sensor_id, w, h, fps)
    )


class Camera:
    def __init__(self, kind="csi0", width=None, height=None):
        self.width = width or CAM_WIDTH
        self.height = height or CAM_HEIGHT
        self.kind = kind
        self.cap = None
        self.fail = 0            # 连续读帧失败次数
        self.reconnects = 0      # 重连次数，供上层记日志

        # 进程被 kill 时 Argus 会话常常残留，下一次启动就会"能开不能读"。
        # 这是 CSI 摄像头的通病，与其让用户手动重启 daemon，不如自动清一次再试。
        if not self._open(raise_on_error=False):
            self._restart_argus()
            if not self._open(raise_on_error=False):
                raise RuntimeError(
                    "摄像头 %s 打不开：pipeline 已建立但拿不到画面。\n"
                    "已自动重启一次 nvargus-daemon 仍失败，请检查 CSI 排线是否插紧：\n"
                    "  gst-launch-1.0 nvarguscamerasrc num-buffers=1 ! "
                    "nvvidconv ! jpegenc ! filesink location=/tmp/t.jpg" % self.kind)

    # ---------------- 清 Argus 会话 ----------------
    def _restart_argus(self):
        """彻底清一次 Argus。

        只 restart 治不了 `InvalidState: Receive thread is not running`，
        必须停服务、删掉 socket、再启动。
        """
        def _run(args):
            try:
                subprocess.call(args, stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL, timeout=25)
            except Exception:
                pass

        _run(["sudo", "systemctl", "stop", "nvargus-daemon"])
        time.sleep(1.0)
        _run(["sudo", "rm", "-rf", "/tmp/argus_socket"])
        _run(["sudo", "systemctl", "start", "nvargus-daemon"])
        time.sleep(3.0)

    # ---------------- 打开 ----------------
    def _open(self, raise_on_error=True):
        if self.kind.startswith("csi"):
            sid = int(self.kind[3:]) if len(self.kind) > 3 else 0
            pipeline = _gst_csi(sid, self.width, self.height, CAM_FPS)
            self.cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)
            if not self.cap.isOpened():
                msg = (
                    "CSI 摄像头 %s 打开失败。检查排线，或先单独验证：\n"
                    "  gst-launch-1.0 nvarguscamerasrc num-buffers=1 ! "
                    "nvvidconv ! jpegenc ! filesink location=/tmp/t.jpg" % self.kind)
                if raise_on_error:
                    raise RuntimeError(msg)
                return False
        elif self.kind.startswith("usb"):
            idx = int(self.kind[3:]) if len(self.kind) > 3 else 0
            self.cap = cv2.VideoCapture(idx)
            if not self.cap.isOpened():
                if raise_on_error:
                    raise RuntimeError("USB 摄像头 /dev/video%d 打开失败" % idx)
                return False
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        else:
            raise ValueError("kind 只能是 csi0 / csi1 / usb0 / usb1")

        # 关键：试读一帧。isOpened() 为真不代表真有画面
        deadline = time.time() + OPEN_TIMEOUT
        while time.time() < deadline:
            ok, frame = self.cap.read()
            if ok and frame is not None:
                self.fail = 0
                return True
            time.sleep(0.05)

        self.release()
        if raise_on_error:
            raise RuntimeError(
                "摄像头 %s 已建立 pipeline 但拿不到画面。\n"
                "多为 Argus 会话残留，执行：\n"
                "  sudo systemctl restart nvargus-daemon" % self.kind)
        return False

    # ---------------- 重连 ----------------
    def _reconnect(self):
        self.reconnects += 1
        self.release()
        self._restart_argus()
        self.fail = 0
        self._open(raise_on_error=False)

    # ---------------- 读取 ----------------
    def read(self):
        if self.cap is None:
            self.fail += 1
            if self.fail % 40 == 1:
                self._open(raise_on_error=False)
            return None

        ok, frame = self.cap.read()
        if not ok or frame is None:
            self.fail += 1
            if self.fail >= MAX_FAIL:
                self._reconnect()
            return None

        self.fail = 0
        return frame

    def release(self):
        try:
            if self.cap is not None:
                self.cap.release()
        except Exception:
            pass
        self.cap = None

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.release()

# -*- coding: utf-8 -*-
"""双 OLED 输出线程：把两帧眼睛图分别推到两块屏。

为什么必须放在线程里：

- bus1（Pin 3/5）跑在 100 kHz，一帧全屏 1024 字节要 ~100 ms；
  bus0（Pin 27/28）400 kHz，约 26 ms。两块加起来 126 ms，
  直接放主循环里会把摄像头的 12 FPS 拖到 5 FPS。

- 主循环每帧只 submit 一次（只是换两个引用），谁慢谁在后台慢，
  主循环永远拿最新的一帧，不会排队积压。

刷新率由总线物理带宽决定，实测约 7~10 Hz。眼睛运动很慢，
这个速率足够；脏页写入会让静止画面的实际负载更低。
"""

import threading
import time

from ssd1306 import SSD1306

DEFAULT_LAYOUT = (
    ("I2C-1", 1, "L"),   # 原来那块，接 Pin 3/5，画左眼
    ("I2C-0", 0, "R"),   # 新加那块，接 Pin 27/28，画右眼
)


class OledPair(threading.Thread):
    def __init__(self, layout=DEFAULT_LAYOUT, verbose=True):
        threading.Thread.__init__(self)
        self.daemon = True
        self.lock = threading.Lock()
        self.alive = True
        self.devices = []
        self.Hz = 0.0
        self._left = None
        self._right = None
        self._seq = 0
        self._last_seq = -1

        for name, bus, side in layout:
            item = {"name": name, "bus": bus, "side": side,
                    "dev": None, "ok": False, "err": "", "ms": 0.0}
            try:
                item["dev"] = SSD1306(bus_id=bus)
                item["ok"] = True
            except Exception as e:
                item["err"] = str(e)[:40]
            self.devices.append(item)
            if verbose:
                if item["ok"]:
                    print("%s 已连接（bus %d）" % (name, bus))
                else:
                    print("%s 不可用：%s" % (name, item["err"]))

        # 写出顺序按总线号：快的先写。但 self.devices 保持 L/R 原始顺序，
        # 界面按 devices 的顺序显示（左眼/右眼），否则标签和屏幕会对错。
        self._order = sorted(range(len(self.devices)),
                             key=lambda i: self.devices[i]["bus"])
        self.start()

    def submit(self, left, right):
        with self.lock:
            self._left = left
            self._right = right
            self._seq += 1

    def run(self):
        t0 = time.time()
        n = 0
        while self.alive:
            with self.lock:
                if self._seq == self._last_seq:
                    left = right = None
                else:
                    self._last_seq = self._seq
                    left, right = self._left, self._right
            if left is None:
                time.sleep(0.004)
                continue

            for idx in self._order:
                item = self.devices[idx]
                if not item["ok"]:
                    continue
                img = left if item["side"] == "L" else right
                if img is None:
                    continue
                t = time.time()
                try:
                    item["dev"].display(img)
                    item["err"] = ""
                except Exception as e:
                    item["err"] = str(e)[:40]
                dt = (time.time() - t) * 1000.0
                # 指数平均，界面上不跳字
                item["ms"] = dt if item["ms"] == 0 else item["ms"] * 0.8 + dt * 0.2

            n += 1
            now = time.time()
            if now - t0 >= 2.0:
                with self.lock:
                    self.Hz = n / (now - t0)
                n, t0 = 0, now

    def status(self):
        """给界面用：[(名称, 是否在线, 单帧耗时 ms, 错误), ...]"""
        with self.lock:
            hz = self.Hz
        out = []
        for item in self.devices:
            out.append((item["name"], item["ok"] and not item["err"],
                        item["ms"], item["err"], hz))
        return out

    def shutdown(self):
        self.alive = False
        for item in self.devices:
            if item["ok"]:
                try:
                    item["dev"].close()
                except Exception:
                    pass

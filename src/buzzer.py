# -*- coding: utf-8 -*-
"""有源蜂鸣器：GPIO 194（排针 Pin 15），高电平响。

有源模块自带振荡器，给直流就发声，所以只需要开/关，不需要 PWM。
用 sysfs 直接操作，避免 Jetson.GPIO 在非官方载板上的兼容告警。

接线：VCC-Pin4(5V)  GND-Pin14  I/O-Pin15

报警音是"滴滴滴—停—滴滴滴"，不是长鸣：
长鸣在书房里非常吵，而且听起来像故障；三短声有节奏，才像"提醒"。
人越近，停顿越短、节奏越急，不需要额外说明就能感觉到"它在催你"。

线程模型：一个常驻线程，用 _want 标志控制开关，不做 join。
原因是主循环每帧都会调 start/stop_warn，任何阻塞式 join 都会把界面卡住。
"""

import os
import threading
import time

SYSFS = "/sys/class/gpio"
GPIO = 194

BEEP_MS = 70
GAP_MS = 95
IDLE_POLL = 0.05


class Buzzer(object):
    def __init__(self, gpio=GPIO, verbose=True):
        self.gpio = gpio
        self.base = os.path.join(SYSFS, "gpio%d" % gpio)
        self.ok = False
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._want = False
        self._period = 1.0
        self._alive = True
        self._thread = None

        try:
            if not os.path.exists(self.base):
                with open(os.path.join(SYSFS, "export"), "w") as f:
                    f.write(str(gpio))
            # 不能只等文件出现：export 之后 udev 还要把属主改成 root:gpio，
            # 这中间有个几百毫秒的窗口，此时写上 direction 会 Permission denied。
            # 开机自启时几乎必然踩中，所以要等到"可写"再继续。
            dpath = self.base + "/direction"
            for _ in range(60):
                if os.path.exists(dpath) and os.access(dpath, os.W_OK):
                    break
                time.sleep(0.05)
            with open(dpath, "w") as f:
                f.write("out")
            self._write(0)
            self.ok = True
            if verbose:
                print("蜂鸣器已连接（GPIO %d / Pin 15）" % gpio)
        except Exception as e:
            if verbose:
                print("蜂鸣器不可用：%s" % e)

        if self.ok:
            self._thread = threading.Thread(target=self._loop)
            self._thread.daemon = True
            self._thread.start()

    # ---------- 底层 ----------
    def _write(self, v):
        with open(self.base + "/value", "w") as f:
            f.write("1" if v else "0")

    def _beep(self, ms):
        with self._lock:
            self._write(1)
            time.sleep(ms / 1000.0)
            self._write(0)

    def off(self):
        if self.ok:
            try:
                with self._lock:
                    self._write(0)
            except Exception:
                pass

    # ---------- 报警 ----------
    @property
    def warning(self):
        return bool(self._want and self.ok)

    @property
    def period(self):
        return self._period

    def start_warn(self, period=1.0):
        """开始滴滴报警。period 是三声之后的停顿秒数，越小越急。"""
        if not self.ok:
            return
        self._period = max(0.25, float(period))
        if not self._want:
            self._want = True
            self._wake.set()

    def stop_warn(self):
        if self._want:
            self._want = False
            self._wake.set()

    def _loop(self):
        while self._alive:
            if not self._want:
                try:
                    with self._lock:
                        self._write(0)
                except Exception:
                    pass
                self._wake.wait(IDLE_POLL)
                self._wake.clear()
                continue
            for _ in range(3):
                if not self._want:
                    break
                self._beep(BEEP_MS)
                time.sleep(GAP_MS / 1000.0)
            if self._want:
                self._wake.wait(self._period)
                self._wake.clear()

    # ---------- 单次提示音 ----------
    def pattern(self, name, blocking=False):
        seq = {
            "none": [],
            "wake": [(90, 100), (90, 0)],
            "sleep": [(320, 0)],
            "error": [(600, 0)],
        }.get(name, [])
        if not seq or not self.ok:
            return None

        def run():
            for ms, gap in seq:
                self._beep(ms)
                if gap:
                    time.sleep(gap / 1000.0)

        if blocking:
            run()
            return None
        t = threading.Thread(target=run)
        t.daemon = True
        t.start()
        return t

    def close(self):
        self.stop_warn()
        time.sleep(0.2)
        self._alive = False
        self._wake.set()
        # 刻意不 unexport。取消导出会把引脚交还给内核，变回 input 悬空状态，
        # 而这块有源蜂鸣器悬空就是响 —— 于是"关掉程序"反而开始叫。
        # 保持 output 低电平，引脚就一直是静的；下次启动也是重新写 0，无副作用。
        try:
            if os.path.exists(self.base):
                with open(self.base + "/value", "w") as f:
                    f.write("0")
        except Exception:
            pass


if __name__ == "__main__":
    b = Buzzer()
    print("正常节奏 1.0 s，听 5 秒")
    b.start_warn(1.0)
    time.sleep(5.0)
    print("急促节奏 0.35 s，听 4 秒")
    b.start_warn(0.35)
    time.sleep(4.0)
    b.stop_warn()
    b.close()
    print("结束。")

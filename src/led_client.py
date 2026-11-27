# -*- coding: utf-8 -*-
"""灯带客户端：把亮度写给 ledpwm 守护进程。

为什么不在主程序里直接翻转引脚：
  Python 线程受 GIL 与系统调度影响，被唤醒的延迟常在 0.5–5 ms。
  100 Hz 的 PWM 周期只有 10 ms，这点抖动就足以让占空比失真，
  肉眼看到的是灯光明暗跳变（"卡顿"）。
  方波交给独立的 C 进程（ledpwm.service）产生，这里只更新一个数字，
  写 /dev/shm 是纯内存操作，对主循环几乎零负担。

它还有个副作用是好的：主程序重启或崩溃时，灯会保持最后的亮度，
不会黑一下再亮，因为守护进程不受影响。
"""

import os
import time

DUTY_FILE = "/dev/shm/led_duty"


class LedClient(object):
    """与 SoftwarePWM 保持同名接口（set / stop），便于直接替换。"""

    def __init__(self, path=DUTY_FILE, gamma=2.2, wait=3.0):
        self.path = path
        self.gamma = float(gamma)
        self._level = 0.0
        self.available = os.path.exists(path)

        # 守护进程可能比主程序晚起来，给几秒等待，别一上来就判死刑
        if not self.available:
            deadline = time.time() + wait
            while time.time() < deadline:
                if os.path.exists(path):
                    self.available = True
                    break
                time.sleep(0.1)

    # ---------- 内部 ----------
    def _write(self, duty):
        """原子写入：写临时文件再 rename，避免守护进程读到半个数字。"""
        tmp = self.path + ".tmp"
        try:
            with open(tmp, "w") as f:
                f.write("%.4f" % duty)
            os.rename(tmp, self.path)
        except OSError:
            try:
                with open(self.path, "w") as f:
                    f.write("%.4f" % duty)
            except OSError:
                self.available = False

    # ---------- 对外 ----------
    def set(self, level):
        """level 是 0–1 的感知亮度，内部按 gamma 换成占空比。"""
        v = max(0.0, min(1.0, float(level)))
        self._level = v
        if not self.available:
            return
        self._write(v ** self.gamma)

    @property
    def level(self):
        return self._level

    def stop(self):
        self.set(0.0)

    # 兼容 Jetson.GPIO 的 PWM 命名，万一别处还在用
    def ChangeDutyCycle(self, percent):
        self.set(float(percent) / 100.0)


# 便于 import 时用旧名字
LedPWM = LedClient

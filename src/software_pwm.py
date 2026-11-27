# -*- coding: utf-8 -*-
"""软件 PWM：Jetson Nano 的 Pin 12 不是硬件 PWM 引脚，
但 Jetson.GPIO 的 PWM 类只接受硬件 PWM 通道（32 / 33），所以这里自己实现一个。

做法：独立线程按占空比交替拉高拉低 GPIO。
频率取 200 Hz（周期 5 ms），远高于人眼闪烁融合频率（约 60~90 Hz），
视觉上与真 PWM 无异。受 Python 调度抖动影响，占空比精度约 ±10%。

若要更高精度或更高频率，应改用 Pin 32（PWM0）配硬件 PWM。
"""

import sys
import threading
import time

# Python 默认每 5 ms 才检查一次线程切换（GIL switch interval），
# 而 200 Hz 的 PWM 周期正好也是 5 ms——线程经常抢不到 CPU，
# 一个周期就被拖成两个，占空比失真，观感是亮度发卡。
# 把切换间隔压到 1 ms，线程能按时醒来，抖动明显减小。
try:
    sys.setswitchinterval(0.001)
except Exception:
    pass


class SoftwarePWM(object):
    def __init__(self, gpio, pin, freq=100, initial=0.0, gamma=1.0):
        self.gpio = gpio
        self.pin = pin
        self.period = 1.0 / float(freq)

        # gamma：把"感知亮度"换算成"实际占空比"。
        # 人眼对亮度的响应接近幂函数（约 2.2 次方），线性拉占空比时，
        # 升到 30% 视觉上已经接近全亮，后面的变化几乎看不出来，
        # 呼吸灯就会显得"一下就亮到底"。
        # 令 duty = level^gamma，中间段被压低，暗部变化才看得出来。
        self.gamma = float(gamma)

        self._level = max(0.0, min(1.0, initial))     # 感知亮度 0–1
        self.duty = self._to_duty(self._level)        # 线程实际使用的占空比
        self._alive = True
        self._thread = None
        self.start()

    def _to_duty(self, level):
        if self.gamma == 1.0:
            return level
        return level ** self.gamma

    def start(self):
        if self._thread is not None and self._thread.is_alive():
            return
        self._alive = True
        self._thread = threading.Thread(target=self._loop)
        self._thread.daemon = True
        self._thread.start()

    def _wait_until(self, deadline):
        """等到指定的 perf_counter 时刻。

        time.sleep 的最小精度约 1 ms，而 100 Hz 下占空比 5% 的高电平只有 0.5 ms，
        直接 sleep 会被四舍五入成 0 或 1 ms，亮度就会跳变。
        所以最后 1.2 ms 改为忙等，精度可到 ±0.1 ms，CPU 占用约 12%。
        """
        while True:
            remain = deadline - time.perf_counter()
            if remain <= 0:
                return
            if remain > 0.0015:
                time.sleep(remain - 0.0012)

    def _loop(self):
        g = self.gpio
        period = self.period
        while self._alive:
            d = self.duty
            t0 = time.perf_counter()
            try:
                if d <= 0.005:
                    g.output(self.pin, g.LOW)
                elif d >= 0.995:
                    g.output(self.pin, g.HIGH)
                else:
                    high = period * d
                    g.output(self.pin, g.HIGH)
                    self._wait_until(t0 + high)
                    g.output(self.pin, g.LOW)
                # 补齐本周期剩余时间，保证周期恒定
                self._wait_until(t0 + period)
            except Exception:
                break

    def set(self, level):
        """设置亮度。参数是 0–1 的感知亮度，内部按 gamma 换算成占空比。"""
        v = max(0.0, min(1.0, float(level)))
        self._level = v
        self.duty = self._to_duty(v)

    @property
    def level(self):
        """当前感知亮度（0–1），注意与 duty 不同：后者已做 gamma 换算。"""
        return self._level

    # 兼容 Jetson.GPIO 的 PWM 接口命名
    def ChangeDutyCycle(self, percent):
        self.set(float(percent) / 100.0)

    def stop(self):
        self._alive = False
        if self._thread is not None:
            self._thread.join(timeout=0.5)
        try:
            self.gpio.output(self.pin, self.gpio.LOW)
        except Exception:
            pass

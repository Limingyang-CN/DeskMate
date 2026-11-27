#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""硬件 PWM 呼吸测试（Pin 32 / Pin 33）。

与软件 PWM 的差别：
  软件 PWM 靠 Python 线程按时翻转引脚，受 GIL 调度影响，占空比有 ±10% 抖动，
  表现是亮度"发卡"。
  硬件 PWM 由 Tegra 的 PWM 控制器产生方波，CPU 只写一次占空比寄存器，
  之后完全不参与，波形稳定，亮度连续。

用法：
    python3 scripts/led_hw_pwm.py                # Pin 32
    python3 scripts/led_hw_pwm.py --pin 33
    python3 scripts/led_hw_pwm.py --gamma 1.0    # 关掉伽马做对比
"""
import argparse
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))

from PIL import Image, ImageDraw, ImageFont  # noqa: E402

import Jetson.GPIO as GPIO  # noqa: E402
from ssd1306 import SSD1306  # noqa: E402


def load_font(size):
    for path in ("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
                 "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                continue
    return ImageFont.load_default()


def draw(oled, tag, level, duty_pct, sub=""):
    img = Image.new("1", (128, 64), 0)
    d = ImageDraw.Draw(img)
    d.text((4, 1), tag, font=load_font(12), fill=1)
    d.line([0, 17, 127, 17], fill=1)
    d.text((6, 19), "%3d %%" % int(level * 100), font=load_font(26), fill=1)
    d.text((74, 21), "duty", font=load_font(10), fill=1)
    d.text((74, 32), "%3d %%" % int(round(duty_pct)), font=load_font(10), fill=1)
    d.rectangle([4, 51, 124, 60], outline=1)
    w = int(118 * level)
    if w > 0:
        d.rectangle([5, 52, 5 + w, 59], fill=1)
    if sub:
        d.text((4, 42), sub, font=load_font(10), fill=1)
    oled.display(img)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pin", type=int, default=32, choices=[32, 33])
    ap.add_argument("--freq", type=float, default=200.0)
    ap.add_argument("--gamma", type=float, default=2.2)
    ap.add_argument("--hold", type=float, default=14.0)
    ap.add_argument("--period", type=float, default=3.0, help="一个呼吸周期秒数")
    args = ap.parse_args()

    GPIO.setwarnings(False)
    GPIO.setmode(GPIO.BOARD)

    try:
        pwm = GPIO.PWM(args.pin, args.freq)
    except Exception as exc:                              # noqa: BLE001
        print("Pin %d 硬件 PWM 初始化失败: %s" % (args.pin, exc))
        raise SystemExit(2)

    pwm.start(0.0)
    oled = SSD1306()

    print("Pin %d 硬件 PWM，频率 %.0f Hz，gamma %.1f" % (args.pin, args.freq, args.gamma))
    print("呼吸 %.0f 秒（%.0f 秒一个周期）" % (args.hold, args.period))
    print("")

    try:
        t0 = time.time()
        last = -1.0
        peak = 0.0
        while True:
            t = time.time() - t0
            if t >= args.hold:
                break

            # 余弦缓入缓出
            level = 0.5 - 0.5 * math.cos(2.0 * math.pi * t / args.period)
            level = max(0.0, min(1.0, level))
            duty_pct = (level ** args.gamma) * 100.0

            pwm.ChangeDutyCycle(duty_pct)
            if level > peak:
                peak = level

            if t - last >= 0.2:
                last = t
                draw(oled, "硬件 PWM 呼吸", level, duty_pct)

            time.sleep(0.01)

        pwm.ChangeDutyCycle(0.0)
        time.sleep(0.1)
        pwm.stop()

        img = Image.new("1", (128, 64), 0)
        d = ImageDraw.Draw(img)
        d.text((4, 6), "测试结束", font=load_font(18), fill=1)
        d.line([0, 28, 127, 28], fill=1)
        d.text((4, 33), "亮度顺滑吗？", font=load_font(13), fill=1)
        d.text((4, 49), "还有卡顿吗？", font=load_font(13), fill=1)
        oled.display(img)

        print("完成。请回答：")
        print("  1. 亮度变化顺滑吗？（还卡不卡）")
        print("  2. 暗部到亮部的过渡有层次吗？")

    finally:
        # 停止 PWM 后引脚可能回到默认状态，这里显式拉低
        try:
            pwm.ChangeDutyCycle(0.0)
            pwm.stop()
        except Exception:
            pass


if __name__ == "__main__":
    main()

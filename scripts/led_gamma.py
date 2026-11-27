#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""伽马校正对比测试。

同一段呼吸曲线跑两遍：
  第一遍 gamma=1.0（线性）—— 大多数实现的默认做法，观感"一下就亮到底"
  第二遍 gamma=2.2（校正）—— 暗部变化被放大，整体过渡均匀

屏幕上的百分比始终是"感知亮度"，所以两轮的屏幕读数完全一样，
唯一的差别是灯的实际亮度曲线。这样对比才公平。

用法：
    python3 scripts/led_gamma.py
    python3 scripts/led_gamma.py --hold 8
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
from software_pwm import SoftwarePWM  # noqa: E402


def load_font(size):
    for path in ("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
                 "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                continue
    return ImageFont.load_default()


def draw(oled, tag, level, duty, sub=""):
    img = Image.new("1", (128, 64), 0)
    d = ImageDraw.Draw(img)
    d.text((4, 1), tag, font=load_font(12), fill=1)
    d.line([0, 17, 127, 17], fill=1)
    d.text((6, 20), "%3d %%" % int(level * 100), font=load_font(26), fill=1)
    d.text((74, 22), "duty", font=load_font(10), fill=1)
    d.text((74, 33), "%3d %%" % int(duty * 100), font=load_font(10), fill=1)
    # 亮度条：按感知亮度画，两轮一致
    d.rectangle([4, 52, 124, 60], outline=1)
    w = int(118 * level)
    if w > 0:
        d.rectangle([5, 53, 5 + w, 59], fill=1)
    if sub:
        d.text((4, 42), sub, font=load_font(10), fill=1)
    oled.display(img)


def breathe(oled, pwm, tag, hold, gamma):
    pwm.gamma = gamma
    t0 = time.time()
    last = -1.0
    while True:
        t = time.time() - t0
        if t >= hold:
            break
        # 余弦缓入缓出，2 秒一个周期
        level = 0.5 - 0.5 * math.cos(2.0 * math.pi * t / 2.0)
        level = max(0.0, min(1.0, level))
        pwm.set(level)
        if t - last >= 0.2:
            last = t
            draw(oled, tag, level, pwm.duty)
        time.sleep(0.01)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hold", type=float, default=8.0, help="每轮呼吸秒数")
    args = ap.parse_args()

    GPIO.setwarnings(False)
    GPIO.setmode(GPIO.BOARD)
    GPIO.setup(12, GPIO.OUT)
    oled = SSD1306()
    pwm = SoftwarePWM(GPIO, 12, freq=200, initial=0.0, gamma=1.0)

    try:
        # ---------- 第一轮：线性 ----------
        print("[1/2] 线性输出（gamma=1.0），%.0f 秒" % args.hold)
        breathe(oled, pwm, "第 1 轮：线性 gamma=1.0", args.hold, 1.0)
        pwm.set(0.0)
        draw(oled, "第 1 轮结束", 0.0, 0.0, "线性")
        time.sleep(2.0)

        # ---------- 第二轮：伽马 ----------
        print("[2/2] 伽马校正（gamma=2.2），%.0f 秒" % args.hold)
        breathe(oled, pwm, "第 2 轮：伽马 gamma=2.2", args.hold, 2.2)
        pwm.set(0.0)
        draw(oled, "第 2 轮结束", 0.0, 0.0, "伽马")

        time.sleep(1.5)
        pwm.stop()

        print("")
        print("对比：两轮屏幕上的百分比读数完全一样，")
        print("差别只在灯的实际亮度曲线。第 2 轮应该更均匀、暗部更有层次。")

    finally:
        try:
            pwm.set(0.0)
            time.sleep(0.1)
            GPIO.output(12, GPIO.LOW)
        except Exception:
            pass


if __name__ == "__main__":
    main()

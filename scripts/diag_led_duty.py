#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""占空比阶梯扫描：看清灯带的低亮度响应。

从 0% 逐档升到 100%，每档停留 2 秒，屏幕显示当前档位。
目的是找出两件事：
  1. 多大占空比开始"看得出亮"（阈值）
  2. 多大幅度之后"看起来一样亮"（饱和）

有了这两个数，呼吸曲线的有效区间就定下来了，
不必再靠试。
"""
import argparse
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


def draw(oled, duty, idx, total):
    img = Image.new("1", (128, 64), 0)
    d = ImageDraw.Draw(img)
    d.text((4, 1), "占空比阶梯 %d/%d" % (idx, total), font=load_font(12), fill=1)
    d.line([0, 17, 127, 17], fill=1)
    d.text((6, 20), "%3d %%" % duty, font=load_font(30), fill=1)
    # 刻度条：每 10% 一小格
    d.rectangle([4, 54, 124, 60], outline=1)
    w = int(118 * duty / 100.0)
    if w > 0:
        d.rectangle([5, 55, 5 + w, 59], fill=1)
    for k in range(11):
        x = 4 + int(118 * k / 10.0)
        d.line([x, 52, x, 53], fill=1)
    oled.display(img)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pin", type=int, default=32)
    ap.add_argument("--hold", type=float, default=2.0)
    args = ap.parse_args()

    steps = [0, 1, 2, 3, 5, 7, 10, 15, 22, 32, 45, 60, 80, 100]

    GPIO.setwarnings(False)
    GPIO.setmode(GPIO.BOARD)
    pwm = GPIO.PWM(args.pin, 200)
    pwm.start(0.0)
    oled = SSD1306()

    print("占空比从 0% 逐档升到 100%，每档 {:.0f} 秒。".format(args.hold))
    print("档位：" + ", ".join("%d%%" % s for s in steps))
    print("")
    print("请记住两个位置：")
    print("  A. 从哪一档开始，能明显看出灯亮了")
    print("  B. 从哪一档之后，感觉亮度不再明显增加")
    print("")

    try:
        for i, duty in enumerate(steps):
            pwm.ChangeDutyCycle(float(duty))
            draw(oled, duty, i + 1, len(steps))
            print("  第 %2d 档：%3d%%" % (i + 1, duty))
            time.sleep(args.hold)

        pwm.ChangeDutyCycle(0.0)
        time.sleep(0.3)

        img = Image.new("1", (128, 64), 0)
        d = ImageDraw.Draw(img)
        d.text((4, 4), "扫描结束", font=load_font(18), fill=1)
        d.line([0, 26, 127, 26], fill=1)
        d.text((4, 31), "A 从几%开始看得出亮", font=load_font(11), fill=1)
        d.text((4, 45), "B 到几%之后不再变亮", font=load_font(11), fill=1)
        oled.display(img)

        print("")
        print("结束。请告诉我 A 和 B 分别是哪一档。")

    finally:
        try:
            pwm.ChangeDutyCycle(0.0)
            pwm.stop()
        except Exception:
            pass


if __name__ == "__main__":
    main()

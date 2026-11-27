#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""呼吸灯效果调优（软件 PWM，Pin 12）。

三个可调项，共同决定"呼吸有多深"：

  --curve   曲线幂次。1.0 = 对称余弦（两端停留短，显得浅）
            大于 1 会把整体压暗，让"暗"这一段停留更久。

  --gamma   占空比伽马。人眼感知非线性，线性占空比看起来"一下就亮到底"。
            2.2 左右是常用的校正值。

  --floor   归零阈值。感知亮度低于这个值时直接输出 0，
            保证最暗处是真正的全黑，而不是"差一点点"。

用法：
    python3 scripts/led_breathe.py
    python3 scripts/led_breathe.py --curve 2.0 --period 4
    python3 scripts/led_breathe.py --curve 1.0 --gamma 1.0   # 回到原始效果对比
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


def draw(oled, level, duty_pct, phase, tag):
    img = Image.new("1", (128, 64), 0)
    d = ImageDraw.Draw(img)
    d.text((4, 1), tag, font=load_font(11), fill=1)
    d.line([0, 16, 127, 16], fill=1)

    d.text((6, 18), "%3d" % int(level * 100), font=load_font(26), fill=1)
    d.text((56, 30), "level", font=load_font(9), fill=1)
    d.text((78, 20), "duty", font=load_font(9), fill=1)
    d.text((78, 31), "%3d%%" % int(round(duty_pct)), font=load_font(11), fill=1)

    # 亮度条
    d.rectangle([4, 49, 124, 58], outline=1)
    w = int(118 * level)
    if w > 0:
        d.rectangle([5, 50, 5 + w, 57], fill=1)

    # 相位指针
    px = 4 + int(118 * phase)
    d.line([px, 47, px, 60], fill=1)

    d.display if False else None
    oled.display(img)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pin", type=int, default=12)
    ap.add_argument("--curve", type=float, default=1.5, help="曲线幂次")
    ap.add_argument("--gamma", type=float, default=2.2, help="占空比伽马")
    ap.add_argument("--floor", type=float, default=0.04, help="低于此值归零")
    ap.add_argument("--period", type=float, default=4.0, help="一个呼吸周期秒数")
    ap.add_argument("--hold", type=float, default=20.0, help="总时长秒数")
    args = ap.parse_args()

    GPIO.setwarnings(False)
    GPIO.setmode(GPIO.BOARD)
    GPIO.setup(args.pin, GPIO.OUT)

    oled = SSD1306()
    pwm = SoftwarePWM(GPIO, args.pin, freq=100, initial=0.0, gamma=args.gamma)

    tag = "curve %.1f / gamma %.1f" % (args.curve, args.gamma)
    print("呼吸 %.0f 秒，周期 %.1f 秒" % (args.hold, args.period))
    print("参数：曲线幂次 %.1f，伽马 %.1f，归零阈值 %.0f%%"
          % (args.curve, args.gamma, args.floor * 100))
    print("")

    try:
        t0 = time.perf_counter()
        last = -1.0
        while True:
            t = time.perf_counter() - t0
            if t >= args.hold:
                break

            phase = (t % args.period) / args.period          # 0–1 循环
            raw = 0.5 - 0.5 * math.cos(2.0 * math.pi * phase)
            level = raw ** args.curve

            # 低于阈值直接归零，让最暗处是真黑
            if level < args.floor:
                level = 0.0

            pwm.set(level)

            if t - last >= 0.15:
                last = t
                draw(oled, level, pwm.duty * 100.0, phase, tag)

            time.sleep(0.008)

        pwm.set(0.0)
        time.sleep(0.2)
        pwm.stop()

        img = Image.new("1", (128, 64), 0)
        d = ImageDraw.Draw(img)
        d.text((4, 6), "呼吸结束", font=load_font(18), fill=1)
        d.line([0, 28, 127, 28], fill=1)
        d.text((4, 33), "够深了吗？卡吗？", font=load_font(12), fill=1)
        oled.display(img)

        print("完成。请评价：")
        print("  1. 暗部够不够暗？（最暗时应完全熄灭）")
        print("  2. 呼吸的幅度够不够深？")
        print("  3. 还卡不卡？")

    finally:
        try:
            pwm.set(0.0)
            time.sleep(0.1)
            GPIO.output(args.pin, GPIO.LOW)
        except Exception:
            pass


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""灯带效果验证（OLED 同步提示版）。

屏幕上写明当前应该是"亮 / 灭 / 多少亮度"，方便对照灯的实际表现。

一条重要约定：本脚本结束时**不调用 GPIO.cleanup()**。
cleanup 会把引脚恢复成输入，SIG 悬空后被模块内部上拉，灯会一直亮着关不掉。
正确做法是保持低电平后直接退出，让引脚停留在"明确熄灭"的状态。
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


def draw(oled, title, main, sub="", bar=None):
    img = Image.new("1", (128, 64), 0)
    d = ImageDraw.Draw(img)
    d.text((4, 1), title, font=load_font(12), fill=1)
    d.line([0, 17, 127, 17], fill=1)
    d.text((8, 21), main, font=load_font(22), fill=1)
    if sub:
        d.text((8, 47), sub, font=load_font(13), fill=1)
    if bar is not None:
        d.rectangle([4, 57, 124, 62], outline=1)
        w = int(118 * max(0.0, min(1.0, bar)))
        if w > 0:
            d.rectangle([5, 58, 5 + w, 61], fill=1)
    oled.display(img)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pin", type=int, default=12)
    ap.add_argument("--hold", type=float, default=2.0, help="亮/灭各保持的秒数")
    ap.add_argument("--breathe", type=float, default=12.0, help="呼吸渐变总秒数")
    args = ap.parse_args()

    GPIO.setwarnings(False)
    GPIO.setmode(GPIO.BOARD)
    GPIO.setup(args.pin, GPIO.OUT)

    oled = SSD1306()
    pwm = SoftwarePWM(GPIO, args.pin, freq=200, initial=0.0)

    try:
        # ---------- 阶段 1：亮灭各 2 秒，重复 3 次 ----------
        print("[1/2] 亮 %.0f 秒 / 灭 %.0f 秒，重复 3 次" % (args.hold, args.hold))
        for i in range(3):
            pwm.set(1.0)
            draw(oled, "LED 测试 1/2", "亮 ON", "第 %d 次" % (i + 1))
            print("      第 %d 次：亮" % (i + 1))
            time.sleep(args.hold)

            pwm.set(0.0)
            draw(oled, "LED 测试 1/2", "灭 OFF", "第 %d 次" % (i + 1))
            print("      第 %d 次：灭" % (i + 1))
            time.sleep(args.hold)

        # ---------- 阶段 2：呼吸渐变 ----------
        print("[2/2] 呼吸渐变 %.0f 秒（2 秒一个周期）" % args.breathe)
        t0 = time.time()
        last_refresh = -1.0
        while time.time() - t0 < args.breathe:
            t = time.time() - t0
            v = 0.5 - 0.5 * math.cos(2.0 * math.pi * t / 2.0)
            v = max(0.0, min(1.0, v))
            pwm.set(v)

            # 每 0.25 秒刷一次屏（I2C 整屏约 24 ms，不会拖慢 PWM）
            if t - last_refresh >= 0.25:
                last_refresh = t
                draw(oled, "亮度渐变 2/2", "%d %%" % int(v * 100), "", bar=v)

            time.sleep(0.01)

        # ---------- 收尾：明确熄灭 ----------
        pwm.set(0.0)
        time.sleep(0.15)
        pwm.stop()
        draw(oled, "测试完成", "已熄灭", "")

        print("")
        print("完成。请回答：")
        print("  1. 阶段 1 是否看到 3 次清晰的亮灭？")
        print("  2. 阶段 2 的亮度是连续变化，还是只有亮/灭两档？")

    finally:
        # 关键：只把引脚拉低，绝不 cleanup
        try:
            pwm.set(0.0)
            time.sleep(0.1)
            GPIO.output(args.pin, GPIO.LOW)
        except Exception:
            pass


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""对照实验：先亮 3 秒，再灭 20 秒，重复两轮。

为什么要先亮一下：单纯"保持低电平"看不出变化，容易错过。
先给一段明确的"亮"，紧接着切成"灭"，对比就出来了。

判读：
  亮 -> 灭，且 20 秒内一直暗着  => 低电平能关灯，之前的常亮是引脚浮空导致
  亮 -> 灭，但很快又亮回来      => 有别的进程在抢 Pin 12
  亮 -> 还是亮                   => 低电平关不掉，查 SIG 接线
"""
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


def draw(oled, tag, cn, hint, sec, invert=False):
    img = Image.new("1", (128, 64), 1 if invert else 0)
    d = ImageDraw.Draw(img)
    fg = 0 if invert else 1
    d.text((4, 1), tag, font=load_font(12), fill=fg)
    d.line([0, 17, 127, 17], fill=fg)
    d.text((8, 21), cn, font=load_font(24), fill=fg)
    d.text((8, 48), hint, font=load_font(11), fill=fg)
    d.text((104, 49), "%2ds" % sec, font=load_font(11), fill=fg)
    oled.display(img)


def main():
    GPIO.setwarnings(False)
    GPIO.setmode(GPIO.BOARD)
    GPIO.setup(12, GPIO.OUT)
    oled = SSD1306()

    print("两轮：每轮先亮 3 秒，再灭 20 秒。")
    print("重点看：屏幕写「灭 OFF」的那 20 秒，灯是不是真的暗了。")
    print("")

    for rnd in range(2):
        # ---- 亮 3 秒 ----
        GPIO.output(12, GPIO.HIGH)
        for sec in range(3, 0, -1):
            GPIO.output(12, GPIO.HIGH)
            draw(oled, "第 %d 轮 / 共 2 轮" % (rnd + 1), "亮 ON", "马上要熄灭", sec, invert=True)
            time.sleep(1.0)
        print("  第 %d 轮：已亮 3 秒，现在切换为灭" % (rnd + 1))

        # ---- 灭 20 秒 ----
        for sec in range(20, 0, -1):
            GPIO.output(12, GPIO.LOW)
            draw(oled, "第 %d 轮 / 共 2 轮" % (rnd + 1), "灭 OFF", "灯应该是暗的", sec)
            if sec % 5 == 0:
                print("    灭的第 %2d 秒（还剩 %d 秒）" % (20 - sec + 1, sec))
            time.sleep(1.0)
        print("  第 %d 轮：灭的 20 秒结束" % (rnd + 1))
        print("")

    GPIO.output(12, GPIO.LOW)
    img = Image.new("1", (128, 64), 0)
    d = ImageDraw.Draw(img)
    d.text((4, 4), "实验结束", font=load_font(18), fill=1)
    d.line([0, 26, 127, 26], fill=1)
    d.text((4, 31), "灭时灯是暗的吗？", font=load_font(12), fill=1)
    d.text((4, 47), "亮时灯亮吗？", font=load_font(12), fill=1)
    oled.display(img)

    print("结束。请回答：")
    print("  1. 亮 ON 的 3 秒，灯亮吗？")
    print("  2. 灭 OFF 的 20 秒，灯暗吗？（还是仍然亮着）")


if __name__ == "__main__":
    main()
